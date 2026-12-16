"""Fast physics checks of the vertical simulation (seconds)."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

import exogas
from conftest import quiet, run_vertical
import cases

VBASE = {k: v for k, v in cases.SNAPSHOT_VERTICAL.items() if k != 'ts_out'}


def columns(sim, rho):
    """Column densities (Mearth/au^2) through both hemispheres: the midplane cell counts once."""
    return 2.0 * np.sum(rho[..., 1:, :] * sim.dz, axis=-2) + rho[..., 0, :] * sim.dz


def test_unshielded_co_equilibrium():
    """With a negligible input rate and no transport, midplane CO settles at rho_dot * 130 yr.
    (MdotCO is low enough that shielding along grazing rays, ~1e-6 here, is negligible.)"""
    sim = run_vertical(**dict(VBASE, MdotCO=1e-14, viscous=False, diffusion=False, ionization=False,
                              ts_out=np.linspace(0., 3000., 4)))
    assert sim.rhos[0, 0, -1] / (sim.rho_dot[0] * 130.) == pytest.approx(1.0, rel=1e-4)


@pytest.mark.parametrize('zmax_to_H', [5., 1.5])
def test_mass_budget_without_viscous_loss(zmax_to_H):
    """CO + (CI + CII)*28/12 in the column equals the gas released, with diffusion and ionisation on.
    A low zmax puts gas at the top boundary, which must not leak."""
    sim = run_vertical(**dict(VBASE, MdotCO=1e-6, viscous=False, alphav=1e-3, zmax_to_H=zmax_to_H,
                              ts_out=np.linspace(0., 1.0e5, 5)))
    S = columns(sim, sim.rhos)
    total = S[0] + (S[1] + S[2]) * 28. / 12.
    released = 1e-6 * columns(sim, sim.geometry_belt[:, None])[0] * sim.ts
    np.testing.assert_allclose(total[1:], released[1:], rtol=1e-9)


def test_outputs_land_on_ts_out():
    """Adaptive steps end exactly on every output epoch, also uneven ones."""
    ts_out = np.array([0., 1.0, 7.5, 1.0e3, 3.3e4, 1.0e5])
    sim = run_vertical(**dict(VBASE, MdotCO=1e-7, ts_out=ts_out))
    np.testing.assert_array_equal(sim.ts, ts_out)
    assert np.all(np.diff(sim.ts_sim) > 0)
    assert np.all(np.isin(ts_out, sim.ts_sim))


def test_mass_budget_time_varying_input():
    """With tcoll>0 the input decays as (1+t/tcoll)^-2; the gas in the column must match its integral."""
    tcoll, tf = 1.0e4, 1.0e5
    sim = run_vertical(**dict(VBASE, MdotCO=1e-6, tcoll=tcoll, viscous=False, ts_out=np.linspace(0., tf, 6)))
    S = columns(sim, sim.rhos)
    total = S[0] + (S[1] + S[2]) * 28. / 12.
    Mdot0 = 1e-6 * (1. + tf / tcoll) ** 2
    released = Mdot0 * tcoll * (1. - 1. / (1. + sim.ts / tcoll)) * columns(sim, sim.geometry_belt[:, None])[0]
    np.testing.assert_allclose(total[1:], released[1:], rtol=1e-3)


def test_plot_panels_default():
    sim = run_vertical(**cases.SNAPSHOT_VERTICAL)
    sim.plot_panels()
    sim.plot_panels([2.5e4, 1.0e5])
