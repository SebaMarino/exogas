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
    """With a negligible input rate and no transport, midplane CO settles at rho_dot * tau_CO_unshielded.
    (MdotCO is low enough that shielding along grazing rays, ~1e-6 here, is negligible.)"""
    sim = run_vertical(**dict(VBASE, MdotCO=1e-14, viscous=False, diffusion=False, ionization=False,
                              ts_out=np.linspace(0., 3000., 4)))
    assert sim.rhos[0, 0, -1] / (sim.rho_dot[0] * exogas.tau_CO_unshielded) == pytest.approx(1.0, rel=1e-4)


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


def test_direction_average():
    """The 10 default directions reproduce the exact average of exp(-tau/mu), the exponential integral E2(tau),
    and the CO self-shielding averaged with 2000 directions. No gas gives exactly 1 per side."""
    from scipy.special import expn
    from exogas.functions_misc import ray_directions
    sim = quiet(exogas.vertical_simulation, **{k: v for k, v in VBASE.items() if k != 'Ntheta'})
    assert sim.Ntheta == 10
    tau = np.concatenate([[0.], np.logspace(-4., 0.7, 40)])
    N = np.stack([tau, tau]) / exogas.sigma_c1
    f_ph, f_ion = sim.shielding_rates(np.zeros_like(N), N)
    np.testing.assert_allclose(f_ion, 2. * expn(2, tau), rtol=1e-3)
    np.testing.assert_allclose(f_ph, f_ion, rtol=1e-12)
    assert f_ion[0] == pytest.approx(2., rel=1e-12)
    NCO = np.stack([np.logspace(10., 20., 60)] * 2)
    mu, w = ray_directions(2000)
    exact = 2. * sim.shielding_CO_self(NCO[0][:, None] / mu) @ w
    np.testing.assert_allclose(sim.shielding_rates(NCO, np.zeros_like(NCO))[0], exact, rtol=1e-3)


def test_columns_through_both_hemispheres():
    """Column above + cell + column below is the full column in every cell, and the gas below each cell is the
    gas above its mirror image plus the cells in between (the top cell counts in both hemispheres)."""
    sim = quiet(exogas.vertical_simulation, **dict(VBASE, zmax_to_H=1.5))
    rho = np.random.default_rng(0).uniform(1., 2., sim.Nz)
    mirrored = np.concatenate([rho[:0:-1], rho])  # -zmax to zmax; cell i is element Nz-1+i
    below = np.array([mirrored[:sim.Nz - 1 + i].sum() for i in range(sim.Nz)])
    above = np.array([mirrored[sim.Nz + i:].sum() for i in range(sim.Nz)])
    for N, m in zip(sim.column_densities(rho, rho), (28., 12.)):
        conv = sim.dz * exogas.Mearth / exogas.au_cm**2 / (m * exogas.mp)
        np.testing.assert_allclose(N[0], above * conv, rtol=1e-12)
        np.testing.assert_allclose(N[1], below * conv, rtol=1e-12)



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
