"""Fast checks of conservation laws and analytic limits (seconds)."""
import numpy as np
import pytest

import exogas
from exogas.constants import muc1co
from exogas.functions_misc import tau_CO_matrix
from conftest import quiet, radial_masses, run_radial
import cases


def test_co_input_rate_is_normalised():
    """The Gaussian CO source integrates to exactly MdotCO."""
    sim = quiet(exogas.radial_simulation, **cases.SNAPSHOT_RADIAL)
    Mdot = 3.7e-6
    Sdot = sim.Sig_dot_p_Gauss(Mdot)
    total = np.sum(Sdot * 2.0 * np.pi * sim.grid.rs * sim.grid.hs)
    assert total == pytest.approx(Mdot, rel=1e-12)


def test_default_ts_out():
    """The documented default ts_out (None) must work."""
    sim = quiet(exogas.radial_simulation, MdotCO=1e-6)
    assert sim.tf == pytest.approx(1.0e7)
    assert sim.ts_out[0] == 0.0


def test_integer_width_equals_float_width():
    kw = dict(cases.SNAPSHOT_RADIAL)
    s_int = quiet(exogas.radial_simulation, **dict(kw, width=50))
    s_float = quiet(exogas.radial_simulation, **dict(kw, width=50.))
    np.testing.assert_array_equal(s_int.grid.rs, s_float.grid.rs)
    np.testing.assert_array_equal(s_int.Sig_dot_p_Gauss(1e-6), s_float.Sig_dot_p_Gauss(1e-6))


@pytest.mark.parametrize('width', [[30., 60.], (20, 40), np.array([10., 20.])])
def test_asymmetric_width(width):
    """[inner, outer] widths: the grid resolves the belt and the CO source integrates to MdotCO."""
    sim = quiet(exogas.radial_simulation, **dict(cases.SNAPSHOT_RADIAL, width=width))
    assert np.ndim(sim.resolution) == 0
    assert sim.resolution <= np.mean(width) / sim.rbelt / 5. * (1 + 1e-12)
    Sdot = sim.Sig_dot_p_Gauss(1e-6)
    assert np.sum(Sdot * 2.0 * np.pi * sim.grid.rs * sim.grid.hs) == pytest.approx(1e-6, rel=1e-12)
    # the source spans rbelt - w_in < r < rbelt + w_out
    rs = sim.grid.rs[Sdot > 0]
    w_in, w_out = np.asarray(width, dtype=float)
    assert rs.min() > sim.rbelt - w_in and rs.max() < sim.rbelt + w_out
    assert np.any(sim.grid.rs[Sdot == 0] > sim.rbelt) and np.any(sim.grid.rs[Sdot == 0] < sim.rbelt)


def test_carbon_capture_symmetric_limit_and_normalisation():
    """An asymmetric belt with equal widths reproduces the symmetric capture rate, and the
    (two-sided Gaussian) capture profile keeps the same radial integral for unequal widths."""
    kw = dict(cases.SNAPSHOT_RADIAL, carbon_capture=True)
    sym = quiet(exogas.radial_simulation, **dict(kw, width=50.))
    asym_eq = quiet(exogas.radial_simulation, **dict(kw, width=[50., 50.]))
    np.testing.assert_allclose(asym_eq.R_c_capture(1e-3), sym.R_c_capture(1e-3), rtol=1e-14)

    def integral(sim):  # integral of the Gaussian factor over radius
        rs = sim.grid.rs
        return np.sum(sim.R_c_capture(1e-3) / (sim.Omegas * rs * 1e-3) * sim.grid.hs)

    asym = quiet(exogas.radial_simulation, **dict(kw, width=[20., 60.]))
    assert integral(sym) == pytest.approx(1.0, rel=0.02)
    assert integral(asym) == pytest.approx(1.0, rel=0.02)


def test_carbon_capture_runs_with_asymmetric_belt():
    sim = run_radial(**dict(cases.SNAPSHOT_RADIAL, width=[20., 60.], carbon_capture=True,
                            co_reformation=True))
    assert np.all(np.isfinite(sim.Sigma_g)) and np.all(sim.Sigma_g >= 0.0)


def test_bad_width_raises():
    with pytest.raises(ValueError):
        quiet(exogas.radial_simulation, **dict(cases.SNAPSHOT_RADIAL, width=[10., 20., 30.]))


@pytest.mark.parametrize('MdotCO', [1e-10, 1e-6, 1e-3])
def test_mass_budget_without_transport(MdotCO):
    """With no viscosity or diffusion, every CO molecule released is either still CO
    or has become carbon: M_CO + M_C/muc1co = MdotCO * t, from unshielded to shielded."""
    sim = run_radial(**dict(cases.RADIAL_BASE, MdotCO=MdotCO, alpha=1e-2, viscous=False,
                            diffusion=False, ts_out=np.linspace(0., 1.0e5, 6)))
    MCO, MC = radial_masses(sim)
    k = sim.ts > 0
    # rel=1e-3 allows for ts_sim spacing (tf/(Nt-1)) differing slightly from dt
    np.testing.assert_allclose(MCO[k] + MC[k] / muc1co, MdotCO * sim.ts[k], rtol=1e-3)


def test_time_varying_input_budget():
    """With tcoll>0 the CO input decays as (1+t/tcoll)^-2; with no transport the CO+C budget
    must follow its analytic integral, which tests MdotCO(t) and the adaptive steps together."""
    tcoll, Mdot_tf = 1.0e5, 1e-6
    sim = run_radial(**dict(cases.RADIAL_BASE, MdotCO=Mdot_tf, alpha=1e-2, tcoll=tcoll, viscous=False,
                            diffusion=False, ts_out=np.linspace(0., 1.0e6, 6)))
    MCO, MC = radial_masses(sim)
    t, tf = sim.ts, sim.tf
    expected = Mdot_tf * (1 + tf / tcoll)**2 * tcoll * (1 - 1 / (1 + t / tcoll))
    np.testing.assert_allclose(MCO[1:] + MC[1:] / muc1co, expected[1:], rtol=1e-3)  # mid-step input rate
    np.testing.assert_allclose(sim.MdotCO_t(sim.ts_sim), sim.MdotCO)


def test_unshielded_co_equilibrium():
    """Unshielded CO with no transport: M_CO(t) = Mdot*tau*(1 - exp(-t/tau)), tau ~ 122.5 yr."""
    Mdot = 1e-12  # far too little gas for any shielding
    sim = run_radial(**dict(cases.RADIAL_BASE, MdotCO=Mdot, alpha=1e-2, viscous=False,
                            diffusion=False, ts_out=np.linspace(0., 3000., 4)))
    MCO, _ = radial_masses(sim)
    tau = tau_CO_matrix(sim.Sigma_g[0, :, -1], sim.Sigma_g[1, :, -1], sim.log10tau_interp)[sim.ibelt]
    assert tau == pytest.approx(122.5, rel=0.01)  # sanity: really unshielded
    t = sim.ts[1:]
    np.testing.assert_allclose(MCO[1:], Mdot * tau * (1.0 - np.exp(-t / tau)), rtol=0.02)


def test_radial_output_is_finite_nonnegative_and_on_time():
    sim = run_radial(**cases.SNAPSHOT_RADIAL)
    assert np.all(np.isfinite(sim.Sigma_g))
    assert np.all(sim.Sigma_g >= 0.0)
    # the adaptive timestep lands exactly on the requested epochs
    np.testing.assert_allclose(sim.ts, sim.ts_out, rtol=1e-12, atol=0)
    # gas is released, so the total mass must grow
    MCO, MC = radial_masses(sim)
    assert np.all(np.diff(MCO + MC) > 0)


def test_vertical_output_is_finite_and_nonnegative():
    from conftest import run_vertical
    sim = run_vertical(**cases.SNAPSHOT_VERTICAL)
    assert np.all(np.isfinite(sim.rhos))
    assert np.all(sim.rhos >= 0.0)
    assert np.all(sim.rhos[:, :, -1].sum(axis=1)[:2] > 0)  # CO and CI present at the end
