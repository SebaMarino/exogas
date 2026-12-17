"""Physics checks of the multi-species vertical simulation (seconds)."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

import exogas
from exogas.vertical_simulation_multispec import expand_species, MASS
from conftest import quiet, run_vertical
import cases

VBASE = {k: v for k, v in cases.SNAPSHOT_VERTICAL.items() if k != 'ts_out'}


def run_multispec(**kwargs):
    sim = quiet(exogas.vertical_simulation_multispec, **kwargs)
    quiet(sim.vertical_evolution)
    return sim


def columns(sim, rho):
    """Column densities (Mearth/au^2) through both hemispheres: the midplane cell counts once."""
    return 2.0 * np.sum(rho[..., 1:, :] * sim.dz, axis=-2) + rho[..., 0, :] * sim.dz


def atoms(sim):
    """Numbers of C, O and H atoms in the column (per proton mass, per au^2) at each output epoch."""
    S = {s: columns(sim, sim.rhos[i]) / MASS[s] for s, i in sim.ispec.items()}
    get = lambda s: S.get(s, 0.)
    C = get('CO') + get('CI') + get('CII')
    O = get('CO') + get('O') + get('H2O') + get('OH')
    H = 2 * get('H2') + get('H') + 2 * get('H2O') + get('OH')
    return C, O, H


def test_expand_species():
    assert expand_species(None) == ['CO', 'CI', 'CII', 'O']
    assert expand_species(['H2']) == ['CO', 'CI', 'CII', 'O', 'H2', 'H']
    assert expand_species(['H2O']) == ['CO', 'CI', 'CII', 'O', 'H', 'H2O', 'OH']
    assert expand_species(['CO', 'H2O', 'H2']) == ['CO', 'CI', 'CII', 'O', 'H2', 'H', 'H2O', 'OH']
    with pytest.raises(ValueError):
        expand_species(['N2'])


def test_missing_parameters():
    with pytest.raises(ValueError):
        quiet(exogas.vertical_simulation_multispec, species=['H2O'])
    with pytest.raises(ValueError):
        quiet(exogas.vertical_simulation_multispec, species=['H2'])


@pytest.mark.parametrize('zmax_to_H', [5., 1.5])
def test_element_budget_all_species(zmax_to_H):
    """Without viscous loss, the C, O and H atoms in the column equal those released (CO and H2O)
    plus the primordial H2, with diffusion, photodissociation and ionisation on."""
    MdotCO, xH2O, MH2 = 1e-6, 3., 1e-3
    sim = run_multispec(**dict(VBASE, species=['H2O', 'H2'], MdotCO=MdotCO, xH2O=xH2O, MH2=MH2,
                               viscous=False, alphav=1e-3, zmax_to_H=zmax_to_H,
                               ts_out=np.linspace(0., 1.0e5, 5)))
    C, O, H = atoms(sim)
    released_CO = MdotCO * columns(sim, sim.geometry_belt[:, None])[0] * sim.ts / MASS['CO']
    H2_0 = columns(sim, sim.rhos0[sim.ispec['H2']][:, None])[0] / MASS['H2']
    np.testing.assert_allclose(C[1:], released_CO[1:], rtol=1e-9)
    np.testing.assert_allclose(O[1:], (1. + xH2O) * released_CO[1:], rtol=1e-9)
    np.testing.assert_allclose(H[1:], 2. * H2_0 + 2. * xH2O * released_CO[1:], rtol=1e-9)
    assert np.all(sim.rhos >= 0.)


def test_default_matches_vertical_simulation():
    """With CO, CI, CII and O only, the total carbon is the same as in vertical_simulation (input and
    loss are the same); its split between CO and C differs by a few per cent because the shielding
    tables differ (photoabsorption cross sections in the exponent, the Leiden CI cross section)."""
    kw = dict(VBASE, MdotCO=1e-6, ts_out=np.linspace(0., 1.0e5, 5))
    old = run_vertical(**kw)
    new = run_multispec(**kw)
    S_old = columns(old, old.rhos)
    C_old = S_old[0] / 28. + (S_old[1] + S_old[2]) / 12.
    C_new = atoms(new)[0]
    np.testing.assert_allclose(C_new[1:], C_old[1:], rtol=1e-6)
    S_new = columns(new, new.rhos)
    for s, i in (('CO', 0), ('CI', 1), ('CII', 2)):
        np.testing.assert_allclose(S_new[new.ispec[s], -1], S_old[i, -1], rtol=0.1)
    # all the oxygen released as CO and not in CO is atomic O
    np.testing.assert_allclose(S_new[new.ispec['O'], 1:] / 16., (S_new[new.ispec['CI'], 1:] + S_new[new.ispec['CII'], 1:]) / 12., rtol=1e-9)


def test_unshielded_h2o_chain():
    """With a negligible input and no transport, H2O and OH settle at their unshielded equilibria:
    rho_H2O = src/k_H2O and rho_OH = (17/18) src/k_OH."""
    sim = run_multispec(**dict(VBASE, species=['H2O'], xH2O=1., MdotCO=1e-14, viscous=False,
                               diffusion=False, ionization=False, ts_out=np.linspace(0., 3000., 4)))
    src = sim.gas_input(sim.MdotCO_tf)[sim.ispec['H2O'], 0]
    assert sim.rhos[sim.ispec['H2O'], 0, -1] == pytest.approx(src / sim.k0['H2O'], rel=1e-6)
    assert sim.rhos[sim.ispec['OH'], 0, -1] == pytest.approx(17. / 18. * src / sim.k0['OH'], rel=1e-6)


def test_h2_self_shielding():
    """Primordial H2 is destroyed fast where unshielded and survives where its own column is large:
    a massive H2 disc keeps most of it after 1e4 yr, a tenuous one loses it at the unshielded rate."""
    def H2_left(MH2):
        sim = run_multispec(**dict(VBASE, species=['H2'], MH2=MH2, MdotCO=1e-10, viscous=False,
                                   ts_out=np.linspace(0., 1.0e4, 3)))
        S = columns(sim, sim.rhos[sim.ispec['H2']])
        return S[-1] / S[0], sim
    left_thin, sim = H2_left(1e-12)
    assert left_thin == pytest.approx(np.exp(-sim.k0['H2'] * 1.0e4), rel=0.05)
    left_thick, _ = H2_left(1.0)
    assert left_thick > 0.5


def test_plot_panels_multispec():
    sim = run_multispec(**dict(VBASE, species=['H2O', 'H2'], xH2O=1., MH2=1e-3, MdotCO=1e-7,
                               ts_out=np.linspace(0., 1.0e4, 3)))
    sim.plot_panels()


@pytest.mark.parametrize('species, xH2O', [(None, None), (['H2O', 'H2'], 3.)])
def test_element_budget_with_reformation(species, xH2O):
    """CO reformation moves atoms between species but conserves C, O and H, also when H2O makes
    more O than C (n_O > n_C)."""
    MdotCO = 1e-6
    sim = run_multispec(**dict(VBASE, species=species, xH2O=xH2O, MH2=1e-3, MdotCO=MdotCO, viscous=False,
                               alphav=1e-3, co_reformation=True, k_reform=1e-14,
                               ts_out=np.linspace(0., 1.0e5, 5)))
    C, O, H = atoms(sim)
    released_CO = MdotCO * columns(sim, sim.geometry_belt[:, None])[0] * sim.ts / MASS['CO']
    np.testing.assert_allclose(C[1:], released_CO[1:], rtol=1e-9)
    np.testing.assert_allclose(O[1:], (1. + (xH2O or 0.)) * released_CO[1:], rtol=1e-9)
    assert np.all(sim.rhos >= 0.)


@pytest.mark.parametrize('ratio_O_C', [0.3, 1.0, 1.0 + 1e-14, 4.])
def test_reformation_exact_step(ratio_O_C):
    """The reformation step matches a fine numerical integration of dn_C/dt = dn_O/dt = -k n_C n_O,
    and keeps CI/CII fixed."""
    from scipy.integrate import solve_ivp
    sim = quiet(exogas.vertical_simulation_multispec, **dict(VBASE, co_reformation=True, k_reform=1e-15))
    to_n = exogas.Mearth / exogas.au_cm ** 3. / exogas.mp
    nC0 = np.array([1e2, 1e4, 1e6])  # cm-3: slow, intermediate and complete reformation over dt
    sim.dt = 100.
    rho_CI, rho_CII = 0.8 * nC0 * 12 / to_n, 0.2 * nC0 * 12 / to_n
    rho_O = ratio_O_C * nC0 * 16 / to_n
    CI, CII, O, dCO = sim.reformation_exact_step(rho_CI, rho_CII, rho_O)
    k = sim.k_reform * exogas.year_s
    for i in range(3):
        sol = solve_ivp(lambda t, y: [-k * y[0] * y[1]] * 2, (0, sim.dt), [nC0[i], ratio_O_C * nC0[i]],
                        method='LSODA', rtol=1e-11, atol=1e-30)
        nC_ref = sol.y[0, -1]
        assert (CI[i] + CII[i]) * to_n / 12 == pytest.approx(nC_ref, rel=1e-6, abs=1e-12 * nC0[i])
    np.testing.assert_allclose(CI / CII, 4., rtol=1e-12)
    np.testing.assert_allclose(dCO / 28, (rho_CI + rho_CII - CI - CII) / 12, rtol=1e-12)
    np.testing.assert_allclose((rho_O - O) / 16, dCO / 28, rtol=1e-9)


@pytest.mark.parametrize('species, xH2O, reform', [(None, None, False), (['H2O', 'H2'], 3., True)])
def test_element_budget_with_carbon_capture(species, xH2O, reform):
    """Carbon captured by grains plus carbon in the gas equals the carbon released; O and H stay in the
    gas. With reformation too, capture leaves more O than C."""
    MdotCO = 1e-6
    sim = run_multispec(**dict(VBASE, species=species, xH2O=xH2O, MH2=1e-3, MdotCO=MdotCO, viscous=False,
                               alphav=1e-3, carbon_capture=True, co_reformation=reform, k_reform=1e-14,
                               fir=1e-2, ts_out=np.linspace(0., 1.0e5, 5)))
    C, O, H = atoms(sim)
    released_CO = MdotCO * columns(sim, sim.geometry_belt[:, None])[0] * sim.ts / MASS['CO']
    captured = columns(sim, sim.rhos_captured) / MASS['CI']
    assert captured[-1] > 0.1 * C[-1]  # capture matters in this test
    np.testing.assert_allclose(C[1:] + captured[1:], released_CO[1:], rtol=1e-9)
    np.testing.assert_allclose(O[1:], (1. + (xH2O or 0.)) * released_CO[1:], rtol=1e-9)
    assert np.all(sim.rhos >= 0.)


def test_carbon_capture_step():
    """Capture removes CI and CII as exp(-pcapture R dt), and nothing when pcapture=0."""
    for p in (1., 0.3, 0.):
        sim = quiet(exogas.vertical_simulation_multispec, **dict(VBASE, carbon_capture=True, pcapture=p,
                    viscous=False, diffusion=False, photodissociation=False, ionization=False))
        sim.dt = 3.0e4
        rho = np.zeros((sim.Nspec, sim.Nz))
        rho[sim.ispec['CI']], rho[sim.ispec['CII']] = 1.0, 0.5
        new = sim.Rho_next(rho, 0., fir=1e-3)
        decay = np.exp(-p * sim.R_c_capture(1e-3) * sim.dt)
        np.testing.assert_allclose(new[sim.ispec['CI']], decay, rtol=1e-12)
        np.testing.assert_allclose(new[sim.ispec['CII']], 0.5 * decay, rtol=1e-12)
        np.testing.assert_allclose(sim.drho_captured, 1.5 * (1. - decay), rtol=1e-12)
