"""Physics checks of the multi-species vertical simulation (seconds)."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

import exogas
from exogas.vertical_simulation_multispec import expand_species, MASS
from conftest import quiet, run_vertical
import cases

VBASE = {k: v for k, v in cases.SNAPSHOT_VERTICAL.items() if k not in ('ts_out', 'Ntheta')}  # exact directions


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
    CO = get('CO') + get('13CO') + get('C18O')
    C = CO + get('CI') + get('CII')
    O = CO + get('O') + get('H2O') + get('OH')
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
    tables differ (photoabsorption cross sections in the exponent, the Leiden CI cross section) and
    vertical_simulation uses 10 directions."""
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


SHIELDING_NAMES = {'C': 'CI'}  # absorber names in the tables -> species


def ray_errors(absorbers, targets, use):
    """Relative errors of the fast shielding tables along single rays (one direction, mu = 1), against
    exact integrals over wavelength, where the shielding factor exceeds 1e-5."""
    import os
    from conftest import DATA_DIR
    from exogas.vertical_simulation_multispec import FastShielding
    ref = np.load(os.path.join(DATA_DIR, 'reference_shielding.npz'))
    names = [SHIELDING_NAMES.get(s, s) for s in ref['absorbers']]
    path = os.path.join(os.path.dirname(exogas.__file__), 'photodissociation', 'fast_shielding.npz')
    tables = FastShielding(path, targets, absorbers, quadrature=(np.array([1.]), np.array([1.])))
    logN = ref['logN'][use]
    N = np.where(logN < 0., 0., 10. ** logN)[:, [names.index(s) for s in absorbers]].T
    f = tables.average(N)
    out = {}
    for X, fX in zip(targets, f):
        exact = ref['f'][use][:, list(ref['targets']).index(X)]
        ok = exact > 1e-5
        out[X] = np.abs(fX[ok] / exact[ok] - 1.)
    return out


def test_fast_shielding_default_species():
    """CO + CI: interpolation in the table of exact integrals."""
    for X, e in ray_errors(['CO', 'CI'], ['CO', 'C'], slice(500, 700)).items():
        assert e.max() < 0.01, X


def test_fast_shielding_all_absorbers():
    """Effective wavelengths against exact integrals for random mixtures (not used in the fit)."""
    for X, e in ray_errors(['CO', 'CI', 'H2', 'H', 'H2O', 'OH'], ['CO', 'C', 'H2'], slice(0, 500)).items():
        assert np.median(e) < 0.005, X
        assert np.percentile(e, 99) < 0.08, X
        assert e.max() < 0.2, X
    # H2O and OH, also behind CI, H2O and OH columns up to 3e21, 1e24 and 1e22 cm-2
    for X, e in ray_errors(['CO', 'CI', 'H2', 'H', 'H2O', 'OH'], ['H2O', 'OH'], slice(700, None)).items():
        assert np.median(e) < 0.005, X
        assert e.max() < 0.1, X


@pytest.mark.parametrize('extra', [dict(), dict(species=['H2O', 'H2'], xH2O=3., MH2=1e-2)])
def test_exact_direction_average(extra):
    """The default average over directions is the limit of many directions, and a gas-free cell gets
    the unshielded rate."""
    kw = dict(VBASE, MdotCO=1e-6, ts_out=[0., 1e4], **extra)
    sim = run_multispec(**kw)
    assert sim.exact_angles
    rho = sim.rhos[:, :, -1]
    many = quiet(exogas.vertical_simulation_multispec, **dict(kw, Ntheta=1000))
    k, k_many = sim.rates(rho), many.rates(rho)
    empty = sim.rates(np.zeros_like(rho))
    for X in k:
        ok = k[X] > 1e-5 * sim.k0[X]
        np.testing.assert_allclose(k[X][ok], k_many[X][ok], rtol=5e-3)
        np.testing.assert_allclose(empty[X], sim.k0[X], rtol=1e-3)


def test_columns_match_vertical_simulation():
    """Same CO and CI columns as vertical_simulation for the same densities, also with gas at the top boundary,
    and surface densities that count every cell but the midplane one in both hemispheres."""
    kw = dict(VBASE, zmax_to_H=1.5, MdotCO=1e-6, ts_out=[0., 1e3])
    sim, old = run_multispec(**kw), quiet(exogas.vertical_simulation, **kw)
    rho = sim.rhos[:, :, -1]
    N = sim.column_densities(rho)
    for a, s in zip(old.column_densities(rho[sim.ispec['CO']], rho[sim.ispec['CI']]), ('CO', 'CI')):
        np.testing.assert_allclose(N[sim.ispec[s]], a, rtol=1e-12)
    np.testing.assert_allclose(sim.surface_densities(), columns(sim, sim.rhos), rtol=1e-12)


def test_h2o_and_oh_are_shielded():
    """H2O and OH rates are the unshielded ones without gas, and much lower behind a large H2O column, which
    CO and CI cannot replace (most of H2O's and OH's dissociation is beyond 112 nm, where CI has only lines)."""
    sim = quiet(exogas.vertical_simulation_multispec, **dict(VBASE, species=['H2O'], xH2O=1., ts_out=[0., 1e3]))

    def midplane(s, N):  # rates in the midplane cell with a column N (cm-2) of s on each side
        rho = np.zeros((len(sim.species), sim.Nz))
        rho[sim.ispec[s], 1] = N / (sim.to_N[sim.ispec[s]] * sim.dz)
        return {X: k[0] / sim.k0[X] for X, k in sim.rates(rho).items()}
    for X in ('H2O', 'OH'):
        assert midplane('H2O', 0.)[X] == pytest.approx(1., rel=1e-3)
        assert midplane('H2O', 1e18)[X] < 0.3
        assert midplane('CI', 1e18)[X] > 0.5
        f = [midplane('H2O', N)[X] for N in (1e15, 1e16, 1e17, 1e18, 1e19)]
        assert np.all(np.diff(f) < 0.)


ISO = dict(species=['13CO', 'C18O'])


def test_isotopologue_parameters():
    assert expand_species(['13CO']) == ['CO', 'CI', 'CII', 'O', '13CO']
    for bad in (dict(co_reformation=True), dict(x13CO=-1.)):
        with pytest.raises(ValueError):
            quiet(exogas.vertical_simulation_multispec, **dict(VBASE, **ISO, **bad))
    with pytest.raises(ValueError):  # ratio of a species that is not tracked
        quiet(exogas.vertical_simulation_multispec, **dict(VBASE, x13CO=0.01))


def test_isotopologue_shielding_table():
    """12CO, 13CO and C18O shielding factors against exact integrals: random mixtures of 8 absorbers (not
    used in the fit), and interstellar isotope ratios."""
    import os
    from conftest import DATA_DIR
    from exogas.vertical_simulation_multispec import FastShielding
    ref = np.load(os.path.join(DATA_DIR, 'reference_isotopologue_shielding.npz'))
    path = os.path.join(os.path.dirname(exogas.__file__), 'photodissociation', 'isotopologue_shielding.npz')
    tables = FastShielding(path, list(ref['targets']), list(ref['absorbers']), quadrature=(np.array([1.]), np.array([1.])))
    f = tables.average(np.where(ref['logN'] < 0., 0., 10. ** ref['logN']).T).T
    err = np.where(ref['f'] > 1e-5, np.abs(f / np.maximum(ref['f'], 1e-300) - 1.), 0.)
    assert np.all(np.median(err[:300], axis=0) < 0.005)
    assert err[:300].max() < 0.25
    assert err[300:].max() < 0.03


@pytest.mark.parametrize('extra', [dict(), dict(species=['13CO', 'C18O', 'H2O', 'H2'], xH2O=3., MH2=1e-3)])
def test_element_budget_with_isotopologues(extra):
    """C, O and H atoms are conserved with the rare isotopologues, released on top of 12CO."""
    MdotCO = 1e-6
    sim = run_multispec(**dict(VBASE, **dict(ISO, **extra), x13CO=0.05, xC18O=0.01, MdotCO=MdotCO, viscous=False,
                               alphav=1e-3, ts_out=np.linspace(0., 1.0e5, 5)))
    C, O, H = atoms(sim)
    released = MdotCO * columns(sim, sim.geometry_belt[:, None])[0] * sim.ts / MASS['CO']
    np.testing.assert_allclose(C[1:], 1.06 * released[1:], rtol=1e-9)
    np.testing.assert_allclose(O[1:], (1.06 + sim.xH2O) * released[1:], rtol=1e-9)
    assert np.all(sim.rhos >= 0.)


def test_isotope_selective_photodissociation():
    """Without shielding the isotopologues keep the released ratios (corrected for their lifetimes); once
    12CO is self-shielded, 13CO and C18O are destroyed faster; and 12CO shields 13CO."""
    def ratios(MdotCO, t):
        sim = run_multispec(**dict(VBASE, **ISO, MdotCO=MdotCO, ts_out=[0., t]))
        S = sim.surface_densities()[:, -1] * sim.to_N
        return sim, S[sim.ispec['CO']] / S[sim.ispec['13CO']], S[sim.ispec['CO']] / S[sim.ispec['C18O']]
    sim, r13, r18 = ratios(1e-13, 3e3)
    assert r13 == pytest.approx(77. * sim.k0['13CO'] / sim.k0['CO'], rel=0.01)
    assert r18 == pytest.approx(560. * sim.k0['C18O'] / sim.k0['CO'], rel=0.01)
    sim, r13, r18 = ratios(1e-6, 1e4)
    assert 150. < r13 < 250. and 1000. < r18 < 1800.
    rho = np.zeros((sim.Nspec, sim.Nz))
    rho[sim.ispec['CO'], 1] = 1e18 / (sim.to_N[sim.ispec['CO']] * sim.dz)
    k = sim.rates(rho)
    assert k['CO'][0] / sim.k0['CO'] < k['13CO'][0] / sim.k0['13CO'] < 0.3


def test_isotopologues_do_not_disturb_the_rest():
    """With no rare isotopologues released, tracking them changes nothing else: both shielding
    tables are made with the same 12CO cross sections."""
    kw = dict(VBASE, MdotCO=1e-6, ts_out=[0., 1e4, 1e5])
    a = run_multispec(**kw)
    b = run_multispec(**dict(kw, **ISO, x13CO=0., xC18O=0.))
    np.testing.assert_allclose(b.surface_densities()[:4, 1:], a.surface_densities()[:4, 1:], rtol=0.01)
    assert np.all(b.rhos[4:] == 0.)
