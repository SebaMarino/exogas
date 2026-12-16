"""Full 10 Myr radial and 1 Myr vertical runs at default numerics against fine-timestep references (a few s each).

These are the tests to keep passing when the numerical scheme changes on purpose
(larger timesteps, implicit solvers, ...): they check the answer, not the bits.
Skip them with `pytest -m "not slow"`.
"""
import numpy as np
import pytest

from conftest import data_path, radial_masses, run_radial, run_vertical
import cases

MASS_RTOL = 0.05    # total CO / C mass
PEAK_RTOL = 0.10    # Sigma(r) wherever it is above 10% of that epoch's peak
CORE_RTOL = 0.03    # Sigma(r) wherever it is above 50% of that epoch's peak
MIN_EPOCHS = 10     # matched output epochs required for a meaningful comparison

PARAMS = [pytest.param(name, species, marks=pytest.mark.slow, id='%s-%s' % (name, species))
          for name in cases.ACCURACY_CASES for species in ('CO', 'C')]

_runs = {}


def compare(name):
    """Run a case once (cached across its CO and C tests) and pair it with its reference."""
    if name not in _runs:
        ref = np.load(data_path('reference_%s.npz' % name))
        sim = run_radial(**cases.accuracy_kwargs(name))
        assert np.allclose(sim.grid.rs, ref['rs']), 'grid changed: regenerate the references'
        # compare only epochs saved at (nearly) the same time, from 1e4 yr on
        k = (ref['ts'] >= 1e4) & (np.abs(sim.ts / ref['ts'] - 1.0) < 0.01)
        assert k.sum() >= MIN_EPOCHS, 'too few output epochs line up with the reference'
        _runs[name] = (sim, ref, k)
    return _runs[name]


@pytest.mark.parametrize('name,species', PARAMS)
def test_total_mass_matches_reference(name, species):
    sim, ref, k = compare(name)
    i = 0 if species == 'CO' else 1
    w = 2.0 * np.pi * ref['rs'] * ref['hs']
    M = radial_masses(sim)[i][k]
    Mref = np.einsum('rt,r->t', ref['Sigma_g'][i], w)[k]
    np.testing.assert_allclose(M, Mref, rtol=MASS_RTOL)


@pytest.mark.parametrize('name,species', PARAMS)
def test_surface_density_matches_reference(name, species):
    sim, ref, k = compare(name)
    i = 0 if species == 'CO' else 1
    S = sim.Sigma_g[i][:, k]
    Sref = ref['Sigma_g'][i][:, k]
    peak = Sref.max(axis=0)
    for frac, rtol in ((0.1, PEAK_RTOL), (0.5, CORE_RTOL)):
        m = Sref > frac * peak
        err = np.abs(S[m] / Sref[m] - 1.0)
        assert err.max() <= rtol, 'Sigma_%s off by %.1f%% where Sigma > %g peak' % (species, 100 * err.max(), frac)


# ---------------------------------------------------------------------------
# vertical runs
# ---------------------------------------------------------------------------
V_COLUMN_RTOL = 0.03   # CO, CI and CII column densities
V_PROFILE_RTOL = 0.06  # rho(z) wherever it is above 10% of that epoch's peak

_vruns = {}


def vertical_compare(name):
    if name not in _vruns:
        ref = np.load(data_path('reference_vertical_%s.npz' % name))
        sim = run_vertical(**cases.vertical_accuracy_kwargs(name))
        assert np.allclose(sim.zs, ref['zs']), 'grid changed: regenerate the references'
        np.testing.assert_array_equal(sim.ts, ref['ts'])
        _vruns[name] = (sim, ref, ref['ts'] >= 1e3)
    return _vruns[name]


def vertical_columns(rhos, dz):
    return 2.0 * np.sum(rhos[:, 1:, :], axis=1) * dz + rhos[:, 0, :] * dz


VPARAMS = [pytest.param(name, marks=pytest.mark.slow) for name in cases.VERTICAL_ACCURACY_CASES]


@pytest.mark.parametrize('name', VPARAMS)
def test_vertical_columns_match_reference(name):
    sim, ref, k = vertical_compare(name)
    N = vertical_columns(sim.rhos, sim.dz)[:, k]
    Nref = vertical_columns(ref['rhos'], ref['dz'])[:, k]
    np.testing.assert_allclose(N, Nref, rtol=V_COLUMN_RTOL)


@pytest.mark.parametrize('name', VPARAMS)
def test_vertical_profiles_match_reference(name):
    sim, ref, k = vertical_compare(name)
    for i, species in enumerate(('CO', 'CI', 'CII')):
        rho, rref = sim.rhos[i][:, k], ref['rhos'][i][:, k]
        m = rref > 0.1 * rref.max(axis=0)
        err = np.abs(rho[m] / rref[m] - 1.0)
        assert err.max() <= V_PROFILE_RTOL, 'rho_%s off by %.1f%%' % (species, 100 * err.max())
