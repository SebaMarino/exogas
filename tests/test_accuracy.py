"""Full 10 Myr radial runs at default numerics against fine-timestep references (a few s each).

These are the tests to keep passing when the numerical scheme changes on purpose
(larger timesteps, implicit solvers, ...): they check the answer, not the bits.
Skip them with `pytest -m "not slow"`.
"""
import numpy as np
import pytest

from conftest import data_path, radial_masses, run_radial
import cases

MASS_RTOL = 0.05    # total CO / C mass
PEAK_RTOL = 0.10    # Sigma(r) wherever it is above 10% of that epoch's peak
CORE_RTOL = 0.03    # Sigma(r) wherever it is above 50% of that epoch's peak
MIN_EPOCHS = 10     # matched output epochs required for a meaningful comparison

INNER_FRONT = pytest.mark.xfail(strict=True, reason=(
    'Known issue: at the default dt=300 yr, carbon at 2-30 au is up to ~12% off while the inner '
    'disc first fills (t < 2e5 yr). To be fixed by an adaptive timestep; then remove this marker.'))
KNOWN_PROFILE_ISSUES = {('Mdot1e-5_alpha1e-2', 'C'), ('Mdot1e-3_alpha1e-2', 'C')}


def params(known_issues=()):
    return [pytest.param(name, species, id='%s-%s' % (name, species),
                         marks=[pytest.mark.slow] + ([INNER_FRONT] if (name, species) in known_issues else []))
            for name in cases.ACCURACY_CASES for species in ('CO', 'C')]


PARAMS = params()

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


@pytest.mark.parametrize('name,species', params(KNOWN_PROFILE_ISSUES))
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
