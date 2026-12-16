"""Exact-output regression tests (about a second).

They fail on ANY change to the results. That is what you want for refactors and
speed-ups (vectorising, Numba, a compiled core...), which must not change the physics.
After an intentional change to physics or numerics, first make sure test_physics.py and
test_accuracy.py pass, then regenerate with `python tests/make_reference.py --snapshots`.
"""
import numpy as np
import pytest

from conftest import data_path, run_radial, run_vertical
import cases

RTOL = 1e-8  # leaves room for round-off from reordered floating-point operations


@pytest.mark.regression
def test_radial_snapshot():
    snap = np.load(data_path('snapshot_radial.npz'))
    sim = run_radial(**cases.SNAPSHOT_RADIAL)
    np.testing.assert_allclose(sim.grid.rs, snap['rs'], rtol=1e-12)
    np.testing.assert_allclose(sim.ts, snap['ts'], rtol=1e-12)
    np.testing.assert_allclose(sim.Sigma_g, snap['Sigma_g'], rtol=RTOL,
                               atol=RTOL * np.abs(snap['Sigma_g']).max())


@pytest.mark.regression
def test_vertical_snapshot():
    snap = np.load(data_path('snapshot_vertical.npz'))
    sim = run_vertical(**cases.SNAPSHOT_VERTICAL)
    np.testing.assert_allclose(sim.zs, snap['zs'], rtol=1e-12)
    np.testing.assert_allclose(sim.ts, snap['ts'], rtol=1e-12)
    np.testing.assert_allclose(sim.rhos, snap['rhos'], rtol=RTOL,
                               atol=RTOL * np.abs(snap['rhos']).max())
