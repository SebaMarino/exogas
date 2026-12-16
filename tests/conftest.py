import contextlib
import io
import os
import sys

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)
DATA_DIR = os.path.join(TESTS_DIR, 'data')

# test the working copy, not an installed version of exogas
sys.path.insert(0, REPO_DIR)
sys.path.insert(0, TESTS_DIR)

import exogas  # noqa: E402


def quiet(fn, *args, **kwargs):
    """Call fn without its print output (tqdm goes to stderr, which pytest captures)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def run_radial(**kwargs):
    sim = quiet(exogas.radial_simulation, **kwargs)
    quiet(sim.viscous_evolution)
    return sim


def run_vertical(**kwargs):
    sim = quiet(exogas.vertical_simulation, **kwargs)
    quiet(sim.vertical_evolution)
    return sim


def radial_masses(sim):
    """Total CO and C mass (Mearth) at each output epoch."""
    w = 2.0 * np.pi * sim.grid.rs * sim.grid.hs
    # einsum rather than matmul: some BLAS builds raise spurious floating-point warnings
    return np.einsum('rt,r->t', sim.Sigma_g[0], w), np.einsum('rt,r->t', sim.Sigma_g[1], w)


def data_path(name):
    return os.path.join(DATA_DIR, name)
