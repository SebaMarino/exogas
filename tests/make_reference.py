"""Build the stored data the tests compare against.

    python tests/make_reference.py               # everything
    python tests/make_reference.py --snapshots   # only the regression snapshots (seconds)
    python tests/make_reference.py --references  # only the accuracy references, radial and vertical (minutes)
    python tests/make_reference.py --vertical-references  # only the vertical accuracy references

Regenerate the snapshots only when you change the results on purpose (new
physics or numerics), after checking that the accuracy tests still pass.
Regenerate the accuracy references only when tests/cases.py changes, or when
a more accurate scheme can produce a better reference (they are made with
dt0=REFERENCE_DT).
"""
import argparse
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import REPO_DIR, data_path, run_radial, run_vertical  # noqa: E402
import cases  # noqa: E402


def git_commit():
    try:
        out = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=REPO_DIR,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return 'unknown'


def make_reference(name):
    sim = run_radial(**cases.accuracy_kwargs(name, dt0=cases.REFERENCE_DT))
    np.savez_compressed(data_path('reference_%s.npz' % name), ts=sim.ts, Sigma_g=sim.Sigma_g,
                        rs=sim.grid.rs, hs=sim.grid.hs, dt=sim.dt, commit=git_commit())
    return name, sim.Nt


def make_vertical_reference(name):
    sim = run_vertical(**cases.vertical_accuracy_kwargs(name, dt_tol=cases.VERTICAL_REFERENCE_DT_TOL))
    np.savez_compressed(data_path('reference_vertical_%s.npz' % name), ts=sim.ts, rhos=sim.rhos,
                        zs=sim.zs, dz=sim.dz, commit=git_commit())
    return name, sim.Nt


def make_snapshots():
    sim = run_radial(**cases.SNAPSHOT_RADIAL)
    np.savez_compressed(data_path('snapshot_radial.npz'), ts=sim.ts, Sigma_g=sim.Sigma_g,
                        rs=sim.grid.rs, commit=git_commit())
    print('wrote snapshot_radial.npz (%d simulated epochs)' % sim.Nt)

    sim = run_vertical(**cases.SNAPSHOT_VERTICAL)
    np.savez_compressed(data_path('snapshot_vertical.npz'), ts=sim.ts, rhos=sim.rhos,
                        zs=sim.zs, commit=git_commit())
    print('wrote snapshot_vertical.npz (%d simulated epochs)' % sim.Nt)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--snapshots', action='store_true')
    p.add_argument('--references', action='store_true')
    p.add_argument('--vertical-references', action='store_true')
    a = p.parse_args()
    both = not (a.snapshots or a.references or a.vertical_references)
    os.makedirs(data_path(''), exist_ok=True)
    if a.snapshots or both:
        make_snapshots()
    if a.references or both:
        print('building %d accuracy references in parallel (a few minutes)...' % len(cases.ACCURACY_CASES))
        with Pool(len(cases.ACCURACY_CASES)) as pool:
            for name, dt in pool.imap_unordered(make_reference, cases.ACCURACY_CASES):
                print('wrote reference_%s.npz (%d epochs, dt <= %g yr)' % (name, dt, cases.REFERENCE_DT))
    if a.references or a.vertical_references or both:
        print('building %d vertical accuracy references in parallel...' % len(cases.VERTICAL_ACCURACY_CASES))
        with Pool(len(cases.VERTICAL_ACCURACY_CASES)) as pool:
            for name, n in pool.imap_unordered(make_vertical_reference, cases.VERTICAL_ACCURACY_CASES):
                print('wrote reference_vertical_%s.npz (%d steps, dt_tol=%g)' % (name, n, cases.VERTICAL_REFERENCE_DT_TOL))
