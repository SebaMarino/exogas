"""Compute isotopologue_shielding.npz: shielding of 12CO, 13CO and C18O photodissociation, used by
vertical_simulation_multispec when 13CO or C18O are tracked.

The method is that of compute_fast_shielding.py (effective wavelengths fitted to exact integrals), with 8
absorbers: the three isotopologues shield themselves and each other, and H2, H, CI, H2O and OH shield them
all. The three cross sections come from one data set, so that their lines are placed consistently: the
files {12C16O,13C16O,12C18O}_Tex100K_b1km.s-1.hdf5 (excitation temperature 100 K, Doppler width 1 km/s;
model of Visser et al. 2009, updated in 2019, 90-108 nm). They are not in this repository (25 MB each).

Run from this folder, with the inputs of cross_sections.py present and h5py installed:
    python compute_isotopologue_shielding.py FOLDER_WITH_HDF5_FILES [Q, default 320] [iterations, default 1500]
It takes about 5 minutes, and also writes tests/data/reference_isotopologue_shielding.npz, exact integrals
that the tests compare the table with. --test-reference as the second argument writes only that file.
"""
import os
import sys
import time
import tempfile
import multiprocessing
import numpy as np
import compute_fast_shielding as cf  # sets one thread per process
import cross_sections as cs

ISOTOPOLOGUES = {'CO': '12C16O', '13CO': '13C16O', 'C18O': '12C18O'}
OTHERS = ('H2', 'H', 'C', 'H2O', 'OH')
ABSORBERS = tuple(ISOTOPOLOGUES) + OTHERS
LAM_END = 108.0  # nm, end of the CO files
NTRAIN, NTEST, SEED_TRAIN, SEED_TEST = 60000, 10000, 21, 22
INTERSTELLAR = (77., 560.)  # 12CO/13CO and 12CO/C18O


def cross_sections(folder):
    """Absorption cross sections of ABSORBERS, normalised weights and unshielded rates (s-1) of the isotopologues."""
    import h5py
    lam = np.arange(cs.LAM_MIN, LAM_END, cs.DLAM)
    others, _, _ = cs.cross_sections(lam)
    S, W = [], []
    for name in ISOTOPOLOGUES.values():
        with h5py.File(os.path.join(folder, name + '_Tex100K_b1km.s-1.hdf5'), 'r') as f:
            l = f['wavelength'][:]
            S.append(np.interp(lam, l, f['photoabsorption'][:]))
            W.append(cs.isrf(lam) * np.interp(lam, l, f['photodissociation'][:]) * cs.DLAM)
    W = np.array(W)
    k0 = W.sum(axis=1)
    return np.array(S + [others[s] for s in OTHERS]), W / k0[:, None], k0


def random_columns(n, seed):
    """log10 N of ABSORBERS (negative if absent). 13CO and C18O have up to 10**3.5 and 10**4.5 times less
    column than 12CO; the other absorbers are independent."""
    r = np.random.default_rng(seed)
    x = np.empty((n, 8))
    x[:, 0] = r.uniform(11., 22., n)
    x[:, 1] = x[:, 0] - r.uniform(0., 3.5, n)
    x[:, 2] = x[:, 0] - r.uniform(0.5, 4.5, n)
    x[:, 3:] = r.uniform([13., 14., 11., 11., 11.], [24., 24., 19.5, 19.5, 19.5], (n, 5))
    others = x[:, 3:]
    others[r.random((n, 5)) < 0.35] = -9.
    x[r.random(n) < 0.15, 3:] = -9.
    return x


def interstellar_columns():
    """12CO columns of 1e12-1e21 cm-2 with 13CO and C18O at interstellar ratios, without and with CI (1e17 cm-2)."""
    n = np.linspace(12., 21., 46)
    x = np.full((92, 8), -9.)
    x[:, 0] = np.tile(n, 2)
    x[:, 1:3] = x[:, :1] - np.log10(INTERSTELLAR)
    x[46:, 5] = 17.
    return x


def main():
    folder = os.path.expanduser(sys.argv[1])
    only_reference = '--test-reference' in sys.argv
    args = [a for a in sys.argv[2:] if a != '--test-reference']
    Q = int(args[0]) if len(args) > 0 else 320
    maxiter = int(args[1]) if len(args) > 1 else 1500
    t0 = time.time()
    np.seterr(all='ignore')
    with tempfile.TemporaryDirectory() as tmp:
        S, W, k0 = cross_sections(folder)
        np.save(tmp + '/S.npy', S.astype(np.float32))
        np.save(tmp + '/W.npy', W.astype(np.float32))
        with multiprocessing.get_context('spawn').Pool(max(1, multiprocessing.cpu_count() // 2), cf._init, (tmp,)) as pool:
            def exact(x):
                return np.concatenate(pool.map(cf._exact, [x[i:i + 25] for i in range(0, len(x), 25)]))
            xt = random_columns(NTEST, SEED_TEST)
            xr = np.concatenate([xt[:300], interstellar_columns()])
            np.savez_compressed('../../tests/data/reference_isotopologue_shielding.npz', logN=xr, f=exact(xr),
                                absorbers=np.array(ABSORBERS), targets=np.array(list(ISOTOPOLOGUES)))
            if only_reference:
                return
            x = random_columns(NTRAIN, SEED_TRAIN)
            f, ft = exact(x), exact(xt)
            print('exact integrals done in %.0f s' % (time.time() - t0), flush=True)
            fits = pool.map(cf.fit, [(t, Q, maxiter, x, f[:, t], xt, ft[:, t]) for t in range(3)], chunksize=1)
    tables = {}
    for (t, p, err), X in zip(fits, ISOTOPOLOGUES):
        tables['w_' + X], tables['s_' + X] = np.exp(p[:Q]), np.exp(p[Q:].reshape(Q, -1))
        tables['k0_' + X] = k0[t]
        print('%-4s lifetime %.1f yr, %d effective wavelengths, %d test columns with f > 1e-5: error median %.2f%%, 99%% %.1f%%, max %.1f%%'
              % (X, 1. / (k0[t] * 3.156e7), Q, len(err), 100 * np.median(err), 100 * np.percentile(err, 99), 100 * err.max()))
    np.savez_compressed('isotopologue_shielding.npz', absorbers=np.array(ABSORBERS), description=__doc__, **tables)
    print('finished in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
