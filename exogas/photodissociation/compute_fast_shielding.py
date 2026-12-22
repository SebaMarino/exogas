"""Compute fast_shielding.npz, the shielding tables used by vertical_simulation_multispec.

Along a ray with column densities N_i the shielding factor of process X (CO, H2, H2O or OH
photodissociation, CI photoionisation) is f_X = int phi sigma_X exp(-sum_i N_i s_i) dlambda / int phi sigma_X dlambda (see
cross_sections.py, whose cross sections and radiation field are used here). CO and H2 are dissociated and CI is ionised
only below 112 nm (grid step 2e-5 nm), but 70-75% of the dissociation of H2O and OH is by photons between
112 and 265 nm, so the grid continues there in steps of 2e-4 nm, with H Ly alpha, the CI lines and CO's
B-X and A-X bands (as calculated lines, see make_CO_2019.py).
Two representations are computed:

1. CO + CI only (the default species): f_X tabulated exactly against (N_CO, N_CI), and its average over
   an isotropic radiation field from one side, <f_X> = int_0^1 f_X(N_CO/mu, N_CI/mu) dmu.
2. Any mix of CO, H2, H, CI, H2O and OH: Q "effective wavelengths" q with weights w and cross sections s,
       f_X = sum_q w_Xq exp(-tau_Xq),   tau_Xq = sum_i N_i s_Xqi
   fitted to exact integrals for random columns. The form is that of the exact integral, so f_X is always
   positive, decreases with every column and is 1 without gas. The average over an isotropic field is
   exact for each term, <exp(-tau/mu)> = E2(tau), the exponential integral.

The fit of each X: (a) candidate wavelengths are clusters of the full grid in log cross section, and
non-negative least squares picks and weights a few hundred; (b) the most similar are merged until Q
remain; (c) weights and cross sections are refined with L-BFGS, minimising the mean of e^2 + e^8, where e
is the error of ln f in units of 10%, down-weighted below f = 1e-5 and ignored below 1e-8. The e^8 term
holds down the largest errors. No gas state from a simulation is used in the fit.

Run from this folder, with the inputs of cross_sections.py present (uses all but one core):
    python compute_fast_shielding.py [Q, default 320] [refinement iterations, default 2000]
It takes about 10 minutes. With --targets H2O,OH (for example) only those are fitted again and the rest is kept
from the present fast_shielding.npz. With --test-reference it only writes the exact integrals that the tests compare
the tables with (tests/data/reference_shielding.npz).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')  # one thread per process
import sys
import time
import shutil
import tempfile
import multiprocessing
import numpy as np
from scipy.optimize import minimize, nnls
import cross_sections as cs

ABSORBERS = ('CO', 'H2', 'H', 'C', 'H2O', 'OH')
TARGETS = ('CO', 'H2', 'C', 'H2O', 'OH')
LAM_END, DLAM_FAR = 265.0, 2.0e-4  # nm: end of the grid (OH dissociates up to 264.9 nm) and its step beyond 112 nm
LO = np.array([11., 13., 14., 11., 11., 11.])    # ranges of log10 N of the random columns
HI = np.array([22., 24., 24., 19.5, 19.5, 19.5])
# H2O and OH still dissociate behind larger columns of CI, H2O and OH (> 112 nm), and reach them in simulations
HI_FAR = np.array([22., 24., 24., 21.5, 24., 22.])
FAR_TARGETS = ('H2O', 'OH')  # fitted to and tested on columns up to HI_FAR
NTRAIN, NTEST, SEED_TRAIN, SEED_TEST = 60000, 10000, 11, 12
FMIN = 1.0e-8
logN_CO = np.round(np.arange(10., 25. + 1e-9, 1. / 16), 6)
logN_C = np.round(np.arange(12., 21. + 1e-9, 1. / 32), 6)
BLOCK = 32768
_S = _W = None


def _init(tmp):
    global _S, _W
    _S = np.load(tmp + '/S.npy', mmap_mode='r')
    _W = np.load(tmp + '/W.npy', mmap_mode='r')
    np.seterr(all='ignore')  # some BLAS builds raise spurious flags


def _exact(x):
    N = np.where(x < 0., 0., 10.0 ** x).astype(np.float32)
    f = np.zeros((len(x), len(_W)))
    for a in range(0, _S.shape[1], BLOCK):
        f += (np.exp(-(N @ _S[:, a:a + BLOCK])) @ _W[:, a:a + BLOCK].T).astype(np.float64)
    return f


def random_columns(n, seed, hi=HI):
    """log10 N of ABSORBERS, log-uniform; negative for absent absorbers."""
    r = np.random.default_rng(seed)
    x = r.uniform(LO, hi, (n, 6))
    x[:, 1:][r.random((n, 5)) < 0.35] = -9.
    x[:, 0][r.random(n) < 0.1] = -9.
    x[r.random(n) < 0.08, 3:] = -9.  # line absorbers only
    return x


def _pair_block(a):
    """Contribution of a block of wavelengths to f_CO and f_C on the (N_CO, N_C) grid."""
    b = slice(a, a + BLOCK)
    E = np.exp(-np.outer(10. ** logN_CO, _S[0, b]))
    C = np.exp(-np.outer(10. ** logN_C, _S[3, b]))
    return np.stack([(E * _W[t, b]) @ C.T for t in (0, 2)])


def angle_average(logf, dx, dy, nmu=64):
    """int_0^1 f(N/mu) dmu of a table of ln f on uniform grids of log10 N (Gauss-Legendre in mu**0.5,
    bilinear in ln f, extrapolated linearly above the grid)."""
    g, w = np.polynomial.legendre.leggauss(nmu)
    u = 0.5 * (g + 1.)
    out = 0.
    I, J = np.meshgrid(np.arange(logf.shape[0], dtype=float), np.arange(logf.shape[1], dtype=float), indexing='ij')
    for mu, wk in zip(u ** 2, w * u):
        x, y = I - np.log10(mu) / dx, J - np.log10(mu) / dy
        i = np.minimum(x.astype(int), logf.shape[0] - 2)
        j = np.minimum(y.astype(int), logf.shape[1] - 2)
        p, q = x - i, y - j
        out = out + wk * np.exp((1 - p) * ((1 - q) * logf[i, j] + q * logf[i, j + 1])
                                + p * ((1 - q) * logf[i + 1, j] + q * logf[i + 1, j + 1]))
    return out


def evaluate(p, x):
    Q = len(p) // (1 + x.shape[1])
    N = np.where(x < 0., 0., 10.0 ** x)
    s = np.exp(p[Q:].reshape(Q, -1))
    return np.concatenate([np.exp(-np.minimum(N[a:a + 4000] @ s.T, 700.)) @ np.exp(p[:Q])
                           for a in range(0, len(x), 4000)])


def candidates(t, K, seed=0):
    """Centres (ln s) of K clusters of wavelengths, half drawn by weight, half uniformly (k-means)."""
    W = np.asarray(_W[t], dtype=float)
    r = np.random.default_rng(seed)
    i = np.sort(np.concatenate([r.choice(len(W), 15000, p=W / W.sum()), r.choice(np.flatnonzero(W > 0), 25000)]))
    L = np.log(np.maximum(np.asarray(_S)[:, i].T.astype(float), 1.0e-26))
    c = L[r.choice(len(L), K, replace=False)]
    for _ in range(6):
        k = np.concatenate([(-2 * L[a:a + 5000] @ c.T + (c ** 2).sum(1)).argmin(1) for a in range(0, len(L), 5000)])
        n = np.bincount(k, minlength=K)
        m = np.stack([np.bincount(k, L[:, j], K) / np.maximum(n, 1) for j in range(L.shape[1])], 1)
        c = np.where((n > 0)[:, None], m, c)
    return c


def merge(w, c, Q):
    """Merge the closest pairs of effective wavelengths (in ln s, weighted by w) until Q remain."""
    w, c = w.copy(), c.copy()
    while len(w) > Q:
        D = ((c[:, None] - c[None]) ** 2).sum(2) * (w[:, None] * w[None] / (w[:, None] + w[None])) ** 0.25
        np.fill_diagonal(D, np.inf)
        i, j = np.unravel_index(D.argmin(), D.shape)
        c[i] = (w[i] * c[i] + w[j] * c[j]) / (w[i] + w[j])
        w[i] += w[j]
        w, c = np.delete(w, j), np.delete(c, j, 0)
    return w / w.sum(), c


def fit(args):
    t, Q, maxiter, x, f, xt, ft = args
    ok = f > FMIN
    N, y = np.where(x[ok] < 0., 0., 10.0 ** x[ok]), np.log(f[ok])
    wt = np.clip((np.log10(f[ok]) + 9.) / 4., 0.1, 1.) * 10.
    c = candidates(t, 1500)
    i = slice(0, 5000)
    w, _ = nnls(np.exp(-(N[i] @ np.exp(c).T)) * (wt[i] / f[ok][i])[:, None], wt[i], maxiter=30000)
    w, c = merge(w[w > 0], c[w > 0], Q)
    n, m = N.shape

    def loss(p):
        a, s = np.exp(p[:Q]), np.exp(p[Q:].reshape(Q, m))
        u, ga, gs = 0., np.zeros(Q), np.zeros((Q, m))
        for i in range(0, n, 2000):
            b = slice(i, i + 2000)
            T = a * np.exp(-np.minimum(N[b] @ s.T, 700.))
            F = T.sum(1) + 1.0e-300
            e = (np.log(F) - y[b]) * wt[b]
            u += np.sum(e ** 2 + e ** 8) / n
            G = ((2 * e + 8 * e ** 7) * wt[b] / F / n)[:, None] * T
            ga += G.sum(0)
            gs -= (G.T @ N[b]) * s
        d = a.sum() - 1.  # f = 1 without gas
        return u + 1.0e4 * d * d, np.concatenate([ga + 2.0e4 * d * a, gs.ravel()])

    p = np.concatenate([np.log(w), c.ravel()])
    bounds = [(-45., 0.)] * Q + [(np.log(1.0e-28), np.log(1.0e-12))] * (m * Q)
    p = minimize(loss, p, jac=True, method='L-BFGS-B', bounds=bounds,
                 options=dict(maxiter=maxiter, maxfun=2 * maxiter, maxcor=40, ftol=1e-13, gtol=1e-10)).x
    p[:Q] -= np.log(np.exp(p[:Q]).sum())
    good = ft > 1.0e-5
    err = np.abs(evaluate(p, xt[good]) / ft[good] - 1.)
    return t, p, err


def wavelength_grid(step_far=DLAM_FAR):
    """Wavelengths (nm) and the width of each: fine below 112 nm (as in cross_sections.py), coarser above."""
    near = np.arange(cs.LAM_MIN, cs.LAM_MAX + 0.5 * cs.DLAM, cs.DLAM)
    far = np.arange(near[-1] + 0.5 * (cs.DLAM + step_far), LAM_END, step_far)
    return np.concatenate([near, far]), np.repeat([cs.DLAM, step_far], [len(near), len(far)]), len(near)


def cross_sections(step_far=DLAM_FAR):
    """Absorption cross sections of ABSORBERS and normalised weights of TARGETS on the grid; the number of
    points below 112 nm."""
    lam, width, near = wavelength_grid(step_far)
    s_abs, s_rate, _ = cs.cross_sections(lam)
    for X in TARGETS:
        if X not in s_rate:
            l, _, sr = cs.load(X)
            s_rate[X] = np.interp(lam, l, sr, left=0., right=0.)
        if X in cs.TARGETS:
            s_rate[X][near:] = 0.  # nothing but round-off in the source files
    W = np.stack([cs.isrf(lam) * width * s_rate[X] for X in TARGETS])
    return np.stack([s_abs[s] for s in ABSORBERS]), W / W.sum(axis=1, keepdims=True), near


def shared_cross_sections(tmp):
    """Write the absorption cross sections and normalised weights where the worker processes read them."""
    S, W, near = cross_sections()
    np.save(tmp + '/S.npy', S.astype(np.float32))
    np.save(tmp + '/W.npy', W.astype(np.float32))
    return near


def test_reference():
    """Exact integrals along single rays: 500 of the random test columns, 200 with CO and CI only, and 300 of
    the test columns with larger CI, H2O and OH (for the H2O and OH targets)."""
    r = np.random.default_rng(3)
    pair = np.full((200, 6), -9.)
    pair[:, 0], pair[:, 3] = r.uniform(12., 22., 200), r.uniform(12., 19., 200)
    x = np.concatenate([random_columns(NTEST, SEED_TEST)[:500], pair,
                        random_columns(NTEST, SEED_TEST, HI_FAR)[:300]])
    with tempfile.TemporaryDirectory() as tmp:
        shared_cross_sections(tmp)
        _init(tmp)
        f = _exact(x)
    np.savez_compressed('../../tests/data/reference_shielding.npz', absorbers=np.array(ABSORBERS),
                        targets=np.array(TARGETS), logN=x, f=f)


def main():
    if '--test-reference' in sys.argv:
        return test_reference()
    args = sys.argv[1:]
    todo, old = TARGETS, None
    if '--targets' in args:
        i = args.index('--targets')
        todo = tuple(args[i + 1].split(','))
        del args[i:i + 2]
        with np.load('fast_shielding.npz') as t:
            old = {k: t[k] for k in t.files if k[:2] in ('w_', 's_') or k[:3] == 'lnf'}
    Q = int(args[0]) if len(args) > 0 else 320
    maxiter = int(args[1]) if len(args) > 1 else 2000
    out = args[2] if len(args) > 2 else 'fast_shielding.npz'
    t0 = time.time()
    np.seterr(all='ignore')
    tmp = tempfile.mkdtemp()  # cross sections shared with the worker processes
    try:
        near = shared_cross_sections(tmp)
        nproc = max(1, multiprocessing.cpu_count() - 1)
        with multiprocessing.get_context('spawn').Pool(nproc, _init, (tmp,)) as pool:
            if old is None:
                F = sum(pool.imap_unordered(_pair_block, range(0, near, BLOCK)))
            ranges = [hi for hi, far in ((HI, False), (HI_FAR, True)) if any((X in FAR_TARGETS) == far for X in todo)]
            xs = [random_columns(n, seed, hi) for hi in ranges for n, seed in ((NTRAIN, SEED_TRAIN), (NTEST, SEED_TEST))]
            fs = [np.concatenate(pool.map(_exact, [x[i:i + 25] for i in range(0, len(x), 25)])) for x in xs]
            print('exact integrals done in %.0f s' % (time.time() - t0), flush=True)
            sets = {X: 2 * (len(ranges) - 1) if X in FAR_TARGETS else 0 for X in todo}
            fits = pool.map(fit, [(TARGETS.index(X), Q, maxiter, xs[j], fs[j][:, TARGETS.index(X)], xs[j + 1],
                                   fs[j + 1][:, TARGETS.index(X)]) for X, j in sets.items()], chunksize=1)
    finally:
        shutil.rmtree(tmp)
    tables = {} if old is None else old
    for k, X in enumerate(('CO', 'C') if old is None else ()):
        logf = np.log(np.maximum(F[k], 1.0e-300))
        tables['lnf_CO_C_' + X] = logf.astype(np.float32)
        avg = angle_average(logf, logN_CO[1] - logN_CO[0], logN_C[1] - logN_C[0])
        tables['lnfavg_CO_C_' + X] = np.log(np.maximum(avg, 1.0e-300)).astype(np.float32)
    for t, p, err in fits:
        X = TARGETS[t]
        tables['w_' + X], tables['s_' + X] = np.exp(p[:Q]), np.exp(p[Q:].reshape(Q, -1))
        print('%-3s %d effective wavelengths, %d test columns with f > 1e-5: error median %.2f%%, 99%% %.1f%%, max %.1f%%'
              % (X, Q, len(err), 100 * np.median(err), 100 * np.percentile(err, 99), 100 * err.max()))
    np.savez_compressed(out, logN_CO=logN_CO, logN_C=logN_C, absorbers=np.array(ABSORBERS), **tables,
                        **{'k0_' + s: cs.unshielded_rate(s) for s in ('CO', 'H2', 'C', 'H2O', 'OH')},
                        description=__doc__)
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
