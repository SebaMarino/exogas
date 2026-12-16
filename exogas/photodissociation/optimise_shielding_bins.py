"""Choose the wavelength bins of the binned shielding method (BIN_EDGES in compute_line_shielding.py).

The binned method approximates the shielding factor of process X (CO or H2 photodissociation, CI
photoionisation) as
    f_X = sum_b F_X,b(N_CO, N_H2, N_H) * prod_Y g_Y,X,b(N_Y)        (Y = C, H2O, OH)
which is exact if, within each bin, the continuum transmission of each Y is independent of the line
transmission and of the other continua. This script chooses the bin edges that minimise the error:

1. Exact shielding factors, by photon counting on the full wavelength grid, for random column sets
   (log-uniform in N_CO 1e12-1e19, N_H2 1e14-3e22, N_H 1e14-1e22, N_C, N_H2O 1e12-1e19, N_OH 1e12-3e18
   cm-2; each continuum absorber left out in a quarter of the sets): a training set and an independent
   test set. For each set, the line-shielded weight is also summed in 0.02 nm micro-bins.
2. For each micro-bin, the continuum transmission sums on a grid of N_Y, so that the binned
   approximation for any choice of edges on the micro-bin grid costs only a few array operations.
3. Per target, bins are added one at a time where they reduce the error most (greedy splitting),
   then each edge is moved to its best position with the others fixed (coordinate descent), until no
   edge moves. Simulated annealing (random moves accepted with a Metropolis rule) did not improve on
   this, so it is not used. The objective is the rms of |log10(f_approx / f_exact)| over the training
   sets with f_exact > 1e-5.

Run from this folder (about 5 minutes):
    python optimise_shielding_bins.py [number of bins, default 8]
It prints the edges, to be copied into BIN_EDGES, and the errors on the test set.
"""
import sys
import time
import numpy as np
import compute_line_shielding as cls

NTRAIN, NTEST = 6000, 3000
SEED_TRAIN, SEED_TEST = 1, 2
MICRO = 0.02     # nm, width of the micro-bins
FMIN = 1e-5      # samples with smaller exact shielding factors are ignored
LOGN_G = np.round(np.arange(10.0, 20.0 + 1e-9, 0.05), 4)  # N_Y grid of the micro-bin transmission sums
RANGES = dict(CO=(12, 19), H2=(14, 22.5), H=(14, 22), C=(12, 19), H2O=(12, 19), OH=(12, 18.5))
Y = cls.CONTINUUM


def setup():
    lam = np.arange(cls.LAM_MIN, cls.LAM_MAX + 0.5 * cls.DLAM, cls.DLAM)
    phi = cls.isrf(lam)
    s_abs, s_rate, _ = cls.cross_sections(lam)
    s_abs = {k: v.astype(np.float32) for k, v in s_abs.items()}
    edges = np.union1d(np.round(np.arange(cls.LAM_MIN, cls.LAM_MAX + 1e-9, MICRO), 6), [110.11])  # CI threshold
    idx = np.searchsorted(lam, edges[:-1])
    dlam = np.gradient(lam)
    w = {X: (phi * s_rate[X] * dlam / np.sum(phi * s_rate[X] * dlam)).astype(np.float32) for X in cls.TARGETS}
    return s_abs, edges, idx, w


def reference(nsamp, seed, s_abs, idx, w):
    """Exact shielding factors and micro-bin sums of the line-shielded weights for random columns."""
    rng = np.random.default_rng(seed)
    logN = {s: rng.uniform(*RANGES[s], nsamp) for s in RANGES}
    for y in Y:
        logN[y][rng.random(nsamp) < 0.25] = 8.0  # absorber left out
    F = {X: np.zeros((nsamp, len(idx)), np.float32) for X in cls.TARGETS}
    exact = {X: np.zeros(nsamp) for X in cls.TARGETS}
    for i in range(nsamp):
        N = {s: np.float32(10.0 ** logN[s][i]) for s in logN}
        T_lines = np.exp(-(N['CO'] * s_abs['CO'] + N['H2'] * s_abs['H2'] + N['H'] * s_abs['H']))
        T_cont = np.exp(-(N['C'] * s_abs['C'] + N['H2O'] * s_abs['H2O'] + N['OH'] * s_abs['OH']))
        for X in cls.TARGETS:
            wT = w[X] * T_lines
            F[X][i] = np.add.reduceat(wT, idx)
            exact[X][i] = float((wT * T_cont).sum(dtype=np.float64))
    return logN, F, exact


class Scorer:
    """Binned approximation, for edges given as indices into the micro-bin edges."""

    def __init__(self, logN, F, exact, H, W):
        self.ok = exact > FMIN
        self.ex = exact[self.ok]
        self.CF = np.concatenate([np.zeros((len(exact), 1)), np.cumsum(F.astype(float), 1)], 1)[self.ok]
        self.CW = np.concatenate([[0], np.cumsum(W.astype(float))])
        self.CH = {y: np.concatenate([np.zeros((1, len(LOGN_G))), np.cumsum(H[y], 0)], 0) for y in Y}
        self.j, self.fr = {}, {}
        for y in Y:
            x = np.clip((logN[y][self.ok] - LOGN_G[0]) / (LOGN_G[1] - LOGN_G[0]), 0, len(LOGN_G) - 1 - 1e-9)
            self.j[y] = x.astype(int)
            self.fr[y] = x - self.j[y]

    def contrib(self, a, b):
        """Contributions (samples, bins) of the bins [a, b)."""
        F = self.CF[:, b] - self.CF[:, a]
        W = self.CW[b] - self.CW[a]
        out = F
        for y in Y:
            G = (self.CH[y][b] - self.CH[y][a]) / np.where(W > 0, W, 1)[:, None]
            G = np.where(W[:, None] > 0, G, 1.0)
            out = out * (G[:, self.j[y]] * (1 - self.fr[y]) + G[:, self.j[y] + 1] * self.fr[y]).T
        return out

    def err(self, e):
        e = np.asarray(e)
        return np.abs(np.log10(np.maximum(self.contrib(e[:-1], e[1:]).sum(1), 1e-300) / self.ex))

    def rms(self, e):
        return np.sqrt(np.mean(self.err(e) ** 2))


def greedy(sc, nbins):
    M = sc.CF.shape[1] - 1
    e = [0, M]
    while len(e) - 1 < nbins:
        c = {i: sc.contrib(np.array([e[i]]), np.array([e[i + 1]]))[:, 0] for i in range(len(e) - 1)}
        tot = sum(c.values())
        best = (np.inf, None)
        for i in range(len(e) - 1):
            p = np.arange(e[i] + 1, e[i + 1])
            if len(p) == 0:
                continue
            new = ((tot - c[i])[:, None] + sc.contrib(np.full(len(p), e[i]), p)
                   + sc.contrib(p, np.full(len(p), e[i + 1])))
            r = np.sqrt(np.mean(np.log10(np.maximum(new, 1e-300) / sc.ex[:, None]) ** 2, 0))
            if r.min() < best[0]:
                best = (r.min(), int(p[r.argmin()]))
        e = sorted(e + [best[1]])
    return e


def descend(sc, e):
    e = list(e)
    cur = sc.rms(e)
    for _ in range(20):
        moved = False
        for i in range(1, len(e) - 1):
            cand = np.arange(e[i - 1] + 1, e[i + 1])[::max(1, (e[i + 1] - e[i - 1]) // 200)]
            vals = [sc.rms(e[:i] + [int(p)] + e[i + 1:]) for p in cand]
            k = int(np.argmin(vals))
            if vals[k] < cur - 1e-12 and int(cand[k]) != e[i]:
                e[i], cur, moved = int(cand[k]), vals[k], True
        if not moved:
            break
    return e


def main():
    nbins = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    t0 = time.time()
    s_abs, edges, idx, w = setup()
    train = reference(NTRAIN, SEED_TRAIN, s_abs, idx, w)
    test = reference(NTEST, SEED_TEST, s_abs, idx, w)
    print('reference sets done in %.0f s' % (time.time() - t0))
    E = {y: [np.exp(-(10.0 ** n) * s_abs[y]) for n in LOGN_G] for y in Y}
    for X in cls.TARGETS:
        W = np.add.reduceat(w[X], idx)
        H = {y: np.array([np.add.reduceat(w[X] * e, idx) for e in E[y]]).T for y in Y}
        sc_tr, sc_te = (Scorer(d[0], d[1][X], d[2][X], H, W) for d in (train, test))
        e = descend(sc_tr, greedy(sc_tr, nbins))
        M = len(W)
        pct = lambda x: '%.1f%%' % (100 * (10 ** x - 1))
        for name, ee in (('one bin (product)', [0, M]), ('%d equal bins' % nbins,
                         np.round(np.linspace(0, M, nbins + 1)).astype(int)), ('%d optimised bins' % nbins, e)):
            x = sc_te.err(ee)
            print('%-3s %-20s test errors: median %s, 99%% %s, max %s' % (X, name, pct(np.median(x)),
                  pct(np.percentile(x, 99)), pct(x.max())))
        print("    '%s': (%s)," % (X, ', '.join('%.2f' % edges[i] for i in e)))
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
