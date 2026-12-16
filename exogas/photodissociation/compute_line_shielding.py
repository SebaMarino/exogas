"""Compute the shielding tables for CO and H2 photodissociation and CI photoionisation.

CO and H2 are photodissociated, and CI is photoionised, by photons between 91.2 and ~112 nm. In that
range CO, H2 and H (Lyman series) absorb in narrow lines that overlap only partly, and CI, H2O and OH
absorb in broad continua. Along a single ray through columns N_i, the shielding factor of process X
(X = CO, H2 or C) is
    f_X = int phi sigma_X exp(-sum_i N_i s_i) dlambda / int phi sigma_X dlambda
with phi the interstellar radiation field (ISRF.dat), sigma_X the photodissociation cross section of
CO or H2 or the photoionisation cross section of C, and s_i the photoabsorption cross sections (any
absorption removes the photon).

The line absorbers are tabulated together, and the continuum absorbers are applied separately in each
of 8 wavelength bins b (the "binned" method, option 1b in README.md):
    f_X = sum_b F_X,b(N_CO, N_H2, N_H) * g_C,X,b(N_C) * g_H2O,X,b(N_H2O) * g_OH,X,b(N_OH)
    F_X,b = int_b phi sigma_X exp(-N_CO s_CO - N_H2 s_H2 - N_H s_H) dlambda / int phi sigma_X dlambda
    g_Y,X,b(N) = int_b phi sigma_X exp(-N s_Y) dlambda / int_b phi sigma_X dlambda
Within a bin, the continuum transmission is assumed independent of the line transmission and of the
other continua. The bin edges (BIN_EDGES) were chosen separately for each X by
optimise_shielding_bins.py, which minimises the error against exact integrals for random columns.
On its independent test columns (N_CO 1e12-1e19, N_H2 1e14-3e22, N_H 1e14-1e22, N_C, N_H2O and N_OH
1e12-1e19 cm-2; samples with f_X > 1e-5), the binned method is within 0.1% in the median and within
13-16% for 99% of the samples (worst cases 28-41%). A single bin (a product of separate factors)
reaches factors of ~4-450 at large N_H2O.

Inputs (Leiden database, Heays et al. 2017; the large ones downloaded, not committed, see README.md):
    CO.txt   CO cross sections, Tex = 100 K, b = 1 km/s
    H2.txt   H2 cross sections (~300 K, ortho:para ~1, b ~1 km/s; see README.md)
    H.txt    H cross sections (Lyman series lines and continuum)
    C.txt    C cross sections (photoionisation continuum below 110.1 nm and bound-bound lines)
    H2O.txt, OH.txt   H2O and OH cross sections

Run from this folder to write line_shielding.npz (about a minute; optimise_shielding_bins.py, which
chooses BIN_EDGES, takes another 1.5 minutes):
    python compute_line_shielding.py

line_shielding.npz contains
    logN_CO, logN_H2, logN_H       axes of the line tables, log10 of column densities (cm-2), 8 points
                                   per decade (logN_H coarser below 1e16 cm-2, where H shields by < 0.4%)
    bin_edges_X                    wavelength edges (nm) of the 8 bins of X = CO, H2, C
    log10F_X                       log10 F_X,b, shape (8, len(logN_CO), len(logN_H2), len(logN_H)), floored
                                   at -30 and stored as float16 (rounding < 0.2% for F > 1e-4, < 2% above
                                   1e-30), which keeps the file ~7 MB
    log10f_X                       log10 of the line shielding alone, sum_b F_X,b (as log10F_X)
    logN_cont                      axis of the continuum tables, log10 N (cm-2), 20 points per decade
    log10g_Y_X                     log10 g_Y,X,b for Y = C, H2O, OH (float32), shape (8, len(logN_cont))
    k0_CO, k0_H2, k0_H2O, k0_OH    unshielded photodissociation rates in the ISRF (s-1)
    k0_C                           unshielded CI photoionisation rate in the ISRF (s-1)
    lam_min, lam_max               wavelength range of the shielding integrals (nm)
    description                    this summary
shielding_factor() below evaluates f_X from these tables. Below the grids the factors are ~1 (edge
values are used). Interpolating linearly in log10 and log10 N adds an error below ~4% (typically
~0.2%) for f > 1e-6.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from exogas.constants import year_s

try:  # numpy>=2.0
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

LAM_MIN, LAM_MAX = 91.2, 112.0  # nm: Lyman limit to the reddest CO dissociating band
DLAM = 2.0e-5                   # nm: grid step (CO lines with b = 1 km/s are ~3e-4 nm wide)
BLOCK = 50000                   # wavelength points per block (limits memory use)
PER_DEX = 8                     # grid points per decade (interpolation error < ~4%)
logN_CO = np.round(np.arange(10.0, 24.0 + 1e-9, 1.0 / PER_DEX), 6)
logN_H2 = np.round(np.arange(11.0, 24.0 + 1e-9, 1.0 / PER_DEX), 6)
logN_H = np.round(np.concatenate(([12.0, 13.0, 14.0, 14.5, 15.0, 15.5],  # coarser where f_X > 0.996
                                   np.arange(16.0, 25.0 + 1e-9, 1.0 / PER_DEX))), 6)
logN_cont = np.round(np.arange(10.0, 20.0 + 1e-9, 0.05), 6)  # CI, H2O and OH

TARGETS = ('CO', 'H2', 'C')     # CO and H2 photodissociation, CI photoionisation
CONTINUUM = ('C', 'H2O', 'OH')  # broad absorbers, applied per bin
# Bin edges (nm) of each target, from optimise_shielding_bins.py (8 bins, greedy splitting followed by
# coordinate descent on 0.02 nm micro-bins; see README.md).
BIN_EDGES = {
    'CO': (91.2, 96.44, 97.06, 105.36, 106.30, 106.32, 106.34, 106.66, 112.0),
    'H2': (91.2, 96.40, 97.26, 100.18, 102.82, 103.70, 104.36, 104.88, 112.0),
    'C': (91.2, 101.54, 104.14, 105.98, 106.52, 108.18, 109.18, 109.68, 112.0),
}


def load(species):
    """Cross sections of a species: wavelength (nm), photoabsorption, and the cross section of the
    process whose rate is tabulated (cm2): photodissociation for molecules, photoionisation for C,
    zero for H (H.txt has photoabsorption and photoionisation; H is only a shielder here)."""
    d = np.loadtxt(species + '.txt', comments='#')
    sig_rate = d[:, 2] if species != 'H' else np.zeros(len(d))
    return d[:, 0], d[:, 1], sig_rate


def sharp_threshold(lam, l, sr, s_on_grid):
    """Zero cross sections on lam between the last point of a photoionisation continuum (threshold)
    and the next point of the source grid l. Linear interpolation would otherwise turn the sharp
    threshold into a ramp (C.txt has points only at 110.107 and 110.120 nm), whose weakly absorbed
    photons make the CI self-shielding level off at ~1e-6-1e-8."""
    i = np.flatnonzero(sr > 0).max()  # last point of the continuum
    ramp = (lam > l[i]) & (lam < l[i + 1])
    return np.where(ramp, 0.0, s_on_grid), l[i]


def isrf(lam):
    """Interstellar radiation field (photons s-1 cm-2 nm-1) at lam, 0 outside ISRF.dat."""
    d = np.loadtxt('ISRF.dat', comments='#')
    return np.interp(lam, d[:, 0], d[:, 1], left=0.0, right=0.0)


def unshielded_rate(species):
    """Photodissociation (photoionisation for C) rate (s-1) in the ISRF, integrated on the union of the
    species' and the ISRF's wavelength grids, within the ISRF's range (C.txt has only three continuum
    points in the ISRF range, so its own grid would sample the radiation field too coarsely)."""
    l, _, sig_rate = load(species)
    l_isrf = np.loadtxt('ISRF.dat', comments='#')[:, 0]
    lam = np.union1d(l, l_isrf)
    lam = lam[(lam >= max(l[0], l_isrf[0])) & (lam <= min(l[-1], l_isrf[-1]))]  # where both are defined
    s = np.interp(lam, l, sig_rate)
    if species == 'C':
        s, _ = sharp_threshold(lam, l, sig_rate, s)
    return trapezoid(isrf(lam) * s, lam)


def cross_sections(lam):
    """Photoabsorption cross sections of all absorbers, and the cross sections of the tabulated
    processes, on the wavelength grid lam (cm2)."""
    s_abs, s_rate = {}, {}
    for species in ('CO', 'H2', 'H', 'C', 'H2O', 'OH'):
        l, sa, sr = load(species)
        s_abs[species] = np.interp(lam, l, sa, left=0.0, right=0.0)
        if species in TARGETS:
            s_rate[species] = np.interp(lam, l, sr, left=0.0, right=0.0)
        if species == 'C':  # photoionisation threshold at 110.1 nm
            s_abs['C'], edge = sharp_threshold(lam, l, sr, s_abs['C'])
            s_rate['C'], _ = sharp_threshold(lam, l, sr, s_rate['C'])
    return s_abs, s_rate, edge


def bin_slices(lam, edges):
    """Index ranges of lam inside each bin [edges[b], edges[b+1])."""
    i = np.searchsorted(lam, np.asarray(edges) - 0.5 * DLAM)
    i[-1] = len(lam)
    return [(i[b], i[b + 1]) for b in range(len(edges) - 1)]


def binned_line_tables(lam, s_abs, weights, logNs):
    """F[key][b, i, j, k] = sum over bin b of weights[key] * exp(-N_CO s_CO - N_H2 s_H2 - N_H s_H),
    for N_CO = 10**logNs[0][i], N_H2 = 10**logNs[1][j], N_H = 10**logNs[2][k].
    weights: dict key -> (w on lam, normalised to a total of 1; list of bin index ranges)."""
    N_CO, N_H2, N_H = (10.0 ** x for x in logNs)
    F = {key: np.zeros((len(sl), len(N_CO), len(N_H2), len(N_H))) for key, (_, sl) in weights.items()}
    for start in range(0, len(lam), BLOCK):
        stop = min(start + BLOCK, len(lam))
        b = slice(start, stop)
        E_CO = np.exp(-np.outer(N_CO, s_abs['CO'][b]))
        E_H2 = np.exp(-np.outer(N_H2, s_abs['H2'][b]))
        E_H = np.exp(-np.outer(N_H, s_abs['H'][b]))
        for key, (w, sl) in weights.items():
            for ib, (i0, i1) in enumerate(sl):
                lo, hi = max(i0, start) - start, min(i1, stop) - start  # part of this bin in the block
                if hi <= lo or not np.any(w[start + lo:start + hi]):
                    continue
                s = slice(lo, hi)
                wb = w[start + lo:start + hi]
                for k in range(len(N_H)):
                    with np.errstate(all='ignore'):  # spurious FP flags from some BLAS builds (results are finite)
                        F[key][ib, :, :, k] += (E_CO[:, s] * (wb * E_H[k, s])) @ E_H2[:, s].T
    return F


def binned_continuum_tables(s_abs_Y, w, sl, logN):
    """g[b, n]: transmission of absorber Y with column 10**logN[n], averaged over the weights w in
    bin b (1 for a bin without weight)."""
    N = 10.0 ** logN
    g = np.ones((len(sl), len(N)))
    for ib, (i0, i1) in enumerate(sl):
        wb = w[i0:i1]
        if wb.sum() > 0:
            g[ib] = np.array([np.sum(wb * np.exp(-n * s_abs_Y[i0:i1])) for n in N]) / wb.sum()
    return g


def log10_floor(f, floor=1.0e-300, dtype=np.float32):
    return np.log10(np.maximum(f, floor)).astype(dtype)


def shielding_factor(tables, X, N_CO, N_H2, N_H, N_C=0.0, N_H2O=0.0, N_OH=0.0):
    """Shielding factor f_X (X = 'CO', 'H2' or 'C') for column densities N_* (cm-2, scalars or arrays
    of the same shape), from the contents of line_shielding.npz (an np.load result or a dict).
    Columns below the grids use the edge values (no shielding); columns above them use the last
    values (a lower limit on the shielding)."""
    axes = (tables['logN_CO'], tables['logN_H2'], tables['logN_H'])
    shape = np.broadcast(N_CO, N_H2, N_H, N_C, N_H2O, N_OH).shape
    pts = np.stack([np.clip(np.log10(np.maximum(np.broadcast_to(N, shape), 1e-300)).ravel(), ax[0], ax[-1])
                    for N, ax in zip((N_CO, N_H2, N_H), axes)], axis=-1)
    logF = tables['log10F_' + X]
    f = np.zeros(pts.shape[0])
    for b in range(logF.shape[0]):
        Fb = 10.0 ** RegularGridInterpolator(axes, logF[b].astype(np.float64))(pts)
        for Y, N in (('C', N_C), ('H2O', N_H2O), ('OH', N_OH)):
            x = np.log10(np.maximum(np.broadcast_to(N, shape), 1e-300)).ravel()
            Fb = Fb * 10.0 ** np.interp(x, tables['logN_cont'], tables['log10g_%s_%s' % (Y, X)][b])
        f += Fb
    return f.reshape(shape)


def main():
    lam = np.arange(LAM_MIN, LAM_MAX + 0.5 * DLAM, DLAM)
    phi = isrf(lam)
    s_abs, s_rate, edge = cross_sections(lam)
    print('CI threshold made sharp at %.3f nm' % edge)
    weights, g = {}, {}
    for X in TARGETS:
        w = phi * s_rate[X]
        w = w / w.sum()
        sl = bin_slices(lam, BIN_EDGES[X])
        weights[X] = (w, sl)
        for Y in CONTINUUM:
            g[(Y, X)] = binned_continuum_tables(s_abs[Y], w, sl, logN_cont)
    F = binned_line_tables(lam, s_abs, weights, (logN_CO, logN_H2, logN_H))
    k0 = {s: unshielded_rate(s) for s in ('CO', 'H2', 'C', 'H2O', 'OH')}
    description = (
        "Shielding factors along a single ray for CO and H2 photodissociation and CI photoionisation, from\n"
        "photon counting with the ISRF (ISRF.dat) between %.1f and %.1f nm and Leiden database cross sections\n"
        "(Heays et al. 2017; CO: Tex=100 K, b=1 km/s). Photoabsorption cross sections in the exponent,\n"
        "photodissociation (photoionisation for C) cross sections as weights. Binned method:\n"
        "f_X = sum_b F_X,b(N_CO, N_H2, N_H) g_C,X,b(N_C) g_H2O,X,b(N_H2O) g_OH,X,b(N_OH), with 8 bins per X\n"
        "(bin_edges_X, nm). Axes are log10 column densities (cm-2); k0_* are unshielded rates in the ISRF\n"
        "(s-1). Made by compute_line_shielding.py (see README.md)." % (LAM_MIN, LAM_MAX))
    tables = {}
    for X in TARGETS:
        tables['bin_edges_' + X] = np.array(BIN_EDGES[X])
        tables['log10F_' + X] = log10_floor(F[X], floor=1.0e-30, dtype=np.float16)
        tables['log10f_' + X] = log10_floor(F[X].sum(axis=0), floor=1.0e-30, dtype=np.float16)
        for Y in CONTINUUM:
            tables['log10g_%s_%s' % (Y, X)] = log10_floor(g[(Y, X)])
    np.savez_compressed('line_shielding.npz', logN_CO=logN_CO, logN_H2=logN_H2, logN_H=logN_H,
                        logN_cont=logN_cont, **tables, **{'k0_' + s: k for s, k in k0.items()},
                        lam_min=LAM_MIN, lam_max=LAM_MAX, description=description)
    for s, k in k0.items():
        print('%-4s unshielded rate %.3e s-1 (lifetime %.1f yr)' % (s, k, 1.0 / k / year_s))


if __name__ == '__main__':
    main()
