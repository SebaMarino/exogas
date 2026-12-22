"""Cross sections and radiation field behind the shielding tables (used by compute_fast_shielding.py,
compute_isotopologue_shielding.py and make_figures.py).

Inputs (Leiden database, Heays et al. 2017; the large ones downloaded, not committed, see README.md):
    CO_2019.txt   CO cross sections, Tex = 100 K, b = 1 km/s (made by make_CO_2019.py from CO.txt and the 2019 data)
    H2.txt   H2 cross sections (~300 K, ortho:para ~1, b ~1 km/s; see README.md)
    H.txt    H cross sections (Lyman series lines and continuum)
    C.txt    C cross sections (photoionisation continuum below 110.1 nm and bound-bound lines)
    H2O.txt, OH.txt   H2O and OH cross sections
    ISRF.dat   interstellar radiation field
"""
import numpy as np

try:  # numpy>=2.0
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

LAM_MIN, LAM_MAX = 91.2, 112.0  # nm: Lyman limit to the reddest CO dissociating band
DLAM = 2.0e-5                   # nm: grid step (CO lines with b = 1 km/s are ~3e-4 nm wide)

FILES = {'CO': 'CO_2019.txt'}   # cross-section files not called <species>.txt
TARGETS = ('CO', 'H2', 'C')     # processes at 91.2-112 nm: CO and H2 photodissociation, CI photoionisation


def load(species):
    """Cross sections of a species: wavelength (nm), photoabsorption, and the cross section of the
    process whose rate is tabulated (cm2): photodissociation for molecules, photoionisation for C,
    zero for H (H.txt has photoabsorption and photoionisation; H is only a shielder here)."""
    d = np.loadtxt(FILES.get(species, species + '.txt'), comments='#')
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
