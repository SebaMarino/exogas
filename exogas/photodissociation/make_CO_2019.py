"""Make CO_2019.txt, the 12C16O cross sections behind all the shielding tables of exogas.

CO.txt (Leiden database, last modified 2017-03-01, Tex = 100 K, b = 1 km/s) has no lines from rotational
levels J >= 10, which hold ~6% of the molecules at 100 K. The file 12C16O_Tex100K_b1km.s-1.hdf5
(A. Heays, 2019-07-10; same model, temperature and Doppler width; 90-108 nm) has them, and the same lines
otherwise. CO_2019.txt has the columns of CO.txt and is made of

  90-108 nm    the 2019 cross sections (all of the photodissociation in the interstellar radiation field);
  108-170 nm   the C-X, B-X and A-X bands as rotational lines, absorption only (see BANDS). CO.txt has only the
               electron energy-loss spectrum of Chan et al. (1993) beyond 108 nm, where each band is 0.4-0.8 nm
               wide and smooth. As a continuum they would block far too much of the CI ionisation (C-X,
               below 110.1 nm) and of the H2O and OH dissociation (all of them). The lines are given the
               strengths of the smooth bands in CO.txt. Weaker features (f < 0.0006 each, 1% of the total) are left out;
  below 90 nm  CO.txt.

Run from this folder with CO.txt present and h5py installed (neither input nor output is in the repository):
    python make_CO_2019.py FOLDER_WITH_HDF5_FILE
"""
import os
import sys
import numpy as np
import h5py
from scipy.special import wofz


B_LOW = 1.9225  # cm-1, rotational constant of the ground state (v = 0)
# Bands from the ground state beyond 108 nm: band centre (cm-1), rotational constant of the upper state (cm-1),
# range of CO.txt that gives its strength (nm), natural width (s-1), and whether the upper state is a Pi state.
# Constants of Huber & Herzberg (1979, NIST WebBook), with B_v = B_e - alpha_e (v + 1/2) and, for v > 0,
# nu(v) = nu00 + (w_e - w_e x_e) v - w_e x_e v^2. Perturbations of individual levels are ignored.
BANDS = {'C-X 0-0': (91919., 1.9435, (108.05, 110.6), None, False),  # nu00 = 91919.15; None: 1 / radiative lifetime from f
         'B-X 1-0': (88998.4, 1.9221, (111.8, 113.2), 4.0e7, False),
         'B-X 0-0': (86916.2, 1.9482, (113.8, 116.3), 4.0e7, False)}


def a_x_bands(vmax=13):
    """The A-X (v-0) bands in the format of BANDS; the limits between bands are halfway between their centres."""
    v = np.arange(-1, vmax + 2)
    nu = 64748.48 + (1518.24 - 19.4) * v - 19.4 * v ** 2
    edges = 0.5e7 * (1. / nu[1:] + 1. / nu[:-1])
    return {'A-X %d-0' % k: (nu[k + 1], 1.6115 - 0.02325 * (k + 0.5), (edges[k + 1], edges[k]), 1.0e8, True)
            for k in range(vmax + 1)}


def band(lam, f_band, nu0, B_up, damping, pi, Tex=100., b=1.):
    """Absorption cross section (cm2) of a band from the X 1Sigma+ (v = 0) state on the grid lam (nm): Voigt
    profiles, for a band oscillator strength f_band, Tex (K) and Doppler width b (km/s). P and R lines for a
    1Sigma+ upper state; P, Q and R lines for a 1Pi one."""
    J = np.arange(26)
    pop = (2 * J + 1) * np.exp(-1.4388 * B_LOW * J * (J + 1) / Tex)
    pop /= pop.sum()
    if damping is None:
        damping = 0.667 * f_band / (1.0e7 / nu0 * 1.0e-7) ** 2
    s = np.zeros_like(lam)
    for j, p in zip(J, pop):
        g = 2. * j + 1
        if pi:
            lines = ((j + 1, 0.5 * (j + 2) / g), (j, 0.5 if j > 0 else 0.), (j - 1, 0.5 * (j - 1) / g))
        else:
            lines = ((j + 1, (j + 1) / g), (j - 1, j / g))
        for up, strength in lines:
            if strength <= 0.:
                continue
            l0 = 1.0e7 / (nu0 + B_up * up * (up + 1) - B_LOW * j * (j + 1))  # nm
            width = l0 * b / 2.998e5
            z = (lam - l0) / width + 1j * damping / (4. * np.pi) * (l0 * 1.0e-7) / (b * 1.0e5)
            s += 0.02654 * f_band * p * strength * (l0 * 1.0e-7) / (b * 1.0e5 * np.sqrt(np.pi)) * wofz(z).real
    return s


def main():
    old = np.loadtxt('CO.txt', comments='#')
    with h5py.File(os.path.join(os.path.expanduser(sys.argv[1]), '12C16O_Tex100K_b1km.s-1.hdf5'), 'r') as f:
        l, sa, sd = (np.asarray(f[k][:], dtype=float) for k in ('wavelength', 'photoabsorption', 'photodissociation'))
    ion = np.interp(l, old[:, 0], old[:, 3])
    # fine steps where CO, H2 and CI are photodissociated or ionised, coarser beyond
    lam = np.round(np.arange(l[-1] + 2.0e-5, 112., 2.0e-5), 6)
    lam = np.concatenate([lam, np.round(np.arange(lam[-1] + 1.0e-4, 170., 1.0e-4), 6)])
    lines = np.zeros_like(lam)
    for name, (nu0, B_up, (l1, l2), damping, pi) in {**BANDS, **a_x_bands()}.items():
        c = (old[:, 0] > l1) & (old[:, 0] < l2)  # the smooth band
        nu = 2.998e17 / old[c, 0]
        f_band = -np.sum(0.5 * (old[c, 1][1:] + old[c, 1][:-1]) * np.diff(nu)) / 0.02654
        s = band(lam, f_band, nu0, B_up, damping, pi)
        lines += s
        in_lines = np.sum(0.5 * (s[1:] + s[:-1]) * -np.diff(2.998e17 / lam)) / 0.02654
        print('%-9s %.3f nm: f = %.5f, in the lines %.5f' % (name, 1.0e7 / nu0, f_band, in_lines))
    zero = np.zeros_like(lam)
    new = np.concatenate([old[old[:, 0] < l[0]], np.stack([l, sa, sd, ion], axis=1),
                          np.stack([lam, lines, zero, zero], axis=1)])
    print('%d points; 2019 data from %.3f to %.3f nm' % (len(new), l[0], l[-1]))
    np.savetxt('CO_2019.txt', new, fmt=['%12.6f', '%.6e', '%.6e', '%.6e'],
               header='CO cross sections (cm2), Tex = 100 K, b = 1 km/s, made by make_CO_2019.py\n'
                      '%.3f-%.3f nm: 12C16O_Tex100K_b1km.s-1.hdf5 (A. Heays 2019-07-10); above: calculated lines of the C-X, B-X and A-X bands; below: CO.txt (Leiden database, 2017-03-01)\n'
                      'wavelength (nm)   photoabsorption   photodissociation   photoionisation' % (l[0], l[-1]))


if __name__ == '__main__':
    main()
