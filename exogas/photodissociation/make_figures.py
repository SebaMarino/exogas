"""Draw the figures described in README.md: cross_sections.png, shielding_overview.png and
CO_shielding_comparison.png.

Run from this folder, with the inputs of cross_sections.py present, after remaking fast_shielding.npz:
    python make_figures.py
heays2017_CO_shielding.txt (not in the repository) is the table of CO shielding functions in the ISRF from
the Leiden database; without it their curves are left out.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

import cross_sections as cs
from exogas.constants import Mearth, au_cm, m_co, mp, year_s, sigma_c1

NAMES = {'CO': 'CO', 'H2': r'H$_2$', 'H': 'H', 'C': 'CI', 'H2O': r'H$_2$O', 'OH': 'OH'}
COLOURS = {'CO': 'C3', 'H2': 'C4', 'H': 'C5', 'C': 'C2', 'H2O': 'C0', 'OH': 'C1'}
TITLES = {'CO': 'CO photodissociation', 'H2': r'H$_2$ photodissociation', 'C': 'CI photoionisation',
          'H2O': r'H$_2$O photodissociation', 'OH': 'OH photodissociation'}
# OI resonance lines from the 3P ground term with f > 0.005 (nm; NIST ASD v5.12)
OI_LINES = (94.868552, 95.011206, 95.073273, 97.173822, 97.323432, 97.388515, 98.865493, 98.87734, 99.012688,
            99.02043, 99.080096, 102.576161, 102.743051, 102.743125, 102.81571, 103.923044, 104.094252,
            104.168759, 130.216848, 130.485763, 130.602861)


class Exact:
    """Shielding factors along a single ray from the full integrals over wavelength, on the grid of
    compute_fast_shielding.py."""

    def __init__(self):
        import compute_fast_shielding as cf
        out = cf.wavelength_grid()
        lam, width = out[0], out[1]
        self.s, rate, _ = cs.cross_sections(lam)
        for X in ('H2O', 'OH'):
            l, _, sr = cs.load(X)
            rate[X] = np.interp(lam, l, sr, left=0., right=0.)
        self.w = {}
        for X, r in rate.items():
            w = cs.isrf(lam) * r * width
            i = np.flatnonzero(w > 0)
            self.w[X] = (i, w[i] / w.sum())

    def __call__(self, X, **N):
        """f_X for columns N (cm-2) of the absorbers: scalars, or one of them an array."""
        i, w = self.w[X]
        fixed = sum((n * self.s[k][i] for k, n in N.items() if np.ndim(n) == 0), np.zeros(len(i)))
        moving = [(self.s[k][i], n) for k, n in N.items() if np.ndim(n) > 0]
        w = w * np.exp(-fixed)
        if not moving:
            return w.sum()
        s, n = moving[0]
        return np.array([np.dot(w, np.exp(-x * s)) for x in n])


def fast(t, X, **N):
    """f_X along a single ray from the effective wavelengths of fast_shielding.npz."""
    order = [str(a) for a in t['absorbers']]
    tau = sum(np.multiply.outer(np.atleast_1d(n), t['s_' + X][:, order.index(k)]) for k, n in N.items())
    return np.exp(-tau) @ t['w_' + X]


def cross_section_figure():
    isrf = np.loadtxt('ISRF.dat', comments='#')
    absorption, dissociation, ionisation = ('photoabsorption', 'C0', 0.4), ('photodissociation', 'C1', 0.4), ('photoionisation', 'C2', 0.8)
    species = [(s, (absorption, dissociation, ionisation)) for s in ('CO', 'H2', 'H2O', 'OH')]
    species[2:2] = [('H', (absorption, ionisation))]
    species += [('C', (absorption, ionisation)), ('O', (absorption, ionisation))]
    lmin, lmax = 50., 300.
    fig, axs = plt.subplots(len(species), 1, figsize=(11, 15), sharex=True)
    for a, (s, columns) in zip(axs, species):
        d = np.loadtxt(cs.FILES.get(s, s + '.txt'), comments='#')
        d = d[(d[:, 0] >= lmin) & (d[:, 0] <= lmax)]
        for i, (label, colour, lw) in enumerate(columns):
            y = np.maximum(d[:, 1 + i], 1e-30)
            if not np.any(d[:, 1 + i] > 0):
                continue
            a.plot(d[:, 0], y, color=colour, lw=lw, rasterized=True, label=label)
        if s == 'C':
            a.plot([lmin, 110.1, 110.1], [sigma_c1, sigma_c1, 1e-30], 'k--', lw=1.2,
                   label=r'vertical_simulation: %.1e cm$^2$ below 110.1 nm' % sigma_c1)
        if s == 'O':
            for x in OI_LINES:
                a.axvline(x, ymin=0.25, ymax=0.75, color='C0', ls='--', lw=0.8)
            a.text(0.6, 0.5, 'O.txt: photoionisation continuum only\n(photoabsorption = photoionisation).\nDashed: OI resonance lines with f > 0.005\n(NIST ASD), not in the data.',
                   transform=a.transAxes, fontsize=9, va='center')
        a.text(0.99, 0.82, 'C' if s == 'C' else NAMES.get(s, s), transform=a.transAxes, ha='right', fontsize=14, weight='bold')
        a.set(yscale='log', ylim=(1e-22, 3e-12), ylabel=r'$\sigma$ [cm$^2$]')
        a.axvspan(lmin, cs.LAM_MIN, color='0.75', zorder=0)
        a.axvspan(cs.LAM_MIN, cs.LAM_MAX, color='0.92', zorder=0)
        for h in a.legend(loc='upper center', fontsize=8, ncol=4, frameon=False).get_lines():
            h.set_linewidth(2)
        b = a.twinx()
        b.plot(isrf[:, 0], isrf[:, 1], 'k:', lw=0.8)
        b.set(ylim=(0, 1.4e7), yticks=[])
    a.set(xlabel='Wavelength [nm]', xscale='log', xlim=(lmin, lmax))
    ticks = [50, 60, 70, 80, 91.2, 100, 110, 120, 150, 200, 250, 300]
    a.xaxis.set_major_locator(FixedLocator(ticks))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xticklabels(['%g' % x for x in ticks])
    axs[0].set_title('Cross sections (Leiden database; CO beyond 108 nm: calculated lines). Dark grey: < 91.2 nm, no ISRF photons. Light grey: 91.2–112 nm,\n'
                     'where CO and H$_2$ are dissociated and CI is ionised. Dotted: ISRF photon flux (linear, arbitrary scale)', fontsize=10)
    fig.tight_layout(h_pad=0.3)
    fig.savefig('cross_sections.png', dpi=130)


def overview_figure(exact):
    """Each process shielded by one absorber at a time: tables (lines) and exact integrals (circles)."""
    t = np.load('fast_shielding.npz')
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
    N, Nx = 10. ** np.arange(12, 23.01, 0.1), 10. ** np.arange(12.5, 23, 0.75)
    for a, X in zip(axs.flat, ('CO', 'H2', 'C', 'H2O', 'OH')):
        for Y, c in COLOURS.items():
            a.plot(N, fast(t, X, **{Y: N}), c, lw=1.8)
            a.plot(Nx, exact(X, **{Y: Nx}), 'o', mfc='none', mec=c, ms=5)
        a.set(xscale='log', yscale='log', ylim=(1e-6, 2), xlim=(1e12, 1e23), title=TITLES[X],
              xlabel=r'Column density of one absorber [cm$^{-2}$]', ylabel='Shielding factor')
    a = axs[1, 2]
    a.axis('off')
    for Y, c in COLOURS.items():
        a.plot([], [], c, lw=1.8, label='shielded by ' + NAMES[Y])
    a.plot([], [], 'ko', mfc='none', ms=5, label='exact integral')
    a.plot([], [], 'k-', lw=1.8, label='fast_shielding.npz (320 effective wavelengths)')
    a.legend(loc='center', fontsize=12, frameon=False)
    fig.tight_layout()
    fig.savefig('shielding_overview.png', dpi=110)


def visser(name):
    """N_CO, N_H2 and the 12CO shielding factors (N_H2, N_CO) of a table of Visser et al. (2009)."""
    with open('visser2009_CO_shielding/' + name) as f:
        lines = f.read().split('\n')
    i, j, k = (lines.index(s) for s in ('N(12CO)', 'N(H2)', '12C16O'))
    x, y, v = (np.array(' '.join(lines[a:b]).split(), float) for a, b in ((i + 1, j), (j + 1, k), (k + 1, k + 211)))
    return x, y, v.reshape(len(y), len(x))


def comparison_figure(exact):
    """CO shielding by CO and H2 against published tables, in the style of Marino et al. (2022), Fig. 1."""
    k0 = float(np.load('fast_shielding.npz')['k0_CO'])
    heays = np.loadtxt('heays2017_CO_shielding.txt') if os.path.exists('heays2017_CO_shielding.txt') else None
    tables = {b: visser('shield.%s.50.69-557-36.dat' % n) for n, b in (('03', '0.3'), ('30', '3'))}
    marks = {'0.3': ('C0', 'o'), '3': ('C2', 's')}
    near = lambda x, values: np.isin(np.round(np.log10(np.maximum(x, 1.)), 3), values)

    def axes(a, label, mass, title, xlim):
        unit = mass / Mearth * au_cm ** 2
        a.set(xscale='log', yscale='log', ylim=(1e-6, 2), xlim=xlim, ylabel=r'Shielding factor $K$',
              xlabel=label + r' column density [cm$^{-2}$]')
        a.set_title(title, pad=40)
        top = a.secondary_xaxis('top', functions=(lambda N: N * unit, lambda S: S / unit))
        top.set_xlabel(label + r' surface density [$M_\oplus$ au$^{-2}$]')
        lifetime = lambda K: 1. / (k0 * np.maximum(K, 1e-300) * year_s)
        a.secondary_yaxis('right', functions=(lifetime, lifetime)).set_ylabel('CO lifetime [yr]')
        a.legend(fontsize=8, loc='lower left')

    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    N = 10. ** np.arange(11, 22.51, 0.1)
    a = axs[0]
    a.plot(N, exact('CO', CO=N), 'C1', lw=2, label='This work (CO_2019.txt, 100 K, b=1 km/s)')
    if heays is not None:
        a.plot(heays[:, 0], heays[:, 3], 'k--', lw=1, label='Heays et al. 2017 (Leiden table, ISRF)')
    for b, (x, y, v) in tables.items():
        i = near(x, np.arange(13, 20.))
        a.plot(x[i], v[0, i], marks[b][1], color=marks[b][0], ms=7, label='Visser et al. 2009, 50 K, b=%s km/s' % b)
    axes(a, 'CO', m_co, r'CO self-shielding ($N_{\rm H_2}=0$)', (1e12, 3e22))
    a = axs[1]
    N2 = 10. ** np.arange(12, 23.51, 0.1)
    a.plot(N2, exact('CO', H2=N2), 'C1', lw=2, label='This work (Leiden H2.txt: ~300 K, o/p~1)')
    if heays is not None:
        a.plot(heays[:, 0], heays[:, 1], 'k--', lw=1, label='Heays et al. 2017')
    for b, (x, y, v) in tables.items():
        a.plot(y[1:], v[1:, 0], marks[b][1], color=marks[b][0], ms=5, label=r'Visser et al. 2009, 50 K, b$_{\rm CO}$=%s km/s' % b)
    axes(a, r'H$_2$', 2 * mp, r'CO shielding by H$_2$ ($N_{\rm CO}=0$)', (1e15, 2e23))
    a = axs[2]
    x, y, v = tables['0.3']
    i = near(x, np.arange(12, 22.))
    for c, l in zip(('C0', 'C1', 'C2', 'C3', 'C4'), (None, 20, 21, 21.5, 22)):
        a.plot(N, exact('CO', CO=N, H2=0. if l is None else 10. ** l), color=c, lw=2,
               label=r'$N_{\rm H_2}$ = %s cm$^{-2}$' % ('0' if l is None else r'10$^{%g}$' % l))
        j = 0 if l is None else np.argmin(abs(np.log10(np.maximum(y, 1.)) - l))
        a.plot(x[i], v[j, i], 'o', color=c, ms=5)
    a.plot([], [], 'ko', ms=5, label='Visser et al. 2009 (50 K, b=0.3 km/s)')
    a.plot([], [], 'k-', label='This work')
    axes(a, 'CO', m_co, r'CO self-shielding with H$_2$', (1e12, 3e22))
    fig.tight_layout()
    fig.savefig('CO_shielding_comparison.png', dpi=120)
    if heays is not None:  # numbers quoted in README.md
        h = heays[(heays[:, 0] >= 1e12) & (heays[:, 0] <= 1e24)]
        for k, name in ((3, 'CO'), (1, 'H2')):
            r = exact('CO', **{name: h[:, 0]}) / np.maximum(h[:, k], 1e-300)
            print('f_CO shielded by %s, this work / Heays et al.:' % name, ' '.join('%.0e:%.3f' % p for p in zip(h[::10, 0], r[::10])))


if __name__ == '__main__':
    cross_section_figure()
    exact = Exact()
    overview_figure(exact)
    comparison_figure(exact)
