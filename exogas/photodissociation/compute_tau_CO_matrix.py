"""Compute the tables of CO photodissociation timescales used by the radial simulation.

For a grid of CO and CI surface densities, the vertical model (exogas.vertical_simulation) is
used to calculate the mass-weighted average CO photodissociation timescale of a vertical column,

    tau_CO = sum_z rho_CO(z) / sum_z R_ph(z)    [yr]

where R_ph includes CO self-shielding (self-shielding.dat) and CI shielding along rays from
above and below each cell. Two vertical distributions are assumed:

    mixed:   CO and CI both Gaussian with scale height H (well mixed)
    layered: CO in a thin midplane layer (scale height H/3) and CI in thin layers (H/3)
             centred at +-5H

Run from this folder to regenerate, in the current directory,

    Sigma_CO_Mearth_au2.txt, Sigma_C1_Mearth_au2.txt, tau_CO_yr_mixed.txt, tau_CO_yr_layered.txt

    python compute_tau_CO_matrix.py            # write the tables
    python compute_tau_CO_matrix.py --plot     # also show them

The shipped tables were regenerated with this script in December 2026, after the vertical model
started placing its rays at Gauss-Legendre points (see exogas.functions_misc.ray_directions). The
previous tables (exogas commit cc80936, equally spaced angles) had timescales up to 1.8% too long. Regenerating the tables changes the
radial results: update the radial test references at the same time (see README.md).

Both grids span column densities of 1e5 to 1e25 cm-2, converted to surface densities with the
mass of a CO molecule (28 m_p) and of a carbon atom (12 m_p) respectively. (Until December 2026
both were converted with 12 m_p, which shifted the CO grid to N_CO = (12/28) x [1e5, 1e25] cm-2.)
"""
import argparse

import numpy as np

import exogas
from exogas.constants import Mearth, au_cm, m_c1, m_co

N = 50             # grid points per axis
zmax_to_H = 10.    # vertical extent of the model, in scale heights
Nz = int(zmax_to_H * 30)
Ntheta = 30        # number of ray angles

HEADER_SIGMA = ("{species} surface density grid (Mearth/au^2) of the CO photodissociation tables "
                "tau_CO_yr_mixed.txt and tau_CO_yr_layered.txt.\n"
                "%d values, log-spaced, from {species} column densities N = 1e5 to 1e25 cm-2 converted with\n"
                "the mass of {particle} ({mass}).\n"
                "Made by compute_tau_CO_matrix.py (see README.md)." % N)

HEADER_TAU = ("Average CO photodissociation timescale (yr) of a vertical column, {description},\n"
              "computed with the vertical model (exogas.vertical_simulation; Nz=%d, zmax=%g H, Ntheta=%d)\n"
              "as tau = sum_z rho_CO / sum_z R_ph, including CO self-shielding and CI shielding.\n"
              "%dx%d matrix: row j = CI surface density Sigma_C1_Mearth_au2.txt[j],\n"
              "column i = CO surface density Sigma_CO_Mearth_au2.txt[i].\n"
              "Made by compute_tau_CO_matrix.py (see README.md)." % (Nz, zmax_to_H, Ntheta, N, N))

DISTRIBUTIONS = {
    'mixed': "CO and CI well mixed (both Gaussian with scale height H)",
    'layered': "CO in a midplane layer (scale height H/3) and CI in layers (H/3) at +-5H",
}


def gaussian(z, z0, h):
    return np.exp(-0.5 * ((z - z0) / h) ** 2) / (np.sqrt(2. * np.pi) * h)


def compute_tau(sim, Sigma_CO, Sigma_C1, distribution):
    """tau[j, i] for CI surface density Sigma_C1[j] and CO surface density Sigma_CO[i] (Mearth/au^2)."""
    rhos = np.zeros((3, sim.Nz))
    tau = np.zeros((len(Sigma_C1), len(Sigma_CO)))
    H = sim.H
    for i in range(len(Sigma_CO)):
        for j in range(len(Sigma_C1)):
            if distribution == 'mixed':
                rhos[0, :] = Sigma_CO[i] * gaussian(sim.zs, 0., H)              # Mearth/au^3
                rhos[1, :] = Sigma_C1[j] * gaussian(sim.zs, 0., H)
            else:
                rhos[0, :] = Sigma_CO[i] * gaussian(sim.zs, 0., H / 3.)
                rhos[1, :] = Sigma_C1[j] / 2. * gaussian(sim.zs, 5. * H, H / 3.)
            sim.update_column_densities(rhos)
            R_ph = sim.Photodissociation_CO(rhos)
            tau[j, i] = np.sum(rhos[0, :]) / np.sum(R_ph)
    return tau


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--plot', action='store_true', help='show the tables')
    args = p.parse_args()

    NCOs = np.logspace(5, 25, N)  # cm-2
    NCIs = np.logspace(5, 25, N)  # cm-2
    Sigma_CO = NCOs * m_co / Mearth * au_cm ** 2  # Mearth/au^2
    Sigma_C1 = NCIs * m_c1 / Mearth * au_cm ** 2  # Mearth/au^2

    # only the grid and the photodissociation rate of this simulation are used
    sim = exogas.vertical_simulation(Nz=Nz, zmax_to_H=zmax_to_H, photodissociation=True,
                                     Ntheta=Ntheta, verbose=False)

    np.savetxt('Sigma_CO_Mearth_au2.txt', Sigma_CO, header=HEADER_SIGMA.format(species='CO', particle='a CO molecule', mass='28 m_p'))
    np.savetxt('Sigma_C1_Mearth_au2.txt', Sigma_C1, header=HEADER_SIGMA.format(species='CI', particle='a carbon atom', mass='12 m_p'))
    for name, description in DISTRIBUTIONS.items():
        tau = compute_tau(sim, Sigma_CO, Sigma_C1, name)
        np.savetxt('tau_CO_yr_%s.txt' % name, tau, header=HEADER_TAU.format(description=description))
        print('wrote tau_CO_yr_%s.txt' % name)

        if args.plot:
            import matplotlib.pyplot as plt
            plt.figure()
            plt.title(name)
            plt.pcolormesh(np.log10(Sigma_CO), np.log10(Sigma_C1), np.log10(tau))
            plt.colorbar(label=r'log$_{10}$ $\tau_{\rm CO}$ [yr]')
            plt.contour(np.log10(Sigma_CO), np.log10(Sigma_C1), np.log10(tau), colors='white')
            plt.xlabel(r'log$_{10}$ $\Sigma_{\rm CO}$ [$M_\oplus$ au$^{-2}$]')
            plt.ylabel(r'log$_{10}$ $\Sigma_{\rm CI}$ [$M_\oplus$ au$^{-2}$]')
    if args.plot:
        plt.show()


if __name__ == '__main__':
    main()
