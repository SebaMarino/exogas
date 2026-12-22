"""Vertical evolution of exocometary gas with several species.

Like vertical_simulation (a single cell at the belt's radius, resolved in height), but for a list of
species given by the user, to which their daughter species are added automatically:

    CO  -> CI + O        photodissociation (shielded by CO, H2, H, CI, H2O and OH)
    CI  -> CII + e       photoionisation (shielded likewise), and CII + e -> CI (radiative recombination)
    H2  -> 2 H           photodissociation (shielded likewise); primordial, given as an initial mass
    H2O -> OH + H        photodissociation (shielded likewise); released with the CO
    OH  -> O + H         photodissociation (shielded likewise)
    C + O -> CO          gas-phase reformation (optional, co_reformation=True, free rate constant k_reform)
    C -> grains          capture of CI and CII by dust grains (optional, carbon_capture=True)
    13CO, C18O -> C + O  photodissociation of the rare isotopologues (optional; shielded likewise, and by
                         themselves, each other and 12CO); released with the CO

so species=['CO'] (the default) tracks CO, CI, CII and O, and species=['CO', 'H2O', 'H2'] tracks CO,
CI, CII, O, H2, H, H2O and OH. CO is always included.

'CO' is 12C16O. With species=['13CO', 'C18O'] (or one of them) the shielding of the CO isotopologues comes
from photodissociation/isotopologue_shielding.npz, made with the same 12CO cross sections as
fast_shielding.npz. The atoms that 13CO and C18O release are counted as CI and O, not followed as 13C and 18O, so isotope exchange
(13C+ + 12CO <-> 12C+ + 13CO) and the reformation of the rare isotopologues are not included.

The shielding of CO, H2, H2O and OH photodissociation and CI photoionisation comes from
photodissociation/fast_shielding.npz (see photodissociation/README.md). With only CO and CI absorbing
(the default species) it is an exact table against their two column densities; with more absorbers it
is a sum over 'effective wavelengths' fitted to exact integrals. Both are averaged exactly over the
directions of an isotropic radiation field, unless Ntheta is given. Absorbers that are not tracked have
zero column density. Electrons come only from CII: the interstellar radiation field has no photons below
91.2 nm, so it ionises neither H, H2 nor O, and the photoionisation of H2O and OH (~3.5% of their photodissociation) is neglected.

All species share the vertical diffusion (mixing towards a uniform composition) and the radial
viscous loss, as in vertical_simulation.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from exogas.constants import *
from exogas.functions_misc import *


# molecular masses (in units of the proton mass)
MASS = {'CO': 28., 'CI': 12., 'CII': 12., 'O': 16., 'H2': 2., 'H': 1., 'H2O': 18., 'OH': 17.,
        '13CO': 29., 'C18O': 30.}
ORDER = ('CO', 'CI', 'CII', 'O', 'H2', 'H', 'H2O', 'OH', '13CO', 'C18O')  # order of the species in the arrays
# daughter species, added automatically
DAUGHTERS = {'CO': ('CI', 'O'), 'CI': ('CII',), 'CII': ('CI',), 'O': (), 'H2': ('H',), 'H': (),
             'H2O': ('OH', 'H'), 'OH': ('O', 'H'), '13CO': ('CI', 'O'), 'C18O': ('CI', 'O')}
# photodissociation products and the fraction of the parent's mass that goes to each
PRODUCTS = {'CO': (('CI', 12./28.), ('O', 16./28.)),
            'H2': (('H', 1.),),
            'H2O': (('OH', 17./18.), ('H', 1./18.)),
            'OH': (('O', 16./17.), ('H', 1./17.)),
            # rare isotopologues: one CI and one O atom each (the numbers of atoms are conserved; the mass of
            # the extra neutrons, at most 1/15 of these trace species' mass, is dropped)
            '13CO': (('CI', 12./29.), ('O', 16./29.)),
            'C18O': (('CI', 12./30.), ('O', 16./30.))}
RARE = {'13CO': 1. / 77., 'C18O': 1. / 560.}  # rare isotopologues and their interstellar ratios to 12CO
PHOTO_ORDER = ('H2O', 'OH', 'CO', 'H2', '13CO', 'C18O')  # H2O first, so the OH it makes is a source for OH in the same step
ALIASES = {'C': 'CI', 'C+': 'CII', 'C1': 'CI', 'C2': 'CII'}


def expand_species(species):
    """The species list with all daughter species added, in the order of ORDER (CO always included)."""
    todo = ['CO'] + [ALIASES.get(s, s) for s in (species or [])]
    for s in todo:
        if s not in MASS:
            raise ValueError("unknown species '%s' (known: %s)" % (s, ', '.join(ORDER)))
    found = set()
    while todo:
        s = todo.pop()
        if s not in found:
            found.add(s)
            todo.extend(DAUGHTERS[s])
    return [s for s in ORDER if s in found]


class FastShielding:
    """Direction-averaged shielding factors from photodissociation/fast_shielding.npz (made by
    compute_fast_shielding.py), for gas with column density N towards one side:
        <f_X> = int_0^1 f_X(N/mu) dmu          (1 without gas)
    With CO and CI as the only absorbers, <f_X> is interpolated in a table of exact integrals. With
    other absorbers, f_X = sum_q w_Xq exp(-tau_Xq), tau_Xq = sum_i N_i s_Xqi, and each term averages to
    E2(tau). quadrature=(mu, weights) replaces the exact average by a sum over those directions.
    isotopologue_shielding.npz (compute_isotopologue_shielding.py) has the second form only."""

    KEY = {'CI': 'C'}  # name in the tables
    # exp(tau) E2(tau) ~ P(tau)/D(tau), coefficients from the highest order down (relative error < 1.2e-4)
    P = np.array([6259.830516904856, 19945.436952406708, 8081.4141481714305, 360.33248239333415,
                  0.999883951347464], dtype=np.float32)
    D = np.array([6261.196863904211, 32355.625853874204, 37350.61530112896, 9493.850146608944,
                  367.47519159028815, 1.], dtype=np.float32)

    def __init__(self, path, targets, absorbers, quadrature=None):
        t = np.load(path)
        self.targets = list(targets)
        self.absorbers = list(absorbers)
        self.k0 = {key[3:]: float(t[key]) for key in t.files if key.startswith('k0_')}  # s-1
        self.pair = self.absorbers == ['CO', 'CI'] and 'lnf_CO_C_CO' in t.files
        if self.pair:
            self.x0, self.y0 = t['logN_CO'][0], t['logN_C'][0]
            self.dx, self.dy = t['logN_CO'][1] - self.x0, t['logN_C'][1] - self.y0
            self.nx, self.ny = len(t['logN_CO']), len(t['logN_C'])
            if quadrature is None:
                L = [t['lnfavg_CO_C_' + X] for X in self.targets]
            else:
                L = [self._average_table(t['lnf_CO_C_' + X].astype(float), *quadrature) for X in self.targets]
            self.L = np.stack([x.ravel() for x in L], axis=1).astype(float)  # (nx*ny, targets)
        else:
            names = list(t['absorbers'])
            cols = [names.index(self.KEY.get(s, s)) for s in self.absorbers]
            self.Q = len(t['w_' + self.targets[0]])
            self.w = np.stack([t['w_' + X] for X in self.targets]).astype(np.float32)
            self.s = np.concatenate([t['s_' + X][:, cols] for X in self.targets]).T  # (absorbers, targets*Q)
            self.quadrature = quadrature

    def _average_table(self, L, mu, wmu):
        """Average of exp(L) over directions, L being ln f on the table's grid (bilinear in L)."""
        I, J = np.meshgrid(np.arange(self.nx, dtype=float), np.arange(self.ny, dtype=float), indexing='ij')
        out = 0.
        for m, w in zip(mu, wmu):
            x, y = I - np.log10(m) / self.dx, J - np.log10(m) / self.dy
            i, j = np.minimum(x.astype(int), self.nx - 2), np.minimum(y.astype(int), self.ny - 2)
            p, q = x - i, y - j
            out = out + w * np.exp((1. - p) * ((1. - q) * L[i, j] + q * L[i, j + 1])
                                   + p * ((1. - q) * L[i + 1, j] + q * L[i + 1, j + 1]))
        return np.log(np.maximum(out, 1.0e-300))

    def average(self, N):
        """<f_X> for column densities N (cm-2), shape (absorbers, n); returns (targets, n)."""
        if self.pair:
            logN = np.log10(np.maximum(N, 1.0e-30))
            x = np.minimum(np.maximum((logN[0] - self.x0) / self.dx, 0.), self.nx - 1.000001)
            y = np.minimum(np.maximum((logN[1] - self.y0) / self.dy, 0.), self.ny - 1.000001)
            i, j = x.astype(np.intp), y.astype(np.intp)
            p, q = (x - i)[:, None], (y - j)[:, None]
            k, L = i * self.ny + j, self.L
            a, b = L[k], L[k + self.ny]
            a = a + q * (L[k + 1] - a)
            b = b + q * (L[k + self.ny + 1] - b)
            return np.exp(a + p * (b - a)).T
        with np.errstate(all='ignore'):  # spurious flags of some BLAS builds, underflow to 0
            tau = np.minimum(np.maximum(N.T @ self.s, 0.), 1.0e4).astype(np.float32)
            if self.quadrature is None:
                T = np.exp(-tau)
                for c, invert in ((self.P, False), (self.D, True)):
                    y = c[0] * tau
                    for a in c[1:-1]:
                        y += a
                        y *= tau
                    y += c[-1]
                    T = np.divide(T, y, out=T) if invert else np.multiply(T, y, out=T)
            else:
                T = sum(np.float32(w) * np.exp(tau * np.float32(-1. / mu)) for mu, w in zip(*self.quadrature))
            T = T.reshape(N.shape[1], len(self.targets), self.Q)
            return np.einsum('ntq,tq->tn', T, self.w).astype(float)


class vertical_simulation_multispec:

    def __init__(self, species=None, Mstar=None, Lstar=None, Nz=None, zmax_to_H=None, T=None, rbelt=None,
                 width=None, MdotCO=None, xH2O=None, MH2=None, alphar=None, alphav=None, mu0=None,
                 ts_out=None, dt0=None, dt_tol=None, verbose=True, viscous=True, diffusion=True,
                 photodissociation=True, ionization=True, cr_ion=False, co_reformation=False, k_reform=None,
                 carbon_capture=False, pcapture=None, Ntheta=None, fir=None, fco=None, tcoll=None,
                 x13CO=None, xC18O=None):
        """
        species: list of str, optional
            species to evolve besides CO (always included), e.g. ['H2O', 'H2']; their daughter species
            are added automatically (see the module docstring). Default: CO, CI, CII and O.
        xH2O: float, required if H2O is tracked
            number ratio of H2O to CO released by the exocomets, n(H2O)/n(CO).
        MH2: float, required if H2 is tracked
            initial (primordial) H2 mass in the belt (Mearth), spread as a Gaussian ring of the belt's
            width and vertically with scale height H. It is not replenished.
        x13CO, xC18O: float, optional
            number ratios n(13CO)/n(12CO) and n(C18O)/n(12CO) of the released gas, if '13CO' or 'C18O' are in
            species. Default: interstellar, 1/77 and 1/560. They are released on top of MdotCO, which is the
            rate of 12CO alone.
        co_reformation: bool
            gas-phase CO reformation, CI + O -> CO and CII + O -> CO, at a rate k_reform n_C n_O with the
            tracked atomic O (vertical_simulation assumes n_O = n_CI + n_CII instead, which is exact only
            when CO is the only source of O).
        k_reform: float
            rate constant of CO reformation (cm3/s), a free parameter. Default 1e-17, as in vertical_simulation.
        carbon_capture: bool
            removal of CI and CII by collisions with dust grains, at the rate of vertical_simulation (set by
            the fractional luminosity fir, uniform in height). The captured carbon is recorded in
            rhos_captured (Mearth/au3, cumulative, at the output epochs).
        pcapture: float
            probability that a collision with a grain captures the carbon atom (0 to 1). Default 1.
        Ntheta: int, optional
            number of directions of the radiation field, placed as in vertical_simulation (see
            functions_misc.ray_directions). By default the average over directions is exact.
        The other parameters are those of vertical_simulation.
        """
        ### default parameters
        default_Mstar = 2.0  # Msun
        default_Nz = 25
        default_zmax_to_H = 5.  # Zmax/H
        default_rbelt = 100.0  # au
        default_fir = 1.0e-3
        default_tcoll = -1.
        default_alphar = 1.0e-3
        default_alphav = 1.0e-3
        default_fco = 0.1
        default_mu0 = 14.0
        default_tf = 1.0e6  # yr
        default_dt_tol = 0.01
        default_ts_out = np.linspace(0., default_tf, 11)

        #### species
        self.species = expand_species(species)
        self.Nspec = len(self.species)
        self.ispec = {s: i for i, s in enumerate(self.species)}
        self.masses = np.array([MASS[s] for s in self.species])
        if 'H2O' in self.species:
            if xH2O is None or xH2O < 0.:
                raise ValueError('xH2O (number ratio H2O/CO released) must be given when H2O is tracked')
            self.xH2O = float(xH2O)
        else:
            self.xH2O = 0.
        if 'H2' in self.species:
            if MH2 is None or MH2 < 0.:
                raise ValueError('MH2 (initial H2 mass, Mearth) must be given when H2 is tracked')
            self.MH2 = float(MH2)
        else:
            self.MH2 = 0.

        self.rare = [s for s in RARE if s in self.species]
        self.x_rare = {}
        for s, x in (('13CO', x13CO), ('C18O', xC18O)):
            if s in self.rare:
                self.x_rare[s] = RARE[s] if x is None else float(x)
                if self.x_rare[s] < 0.:
                    raise ValueError('x%s (number ratio %s/CO released) must not be negative' % (s, s))
            elif x is not None:
                raise ValueError("x%s is given but '%s' is not in species" % (s, s))
        if self.rare and co_reformation:
            raise ValueError('co_reformation cannot be used with 13CO or C18O: the 13C and 18O atoms are not followed')

        #### system and belt
        self.Mstar = Mstar if Mstar is not None else default_Mstar
        self.Lstar = Lstar if Lstar is not None else M_to_L(self.Mstar)
        self.Nz = Nz if Nz is not None and Nz > 0 else default_Nz
        self.zmax_to_H = zmax_to_H if zmax_to_H is not None and zmax_to_H > 0 else default_zmax_to_H
        self.rbelt = rbelt if rbelt is not None else default_rbelt
        self.width = width if width is not None else self.rbelt * 0.5
        self.sig_belt = self.width / (2.0 * np.sqrt(2. * np.log(2.)))
        self.fir = fir if fir is not None else default_fir
        self.tcoll = tcoll if (tcoll is not None and tcoll > 0.) else default_tcoll
        self.fco = fco if fco is not None else default_fco
        self.alphar = alphar if alphar is not None else default_alphar
        self.alphav = alphav if alphav is not None else default_alphav
        self.mu0 = mu0 if mu0 is not None else default_mu0

        #### time
        if ts_out is not None:
            self.ts_out = np.asarray(ts_out, dtype=float)
        else:
            self.ts_out = default_ts_out
        self.tf = self.ts_out[-1]
        self.Nt2 = len(self.ts_out)
        self.dt0 = dt0
        self.dt_tol = dt_tol if dt_tol is not None else default_dt_tol
        self.dt_floor_frac = 1.0e-3  # cells below this fraction of a species' peak do not limit the timestep
        self.dt_init = 1.0  # yr
        self.dt_min = 1.0e-6  # yr

        self.viscous = viscous
        self.diffusion = diffusion
        self.photodissociation = photodissociation
        self.ionization = ionization
        self.cr_ion = cr_ion
        self.co_reformation = co_reformation
        self.k_reform = k_reform if (k_reform is not None and k_reform >= 0.) else 1.0e-17  # cm3/s
        self.carbon_capture = carbon_capture
        self.pcapture = pcapture if (pcapture is not None and 0. <= pcapture <= 1.) else 1.

        #### gas temperature, scale height and viscosities (mean molecular weight mu0 fixed)
        self.Tb = 278.3 * (self.Lstar ** 0.25) * self.rbelt ** (-0.5) if T is None else T  # K
        self.cs = np.sqrt(kb * self.Tb / (self.mu0 * mp))  # m/s
        self.Omega = 2.0 * np.pi * np.sqrt(self.Mstar / (self.rbelt ** 3.0))  # 1/yr
        self.Omega_s = self.Omega / year_s
        self.H = self.cs / self.Omega_s / au_m  # au
        self.nur = self.alphar * kb * self.Tb / (self.mu0 * mp) / self.Omega_s  # m2/s
        self.nuv = self.alphav * kb * self.Tb / (self.mu0 * mp) / self.Omega_s  # m2/s
        self.nur_au2_yr = self.nur * year_s / au_m ** 2.
        self.nuv_au2_yr = self.nuv * year_s / au_m ** 2.
        self.tvisr = self.rbelt ** 2. / self.nur_au2_yr
        self.tvisv = self.H ** 2. / self.nuv_au2_yr

        #### vertical grid and rays
        self.zmax = self.zmax_to_H * self.H
        self.zs = np.linspace(0., self.zmax, self.Nz)
        self.dz = self.zs[1] - self.zs[0]
        self.exact_angles = not (Ntheta is not None and Ntheta > 0)
        self.Ntheta = int(Ntheta) if Ntheta is not None and Ntheta > 0 else 10  # not used if exact_angles
        mus, self.w_theta = ray_directions(self.Ntheta)
        self.thetas = np.arccos(mus)

        #### shielding tables and unshielded rates (1/yr)
        dir_path = os.path.dirname(os.path.realpath(__file__)) + '/photodissociation/'
        self.targets = ([] if self.rare else ['CO']) + ['C'] + [s for s in ('H2', 'H2O', 'OH') if s in self.species]
        self.absorbers = [s for s in ('CO', 'CI', 'H2', 'H', 'H2O', 'OH') if s in self.species]
        self.iabs = np.array([self.ispec[s] for s in self.absorbers])
        self.to_N = Mearth / au_cm ** 2. / (self.masses * mp)  # Mearth/au2 -> cm-2, per species
        quadrature = None if self.exact_angles else (mus, self.w_theta)
        self.tables = FastShielding(dir_path + 'fast_shielding.npz', self.targets, self.absorbers, quadrature)
        self.k0 = {s: k * year_s for s, k in self.tables.k0.items()}  # 1/yr
        if self.rare:
            self.iso_targets = ['CO'] + self.rare
            iso_absorbers = self.iso_targets + self.absorbers[1:]
            self.iiso = np.array([self.ispec[s] for s in iso_absorbers])
            self.iso_tables = FastShielding(dir_path + 'isotopologue_shielding.npz', self.iso_targets, iso_absorbers, quadrature)
            for s in self.rare:  # the 12CO rate stays that of fast_shielding.npz; the ratios are those of the isotopologue data
                self.k0[s] = self.k0['CO'] * self.iso_tables.k0[s] / self.iso_tables.k0['CO']

        #### adaptive timestep (see vertical_simulation)
        self.dt_diff = 0.3 * self.dz ** 2 / self.nuv_au2_yr
        self.dt_max = self.dt_diff if self.diffusion else np.inf
        if self.dt0 is not None:
            self.dt_max = min(self.dt_max, self.dt0)
        self.dt = min(self.dt_init, self.dt_max)

        #### geometry of the input: density per unit input rate at the belt's centre (1/au3), for a release
        #### rate proportional to Sigma**2 (as in vertical_simulation)
        Nr = 10000
        rs = np.linspace(1.0e-11, self.rbelt + self.width * 3, Nr)
        dr = rs[1] - rs[0]
        Sdot_comets = np.exp(-0.5 * 2 * (rs - self.rbelt) ** 2.0 / (self.sig_belt ** 2.))
        Sdot_comets = Sdot_comets / (2. * np.pi * np.sum(Sdot_comets * rs * dr))
        ibelt = np.argmax(rs > self.rbelt)
        self.vertical_profile = np.exp(-0.5 * (self.zs / self.H) ** 2.) / (np.sqrt(2. * np.pi) * self.H)  # 1/au
        self.geometry_belt = Sdot_comets[ibelt] * self.vertical_profile

        #### CO input rate and fractional luminosity
        self.fir_tf = self.fir
        if MdotCO is None:
            self.MdotCO_tf = self.fco * 1.2e-3 * self.rbelt ** 1.5 / self.width * self.fir_tf ** 2. * self.Lstar * self.Mstar ** (-0.5)
        elif MdotCO > 0.:
            self.MdotCO_tf = MdotCO
        else:
            raise ValueError('input MdotCO must be a float greater than zero')
        self.ts_sim = self.ts_out * 1.
        self.Nt = self.ts_sim.shape[0]
        self.MdotCO = self.MdotCO_t(self.ts_sim)
        self.fir = self.fir_t(self.ts_sim)

        #### initial condition: tiny CO and CI seeds (as in vertical_simulation), primordial H2
        self.rho_eq_unshielded = self.MdotCO_t(0.) * self.geometry_belt / self.k0['CO']
        self.rhos0 = np.zeros((self.Nspec, self.Nz))
        self.rhos0[self.ispec['CO']] = self.rho_eq_unshielded * 1.0e-10
        self.rhos0[self.ispec['CI']] = self.rho_eq_unshielded * 1.0e-10
        if 'H2' in self.species:
            Sigma_H2 = self.MH2 / (2. * np.pi * self.rbelt * np.sqrt(2. * np.pi) * self.sig_belt)  # Mearth/au2
            self.rhos0[self.ispec['H2']] = Sigma_H2 * self.vertical_profile

        self.verbose = verbose
        if self.verbose:
            print('species: ' + ', '.join(self.species))
            print('Zmax = %1.1f au, Nz = %i, directions: %s'
                  % (self.zmax, self.Nz, 'exact average' if self.exact_angles else 'Ntheta = %i' % self.Ntheta))
            print('adaptive timestep: maximum relative change per step = %1.1e, maximum timestep = %1.1e yr' % (self.dt_tol, self.dt_max))
            print('t_diffusion = %1.1e yr, t_vis = %1.1e yr' % (self.tvisv, self.tvisr))
            print('MdotCO at t=0 is %1.1e Mearth/yr' % self.MdotCO_t(0.))
            if 'H2O' in self.species:
                print('MdotH2O at t=0 is %1.1e Mearth/yr (H2O/CO = %g by number)' % (self.MdotH2O_t(0.), self.xH2O))
            for s in self.rare:
                print('%s/CO released = 1/%.0f by number' % (s, 1. / self.x_rare[s]) if self.x_rare[s] > 0. else 'no %s released' % s)
            print('T = %1.1f K' % self.Tb)
            if self.co_reformation:
                print('CO reformation on, k_reform = %1.1e cm3/s' % self.k_reform)
            if self.carbon_capture:
                Rcap = self.pcapture * self.R_c_capture(self.fir_t(0.))
                print('carbon capture on, pcapture = %1.2f, capture timescale at t=0 = %1.1e yr'
                      % (self.pcapture, 1. / Rcap if Rcap > 0. else np.inf))

    ##############################################
    ################ METHODS #####################
    ##############################################

    def rho(self, name, j=None):
        """Density (Mearth/au3) of species name, at output epoch j (all epochs if None) after a run."""
        i = self.ispec[ALIASES.get(name, name)]
        return self.rhos[i] if j is None else self.rhos[i, :, j]

    def time_decay(self, t):
        """Factor by which the fractional luminosity at time t exceeds its value at tf (1 if tcoll<0)."""
        if self.tcoll < 0.:
            return np.ones_like(t, dtype=float) if np.ndim(t) > 0 else 1.0
        return (1. + self.tf / self.tcoll) / (1. + np.asarray(t, dtype=float) / self.tcoll)

    def MdotCO_t(self, t):
        """CO input rate (Mearth/yr) at time t (yr)."""
        return self.MdotCO_tf * self.time_decay(t) ** 2.

    def MdotH2O_t(self, t):
        """H2O input rate (Mearth/yr) at time t (yr)."""
        return self.xH2O * MASS['H2O'] / MASS['CO'] * self.MdotCO_t(t)

    def fir_t(self, t):
        return self.fir_tf * self.time_decay(t)

    def viscous_tau(self):
        """Radial viscous loss timescale (yr), as in vertical_simulation."""
        return 2. / 3. * self.rbelt * np.sqrt(2. * np.pi) * (self.sig_belt / np.sqrt(2.)) / self.nur_au2_yr

    def gas_input(self, MdotCO):
        """Input rates (Mearth/au3/yr) of each species, shape (Nspec, Nz)."""
        src = np.zeros((self.Nspec, self.Nz))
        src[self.ispec['CO']] = MdotCO * self.geometry_belt
        if 'H2O' in self.species:
            src[self.ispec['H2O']] = self.xH2O * MASS['H2O'] / MASS['CO'] * MdotCO * self.geometry_belt
        for s in self.rare:
            src[self.ispec[s]] = self.x_rare[s] * MASS[s] / MASS['CO'] * MdotCO * self.geometry_belt
        return src

    def Diffusion(self, rho_temp):
        """Vertical diffusion of all species towards a uniform composition (Mearth/au3/yr)."""
        rho_tot = rho_temp.sum(axis=0)
        if rho_tot.min() > 0.:
            eps = rho_temp / rho_tot
        else:
            eps = np.where(rho_tot > 0., rho_temp / np.where(rho_tot > 0., rho_tot, 1.), 1.)
        # fluxes at the upper boundary of each cell; none through zmax, and by symmetry the flux through
        # the midplane cell's lower boundary is minus that through its upper one
        F = np.empty_like(rho_temp)
        F[:, :-1] = (0.5 * self.nuv_au2_yr / self.dz ** 2) * (rho_tot[1:] + rho_tot[:-1]) * (eps[:, 1:] - eps[:, :-1])
        F[:, -1] = 0.
        rhodot = F.copy()
        rhodot[:, 1:] -= F[:, :-1]
        rhodot[:, 0] += F[:, 0]
        return rhodot

    def column_densities(self, rho):
        """Column densities (cm-2) of each species above (index 0) and below (index 1) each cell,
        excluding the cell itself; shape (Nspec, 2, Nz)."""
        return self._columns(rho, self.to_N)

    def _columns(self, rho, to_N):
        cells = rho * (to_N * self.dz)[:, None]
        N_tot = 2. * cells.sum(axis=1) - cells[:, 0]  # both hemispheres: the midplane cell counts once
        N = np.zeros((rho.shape[0], 2, self.Nz))
        N[:, 0, :-1] = cells[:, :0:-1].cumsum(axis=1)[:, ::-1]
        N[:, 1] = N_tot[:, None] - N[:, 0] - cells
        return N

    def rates(self, rho):
        """Photodissociation and photoionisation rates (1/yr, arrays of shape Nz) for the state rho,
        averaged over directions: dict with keys 'CO', 'C' and, if tracked, 'H2', 'H2O', 'OH', '13CO' and
        'C18O'."""
        out = {}
        N = self._columns(rho[self.iabs], self.to_N[self.iabs]).reshape(len(self.iabs), -1)  # sides one after the other
        if self.rare:
            N_iso = self._columns(rho[self.iiso], self.to_N[self.iiso]).reshape(len(self.iiso), -1)
            f = self.iso_tables.average(N_iso)
            out = {X: (0.5 * self.k0[X]) * (f[i, :self.Nz] + f[i, self.Nz:]) for i, X in enumerate(self.iso_targets)}
            # for the other processes the rare isotopologues count as 12CO (for interstellar ratios, within
            # 2% of exact integrals for CI, 3% for H2 and ~1% for H2O and OH)
            N[0] = N_iso[:len(self.iso_targets)].sum(axis=0)
        f = self.tables.average(N)
        f = f[:, :self.Nz] + f[:, self.Nz:]
        out.update({X: (0.5 * self.k0[X]) * f[i] for i, X in enumerate(self.targets)})
        return out

    @staticmethod
    def exact_decay(rho0, src, k, dt):
        """Exact solution of drho/dt = src - k rho over dt; returns (rho_end, mass destroyed)."""
        k = np.maximum(k, 1.0e-60)  # fully shielded cells: the limit k -> 0 without a division by 0
        f = -np.expm1(-k * dt)  # 1 - exp(-k dt)
        rho_end = rho0 * (1. - f) + src * (f / k)
        return rho_end, rho0 + src * dt - rho_end

    def photo_step(self, rho, src, rates):
        """Input and photodissociation of every parent species over self.dt, each solved exactly with its
        rate fixed; the mass destroyed goes to the products. Returns the new densities and the rates used."""
        new = rho.copy()
        extra_src = np.zeros_like(rho)  # products that are themselves photodissociated (OH from H2O)
        made = np.zeros_like(rho)
        for X in PHOTO_ORDER:
            if X not in self.ispec:
                continue
            i = self.ispec[X]
            k = rates[X]
            new[i], destroyed = self.exact_decay(rho[i], src[i] + extra_src[i], k, self.dt)
            for P, frac in PRODUCTS[X]:
                if P in PRODUCTS:
                    extra_src[self.ispec[P]] += destroyed * frac / self.dt
                else:
                    made[self.ispec[P]] += destroyed * frac
        for i, s in enumerate(self.species):
            if s not in PRODUCTS:  # CI, CII, O, H: no input, no photodissociation
                new[i] = rho[i] + made[i] + src[i] * self.dt
        return new

    def recomb_coeff(self):
        """Recombination rate per unit CII mass density (1/yr per Mearth/au3); n_e = n_CII."""
        return f_alpha_R(self.Tb) * Mearth / au_cm ** 3. / (MASS['CII'] * mp) * year_s

    def R_ion_CR_C(self):
        """Cosmic-ray induced CI ionisation (1/yr), as in vertical_simulation."""
        return 1.94 * 1.0e-16 * year_s

    def ionization_exact_step(self, rho_CI, rho_CII, k_ion, c_rec):
        """Exact solution over self.dt of dRho_CII/dt = k_ion*Rho_CI - c_rec*Rho_CII**2 with the carbon
        Rho_CI+Rho_CII fixed (see vertical_simulation)."""
        rho_C = rho_CI + rho_CII
        k = np.maximum(k_ion, 1.0e-60)  # with k -> 0 the solution below tends to pure recombination
        a = k * rho_C
        D = np.sqrt(k * k + 4. * a * c_rec)
        rho_eq = 2. * a / (k + D)
        u0 = rho_CII - rho_eq
        one_minus_E = -np.expm1(-D * self.dt)
        rho_CII_new = rho_eq + D * u0 * (1. - one_minus_E) / (D + c_rec * u0 * one_minus_E)
        rho_CII_new = np.minimum(np.maximum(rho_CII_new, 0.), rho_C)
        return rho_C - rho_CII_new, rho_CII_new

    def reformation_exact_step(self, rho_CI, rho_CII, rho_O):
        """Exact solution over self.dt of dn_C/dt = dn_O/dt = -k_reform n_C n_O (n_C = n_CI + n_CII), the
        reformed CO being returned as a mass density; CI and CII keep their ratio, since both react with O
        at the same rate. Returns the new CI, CII and O densities and the CO density formed."""
        to_n = Mearth / au_cm ** 3. / mp  # Mearth/au3 -> cm-3 per unit molecular mass
        nC0 = (rho_CI + rho_CII) * to_n / MASS['CI']
        nO0 = rho_O * to_n / MASS['O']
        d = nO0 - nC0  # conserved
        x = self.k_reform * year_s * self.dt * d
        # n_C(t) = d nC0 / (nO0 (exp(x)-1) + d); its limit for d -> 0 is nC0 / (1 + k nC0 t)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            nC = np.where(np.abs(x) > 1.0e-12, d * nC0 / (nO0 * np.expm1(x) + d),
                          nC0 / (1. + self.k_reform * year_s * self.dt * nC0))
        nC = np.clip(np.nan_to_num(nC, nan=0., posinf=0.), np.maximum(nC0 - nO0, 0.), nC0)
        dn = nC0 - nC  # C (and O) atoms per cm3 turned into CO
        keep = np.divide(nC, nC0, out=np.zeros_like(nC0), where=nC0 > 0.)
        dCO = dn * MASS['CO'] / to_n
        rho_O_new = np.maximum(rho_O - dn * MASS['O'] / to_n, 0.)
        return rho_CI * keep, rho_CII * keep, rho_O_new, dCO

    def R_c_capture(self, fir):
        """Collision rate (1/yr) of a carbon atom with dust grains at the belt's centre, n_d sigma_d v_th,C,
        with n_d sigma_d from fir (see vertical_simulation.R_c_capture)."""
        v_th_C = np.sqrt(8. * kb * self.Tb / (np.pi * MASS['CI'] * mp))  # m/s
        return v_th_C * year_s / au_m * fir * self.rbelt / (np.pi * self.sig_belt * self.H)  # 1/yr

    def Rho_next(self, rho_temp, MdotCO, fir=None):
        """Advance all densities by self.dt (operator split: viscous loss, diffusion, then input and
        photodissociation with rates at the mid-step state, then ionisation and recombination, then CO
        reformation, then carbon capture by grains)."""
        rho = rho_temp * np.exp(-self.dt / self.viscous_tau()) if self.viscous else rho_temp * 1.
        if self.diffusion:
            rho = rho + self.dt * self.Diffusion(rho)
        src = self.gas_input(MdotCO)

        rates = None
        if self.photodissociation:
            rates = self.rates(rho + self.dt * src)  # predictor: shielding including this step's input
            end = self.photo_step(rho, src, rates)
            rates = self.rates(0.5 * (rho + end))  # corrector: shielding at the mid-step state
            rho = self.photo_step(rho, src, rates)
        else:
            rho = rho + self.dt * src

        if self.ionization or self.cr_ion:
            k_ion = 0.
            if self.ionization:
                k_ion = k_ion + (rates if rates is not None else self.rates(rho))['C']
            if self.cr_ion:
                k_ion = k_ion + self.R_ion_CR_C()
            c_rec = self.recomb_coeff() if self.ionization else 0.
            iCI, iCII = self.ispec['CI'], self.ispec['CII']
            rho[iCI], rho[iCII] = self.ionization_exact_step(rho[iCI], rho[iCII], k_ion, c_rec)

        if self.co_reformation:
            iCI, iCII, iO, iCO = (self.ispec[s] for s in ('CI', 'CII', 'O', 'CO'))
            rho[iCI], rho[iCII], rho[iO], dCO = self.reformation_exact_step(rho[iCI], rho[iCII], rho[iO])
            rho[iCO] = rho[iCO] + dCO

        self.drho_captured = 0.
        if self.carbon_capture:  # exact exponential decay at the capture rate
            iCI, iCII = self.ispec['CI'], self.ispec['CII']
            Rcap = self.pcapture * self.R_c_capture(self.fir_t(0.) if fir is None else fir)
            lost = -np.expm1(-Rcap * self.dt)
            self.drho_captured = (rho[iCI] + rho[iCII]) * lost
            rho[iCI] = rho[iCI] * (1. - lost)
            rho[iCII] = rho[iCII] * (1. - lost)
        return np.maximum(rho, 0.)

    def max_rel_change(self, rho_old, rho_new):
        """Largest relative change of any species' density over a step, among the cells above
        dt_floor_frac of that species' peak both before and after the step."""
        floor = np.maximum(self.dt_floor_frac * rho_new.max(axis=1, keepdims=True), 1.0e-300)
        m = np.minimum(rho_new, rho_old) > floor
        return float((np.abs(rho_new - rho_old) * m / np.maximum(np.maximum(rho_old, rho_new), 1.0e-300)).max())

    def vertical_evolution(self):
        """Evolve the densities until tf with an adaptive timestep (as in vertical_simulation)."""
        grow_max, shrink_min = 1.5, 0.2
        self.ts = np.zeros(self.Nt2)
        self.rhos = np.zeros((self.Nspec, self.Nz, self.Nt2))
        self.rhos_captured = np.zeros((self.Nz, self.Nt2))  # carbon captured by grains so far
        captured = np.zeros(self.Nz)
        rho_temp = self.rhos0 * 1.0
        t, j = 0., 0
        dt = min(self.dt_init, self.dt_max)
        ts_steps = [0.]
        self.n_rejected = 0
        pbar = tqdm(total=self.tf, unit='yr', unit_scale=True, disable=not self.verbose)
        while j < self.Nt2:
            if self.ts_out[j] <= t * (1. + 1.0e-12):
                self.rhos[:, :, j] = rho_temp
                self.rhos_captured[:, j] = captured
                self.ts[j] = t
                j += 1
                continue
            dt_step = min(dt, self.dt_max)
            to_output = self.ts_out[j] - t
            reaches_output = dt_step >= to_output
            if reaches_output:
                dt_step = to_output
            self.dt = dt_step
            rho_new = self.Rho_next(rho_temp, self.MdotCO_t(t + 0.5 * dt_step), self.fir_t(t + 0.5 * dt_step))
            r = self.max_rel_change(rho_temp, rho_new)
            if r > 2. * self.dt_tol and dt_step > self.dt_min:
                dt = dt_step * max(shrink_min, self.dt_tol / r)
                self.n_rejected += 1
                continue
            rho_temp = rho_new
            captured = captured + self.drho_captured
            t_new = self.ts_out[j] if reaches_output else t + dt_step
            pbar.update(t_new - t)
            t = t_new
            ts_steps.append(t)
            dt_next = dt_step * (min(grow_max, self.dt_tol / r) if r > 0. else grow_max)
            dt = max(dt_next, dt) if reaches_output else dt_next
        pbar.close()
        self.Ns_final = self.column_densities(rho_temp)
        self.ts_sim = np.array(ts_steps)
        self.Nt = self.ts_sim.shape[0]
        self.MdotCO = self.MdotCO_t(self.ts_sim)
        self.fir = self.fir_t(self.ts_sim)
        if self.verbose:
            print('simulation finished')

    def surface_densities(self):
        """Surface densities (Mearth/au2) of each species at the output epochs, shape (Nspec, Nt2):
        both hemispheres, with the midplane cell counted once."""
        return (2. * self.rhos.sum(axis=1) - self.rhos[:, 0]) * self.dz

    def plot_panels(self, ts_plot=None, cmap='magma'):
        """Vertical number density profiles of each species at several epochs, and surface densities."""
        if ts_plot is None:
            ts_plot = self.ts[1:]
        cm = plt.get_cmap(cmap)
        ncol = 4
        nrow = int(np.ceil(self.Nspec / ncol)) + 1
        fig, axs = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.6 * nrow))
        axs = axs.ravel()
        conv = Mearth / au_cm ** 3.
        for i, s in enumerate(self.species):
            ax = axs[i]
            for it, ti in enumerate(ts_plot):
                j = min(np.searchsorted(self.ts, ti), self.Nt2 - 1)
                c = cm(0.1 + 0.7 * it / max(len(ts_plot) - 1, 1))
                ax.plot(self.zs / self.H, self.rhos[i, :, j] * conv / (MASS[s] * mp), color=c,
                        label='%.2g yr' % self.ts[j] if i == 0 else None)
            ax.set_yscale('log')
            ax.set_title(s)
            ax.set_xlabel('z/H')
            ax.set_ylabel(r'n [cm$^{-3}$]')
        axs[0].legend(fontsize=7)
        Sig = self.surface_densities()
        ax = axs[(nrow - 1) * ncol]
        for i, s in enumerate(self.species):
            ax.plot(self.ts[1:], Sig[i, 1:], label=s)
        ax.set(xscale='log', yscale='log', xlabel='t [yr]', ylabel=r'$\Sigma$ [M$_\oplus$ au$^{-2}$]')
        ax.legend(fontsize=7, ncol=2)
        for a in axs[self.Nspec:(nrow - 1) * ncol]:
            a.axis('off')
        for a in axs[(nrow - 1) * ncol + 1:]:
            a.axis('off')
        fig.tight_layout()
        return fig
