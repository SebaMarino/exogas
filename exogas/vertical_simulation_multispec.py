"""Vertical evolution of exocometary gas with several species.

Like vertical_simulation (a single cell at the belt's radius, resolved in height), but for a list of
species given by the user, to which their daughter species are added automatically:

    CO  -> CI + O        photodissociation (shielded by CO, H2, H, CI, H2O and OH)
    CI  -> CII + e       photoionisation (shielded likewise), and CII + e -> CI (radiative recombination)
    H2  -> 2 H           photodissociation (shielded likewise); primordial, given as an initial mass
    H2O -> OH + H        photodissociation (unshielded for now); released with the CO
    OH  -> O + H         photodissociation (unshielded for now)
    C + O -> CO          gas-phase reformation (optional, co_reformation=True, free rate constant k_reform)
    C -> grains          capture of CI and CII by dust grains (optional, carbon_capture=True)

so species=['CO'] (the default) tracks CO, CI, CII and O, and species=['CO', 'H2O', 'H2'] tracks CO,
CI, CII, O, H2, H, H2O and OH. CO is always included.

The shielding of CO and H2 photodissociation and CI photoionisation comes from
photodissociation/line_shielding.npz (see photodissociation/README.md): line absorbers (CO, H2, H)
are tabulated together, and the continuum absorbers (CI, H2O, OH) are applied in 8 wavelength bins.
Absorbers that are not tracked have zero column density. Electrons come only from CII: the
interstellar radiation field has no photons below 91.2 nm, so it ionises neither H, H2 nor O, and the
photoionisation of H2O and OH (~3.5% of their photodissociation) is neglected.

All species share the vertical diffusion (mixing towards a uniform composition) and the radial
viscous loss, as in vertical_simulation.
"""
import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from exogas.constants import *
from exogas.functions_misc import *

try:  # numpy>=2.0
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

# molecular masses (in units of the proton mass)
MASS = {'CO': 28., 'CI': 12., 'CII': 12., 'O': 16., 'H2': 2., 'H': 1., 'H2O': 18., 'OH': 17.}
ORDER = ('CO', 'CI', 'CII', 'O', 'H2', 'H', 'H2O', 'OH')  # order of the species in the arrays
# daughter species, added automatically
DAUGHTERS = {'CO': ('CI', 'O'), 'CI': ('CII',), 'CII': ('CI',), 'O': (), 'H2': ('H',), 'H': (),
             'H2O': ('OH', 'H'), 'OH': ('O', 'H')}
# photodissociation products and the fraction of the parent's mass that goes to each
PRODUCTS = {'CO': (('CI', 12./28.), ('O', 16./28.)),
            'H2': (('H', 1.),),
            'H2O': (('OH', 17./18.), ('H', 1./18.)),
            'OH': (('O', 16./17.), ('H', 1./17.))}
PHOTO_ORDER = ('H2O', 'OH', 'CO', 'H2')  # H2O first, so the OH it makes is a source for OH in the same step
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


class ShieldingTables:
    """Shielding factors f_X (X = 'CO', 'H2', 'C') from photodissociation/line_shielding.npz:
    f_X = sum_b F_X,b(N_CO, N_H2, N_H) * prod_Y g_Y,X,b(N_Y), Y = C, H2O, OH.
    Line absorbers that are not tracked (lines) are fixed at the lowest grid column (no shielding), so
    the line tables are interpolated only along the axes of the tracked ones."""

    LINES = ('CO', 'H2', 'H')

    def __init__(self, path, targets, lines=LINES):
        t = np.load(path)
        self.lines = [s for s in self.LINES if s in lines]
        axes = dict(zip(self.LINES, (t['logN_CO'], t['logN_H2'], t['logN_H'])))
        self.axes = [axes[s] for s in self.lines]
        cut = tuple(slice(None) if s in self.lines else 0 for s in self.LINES)
        self.logF = {X: np.ascontiguousarray(t['log10F_' + X][(slice(None),) + cut].astype(np.float64))
                     for X in targets}
        self.logN_cont = t['logN_cont']
        self.logg = {(Y, X): t['log10g_%s_%s' % (Y, X)].astype(np.float64)
                     for X in targets for Y in ('C', 'H2O', 'OH')}
        self.k0 = {s: float(t['k0_' + s]) for s in ('CO', 'H2', 'C', 'H2O', 'OH')}  # s-1
        self.corners = list(itertools.product((0, 1), repeat=len(self.lines)))

    @staticmethod
    def _locate(ax, x):
        x = np.clip(x, ax[0], ax[-1])
        i = np.clip(np.searchsorted(ax, x, side='right') - 1, 0, len(ax) - 2)
        return i, (x - ax[i]) / (ax[i + 1] - ax[i])

    def f(self, X, logN):
        """f_X for log10 column densities logN (dict species -> array, all of the same shape; species
        missing from it have no column). Columns outside the grids are clipped to their edges."""
        shape = logN['CO'].shape
        loc = [self._locate(ax, logN[s].ravel()) for ax, s in zip(self.axes, self.lines)]
        L = self.logF[X]
        logFb = 0.
        for c in self.corners:  # multilinear interpolation in log10 F
            w = 1.
            idx = [slice(None)]
            for (i, t), d in zip(loc, c):
                w = w * (t if d else 1. - t)
                idx.append(i + d)
            logFb = logFb + L[tuple(idx)] * w
        for Y, s in (('C', 'CI'), ('H2O', 'H2O'), ('OH', 'OH')):
            if s in logN:
                n, tn = self._locate(self.logN_cont, logN[s].ravel())
                g = self.logg[(Y, X)]
                logFb = logFb + g[:, n] * (1 - tn) + g[:, n + 1] * tn
        return np.sum(10.0 ** logFb, axis=0).reshape(shape)


class vertical_simulation_multispec:

    def __init__(self, species=None, Mstar=None, Lstar=None, Nz=None, zmax_to_H=None, T=None, rbelt=None,
                 width=None, MdotCO=None, xH2O=None, MH2=None, alphar=None, alphav=None, mu0=None,
                 ts_out=None, dt0=None, dt_tol=None, verbose=True, viscous=True, diffusion=True,
                 photodissociation=True, ionization=True, cr_ion=False, co_reformation=False, k_reform=None,
                 carbon_capture=False, pcapture=None, Ntheta=None, fir=None, fco=None, tcoll=None):
        """
        species: list of str, optional
            species to evolve besides CO (always included), e.g. ['H2O', 'H2']; their daughter species
            are added automatically (see the module docstring). Default: CO, CI, CII and O.
        xH2O: float, required if H2O is tracked
            number ratio of H2O to CO released by the exocomets, n(H2O)/n(CO).
        MH2: float, required if H2 is tracked
            initial (primordial) H2 mass in the belt (Mearth), spread as a Gaussian ring of the belt's
            width and vertically with scale height H. It is not replenished.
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
        default_Ntheta = 10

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
        self.Ntheta = int(Ntheta) if Ntheta is not None and Ntheta > 0 else default_Ntheta
        self.thetas = np.linspace(0., np.pi / 2. - 1.0e-3, self.Ntheta)
        self.theta_norm = trapezoid(np.sin(self.thetas), self.thetas) if self.Ntheta > 1 else 1.
        if self.Ntheta > 1:
            h = np.diff(self.thetas)
            w = np.zeros(self.Ntheta)
            w[:-1] += 0.5 * h
            w[1:] += 0.5 * h
            self.w_theta = w * np.sin(self.thetas) / self.theta_norm
        else:
            self.w_theta = np.ones(1)
        self.inv_cos = 1. / np.cos(self.thetas)

        #### shielding tables and unshielded rates (1/yr)
        dir_path = os.path.dirname(os.path.realpath(__file__)) + '/photodissociation/'
        targets = ['CO', 'C'] + (['H2'] if 'H2' in self.species else [])
        self.tables = ShieldingTables(dir_path + 'line_shielding.npz', targets,
                                     lines=[s for s in ('CO', 'H2', 'H') if s in self.species])
        self.k0 = {s: k * year_s for s, k in self.tables.k0.items()}  # 1/yr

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
            print('Zmax = %1.1f au, Nz = %i, Ntheta = %i' % (self.zmax, self.Nz, self.Ntheta))
            print('adaptive timestep: maximum relative change per step = %1.1e, maximum timestep = %1.1e yr' % (self.dt_tol, self.dt_max))
            print('t_diffusion = %1.1e yr, t_vis = %1.1e yr' % (self.tvisv, self.tvisr))
            print('MdotCO at t=0 is %1.1e Mearth/yr' % self.MdotCO_t(0.))
            if 'H2O' in self.species:
                print('MdotH2O at t=0 is %1.1e Mearth/yr (H2O/CO = %g by number)' % (self.MdotH2O_t(0.), self.xH2O))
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
        return src

    def Diffusion(self, rho_temp):
        """Vertical diffusion of all species towards a uniform composition (Mearth/au3/yr)."""
        rhosp1 = np.concatenate([rho_temp[:, 1][:, None], rho_temp], axis=1)  # mirror below the midplane
        rho_tot = rhosp1.sum(axis=0)
        eps = np.ones_like(rhosp1)
        m = rho_tot > 0.
        eps[:, m] = rhosp1[:, m] / rho_tot[m]
        eps_dot_half = (eps[:, 1:] - eps[:, :-1]) / self.dz
        rho_tot_half = (rho_tot[1:] + rho_tot[:-1]) / 2.
        F_half = self.nuv_au2_yr * rho_tot_half * eps_dot_half
        rhodot = np.zeros((self.Nspec, self.Nz))
        rhodot[:, :-1] = (F_half[:, 1:] - F_half[:, :-1]) / self.dz
        rhodot[:, -1] = -F_half[:, -1] / self.dz  # no flux through zmax
        return rhodot

    def column_densities(self, rho):
        """Column densities (cm-2) of each species above (index 0) and below (index 1) each cell,
        excluding the cell itself; shape (Nspec, 2, Nz)."""
        conv = Mearth / au_cm ** 2. / (self.masses[:, None] * mp)
        N_tot = 2 * trapezoid(rho, self.zs, axis=1)[:, None] * conv
        N_top = np.zeros_like(rho)
        N_top[:, :-1] = np.cumsum(rho[:, :0:-1], axis=1)[:, ::-1] * self.dz * conv
        N_bottom = N_tot - N_top - rho * self.dz * conv
        return np.stack([N_top, N_bottom], axis=1)

    def rates(self, rho):
        """Photodissociation and photoionisation rates (1/yr, arrays of shape Nz) for the state rho,
        averaged over rays from both sides: dict with keys 'CO', 'H2' (if tracked) and 'C'."""
        N = self.column_densities(rho)
        logN = {s: np.log10(np.maximum(N[self.ispec[s]][:, :, None] * self.inv_cos, 1.0e-300))
                for s in ('CO', 'H2', 'H', 'CI', 'H2O', 'OH') if s in self.ispec}  # (2, Nz, Ntheta)
        out = {}
        for X in (['CO', 'C'] + (['H2'] if 'H2' in self.species else [])):
            f = self.tables.f(X, logN)
            out[X] = self.k0[X] * 0.5 * np.einsum('szk,k->z', f, self.w_theta)
        return out

    @staticmethod
    def exact_decay(rho0, src, k, dt):
        """Exact solution of drho/dt = src - k rho over dt; returns (rho_end, mass destroyed)."""
        k = np.broadcast_to(np.asarray(k, dtype=float), rho0.shape)
        kdt = k * dt
        f = -np.expm1(-kdt)  # 1 - exp(-k dt)
        with np.errstate(divide='ignore', invalid='ignore'):
            growth = np.where(kdt > 0., src * f / np.where(k > 0., k, 1.), src * dt)
        rho_end = rho0 * (1. - f) + growth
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
            k = rates[X] if X in rates else self.k0[X]  # H2O and OH: unshielded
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
        k = np.broadcast_to(np.asarray(k_ion, dtype=float), rho_C.shape)
        a = k * rho_C
        D = np.sqrt(k ** 2 + 4. * a * c_rec)
        rho_CII_new = np.empty_like(rho_C)
        ok = D > 0.
        rho_eq = 2. * a[ok] / (k[ok] + D[ok])
        u0 = rho_CII[ok] - rho_eq
        one_minus_E = -np.expm1(-D[ok] * self.dt)
        rho_CII_new[ok] = rho_eq + D[ok] * u0 * (1. - one_minus_E) / (D[ok] + c_rec * u0 * one_minus_E)
        no = ~ok
        rho_CII_new[no] = rho_CII[no] / (1. + c_rec * rho_CII[no] * self.dt)
        rho_CII_new = np.clip(rho_CII_new, 0., rho_C)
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
        r = 0.
        for k in range(rho_new.shape[0]):
            floor = max(self.dt_floor_frac * rho_new[k].max(), 1.0e-300)
            m = (rho_new[k] > floor) & (rho_old[k] > floor)
            if np.any(m):
                r = max(r, np.max(np.abs(rho_new[k, m] - rho_old[k, m]) / np.maximum(rho_old[k, m], rho_new[k, m])))
        return r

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
        """Surface densities (Mearth/au2) of each species at the output epochs, shape (Nspec, Nt2)."""
        return 2. * trapezoid(self.rhos, self.zs, axis=1)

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
