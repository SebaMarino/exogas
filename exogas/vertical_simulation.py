import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib
from scipy import interpolate
import sys,os
from tqdm import tqdm

from exogas.constants import *
from exogas.functions_misc import *

try: # numpy>=2.0 (np.trapz is deprecated there and will be removed)
    from numpy import trapezoid
except ImportError: # older numpy
    from numpy import trapz as trapezoid


class vertical_simulation:

    def __init__(self, Mstar=None, Lstar=None, Nz=None, zmax_to_H=None, T=None, rbelt=None, width=None, MdotCO=None,  alphar=None, alphav=None, mu0=None,ts_out=None, dt0=None, dt_tol=None, verbose=True, viscous=True, diffusion=True, photodissociation=True, ionization=True, cr_ion=False, co_reformation=False, k_reform=None, carbon_capture=False, pcapture=None, Ntheta=None, fir=None, fco=None, tcoll=None): #Ntout=None


        # fco=None, fir=None, fion=None, mu0=None, Sigma_floor=None, rc=None,  tf=None, dt0=None, verbose=True, dt_skip=10, diffusion=True, photodissociation=True, carbon_capture=False, pcapture=None, MdotCO=None, tcoll=None, co_reformation=False,  preform=None, mixed=True):
      
        
        ################################
        ### default parameters
        ################################

        # system
        default_Mstar=2.0 # Msun
        default_Nz=25
        default_zmax_to_H=5. # Zmax/H
        
        ## belt parameters
        default_rbelt=100.0 # au 
        default_width=default_rbelt*0.5  # au, FWHM
        default_sig_belt=default_width/(2.0*np.sqrt(2.*np.log(2.)))
        default_MdotCO=1.0e-7 # Mearth/yr
        default_fir=1.0e-3 # fractional luminosity
        default_tcoll=-1.
        
        
        ## gas parameters
        default_alphar=1.0e-3
        default_alphav=1.0e-3
        default_fco=0.1
        default_mu0=14.0
        
        ##  simulation parameters
        default_tf=1.0e6 # yr
        default_dt0=None # yr, optional cap on the adaptive timestep
        default_dt_tol=0.01 # maximum relative change of the densities per step (adaptive timestep)
        default_Ntout=11
        default_ts_out=np.linspace(0., default_tf, default_Ntout)

        default_Ntheta=10
        default_k_reform=1.0e-17 # cm3 s-1, free rate constant for gas-phase CO reformation, C+O -> CO
        default_pcapture=1. # probability that a dust grain captures a carbon atom (CI or CII) upon collision
        
        ### system
        self.Mstar=Mstar if Mstar is not None else default_Mstar
        self.Lstar=Lstar if Lstar is not None else M_to_L(self.Mstar)
        self.Nz=Nz if Nz is not None and Nz>0 else default_Nz
        self.zmax_to_H=zmax_to_H if zmax_to_H is not None and zmax_to_H>0 else default_zmax_to_H
        
    
        #### belt
        self.rbelt=rbelt if rbelt is not None else default_rbelt
        self.width=width if width is not None else self.rbelt*0.5
        self.sig_belt=self.width/(2.0*np.sqrt(2.*np.log(2.)))
        self.fir=fir if fir is not None else default_fir
        try: 
            if tcoll>0.:
                self.tcoll=tcoll
            else: self.tcoll=default_tcoll
        except:
            self.tcoll=default_tcoll


            
        #### gas parameters
        self.fco=fco if fco is not None else default_fco
        self.alphar=alphar if alphar is not None else default_alphar
        self.alphav=alphav if alphav is not None else default_alphav
        self.mu0=mu0 if mu0 is not None else default_mu0

        ### output epochs
        if isinstance(ts_out, np.ndarray):
            if (ts_out >= 0.).all() and np.all(ts_out[1:] >= ts_out[:-1]) and ts_out[-1]<2.0e10:
                self.ts_out=ts_out
            else:
                sys.exit('ts_out contains some negative epochs or it is not monotonically increasing or tf is longer than the age of the universe')
        else:
            self.ts_out=default_ts_out
        self.Nt2=self.ts_out.shape[0]
        self.tf=self.ts_out[-1]
        self.dt0=dt0 if dt0 is not None else default_dt0
        self.dt_tol=dt_tol if dt_tol is not None else default_dt_tol
        self.dt_floor_frac=1.0e-3 # cells below this fraction of the peak density do not limit the timestep
        self.dt_init=1.0 # yr, first timestep
        self.dt_min=1.0e-6 # yr, steps this short are always accepted (guarantees progress)
        
        ################################
        #### calculate basic properties of the simulation
        ################################

        self.viscous=viscous
        self.diffusion=diffusion
        self.photodissociation=photodissociation
        self.ionization=ionization
        self.cr_ion=cr_ion
        self.co_reformation=co_reformation
        self.k_reform=k_reform if (k_reform is not None and k_reform>=0.) else default_k_reform
        self.carbon_capture=carbon_capture
        self.pcapture=pcapture if (pcapture is not None and pcapture>=0. and pcapture<=1.) else default_pcapture

        #### temperature and viscosity at the belt center
        if T==None or T<=0.0:
            self.Tb=278.3*(self.Lstar**0.25)*self.rbelt**(-0.5) # K # Temperature at belt
        else: self.Tb=T
        self.cs=np.sqrt(kb*self.Tb/(self.mu0*mp)) # m/s sounds speed at belt
        self.Omega=2.0*np.pi*np.sqrt(self.Mstar/(self.rbelt**3.0)) # 1/yr
        self.Omega_s=self.Omega/year_s
        self.H=self.cs/self.Omega_s/au_m # au
        self.nur=self.alphar*kb*self.Tb/(self.mu0*mp)/(self.Omega_s) # m2/s 1.0e13*np.ones(Nr) #
        self.nur_au2_yr=self.nur*year_s/(au_m**2.0)
        self.nuv=self.alphav*kb*self.Tb/(self.mu0*mp)/(self.Omega_s) # m2/s 1.0e13*np.ones(Nr) #
        self.nuv_au2_yr=self.nuv*year_s/(au_m**2.0)

        ## viscous timescales
        self.tvisr=self.rbelt**2./self.nur_au2_yr
        self.tvisv=self.H**2./self.nuv_au2_yr

        
        #### spatial grid
        self.zmax=self.zmax_to_H*self.H # au
        self.zs=np.linspace(0., self.zmax, self.Nz)
        self.dz=(self.zs[1]-self.zs[0])
        self.Ntheta=int(Ntheta) if Ntheta is not None and Ntheta>0 else default_Ntheta
        self.thetas=np.linspace(0., np.pi/2.-1.0e-3, self.Ntheta)
        # the discrete angle integral of sin(theta) is slightly below 1 (0.996 for Ntheta=10); dividing by it
        # makes the unshielded photodissociation and ionisation rates exact
        self.theta_norm=trapezoid(np.sin(self.thetas), self.thetas) if self.Ntheta>1 else 1.
        # weights such that sum_k f(theta_k)*w_theta[k] = trapezoid(sin(theta)*f(theta), theta)/theta_norm
        if self.Ntheta>1:
            h=np.diff(self.thetas)
            w=np.zeros(self.Ntheta)
            w[:-1]+=0.5*h
            w[1:]+=0.5*h
            self.w_theta=w*np.sin(self.thetas)/self.theta_norm
        else:
            self.w_theta=np.ones(1) # a single vertical ray
        self.inv_cos=1./np.cos(self.thetas) # path length factor of each ray
        # yr, unshielded CI photoionisation timescale in the ISRF (rate 3.39e-10 s-1) with the Leiden database
        # CI photoionisation cross section (Heays et al. 2017; see photodissociation/README.md). Until December
        # 2026 this was 100.4 yr, from a constant cross section of 1.6e-17 cm2.
        self.t_ion=93.53
        
        #### adaptive timestep: each step is chosen so that the CO, CI and CII densities change by at most
        #### ~dt_tol (relative) in the cells above dt_floor_frac of their peak. Photodissociation, ionisation
        #### and the viscous loss are solved exactly over each step, so the only stability limit is that of the
        #### explicit vertical diffusion (0.3 dz^2/nu_v); dt0, if given, caps the step further. Steps are
        #### shortened to land exactly on the output epochs ts_out.
        self.dt_diff=0.3*self.dz**2/self.nuv_au2_yr # yr
        self.dt_max=self.dt_diff if self.diffusion else np.inf
        if self.dt0 is not None:
            self.dt_max=min(self.dt_max, self.dt0)
        self.dt=min(self.dt_init, self.dt_max) # current timestep, updated during the simulation
        
        # this is to calculate numerically a factor used to calculate the gas input rate
        Nr=10000
        rs=np.linspace(1.0e-11, self.rbelt+self.width*3, Nr)
        dr=rs[1]-rs[0]
        Sdot_comets=np.zeros(Nr)
        Sdot_comets=np.exp( -0.5* 2* (rs-self.rbelt)**2.0 / (self.sig_belt**2.) ) # factor 2 inside exponential is to make Mdot prop to Sigma**2
        #Sdot_comets[mask_belt]=np.exp( - (self.grid.rs[mask_belt]-self.rbelt)**2.0 / (2.*self.sig_belt**2.) ) # factor 2 inside exponential is to make Mdot prop to Sigma**2 
        Sdot_comets=Sdot_comets/(2.*np.pi*np.sum(Sdot_comets*rs*dr)) # normalized to 1
        for ir in range(Nr):
            if rs[ir]>self.rbelt:
                ibelt=ir
                break
        self.geometry_belt=Sdot_comets[ibelt] * np.exp(-0.5* (self.zs/self.H)**2.)/(np.sqrt(2.*np.pi)*self.H) 

        # # this is to calculate numerically a factor used to calculate the gas input rate
        # self.geometry_belt=1./(np.sqrt(2.*np.pi)*(self.sig_belt/np.sqrt(2.))*2.*np.pi*self.rbelt) * np.exp(-0.5* (self.zs/self.H)**2.)/(np.sqrt(2.*np.pi)*self.H)  # factor sqrt(2) dividing sig_belt is to make Mdot prop to Sigma**2 

        
        dir_path = os.path.dirname(os.path.realpath(__file__))+'/photodissociation/'

        table_selfshielding=np.loadtxt(dir_path+'self-shielding.dat')
        self.logNCO_table=np.log10(table_selfshielding[0,:])
        self.logfCO_table=np.log10(table_selfshielding[1,:])
        self.logfCO = interpolate.interp1d(self.logNCO_table, self.logfCO_table)
        self.minNCO=table_selfshielding[0,0]
        self.maxNCO=table_selfshielding[0,-1]
        

        
        #### CO input rate and fractional luminosity (functions of time: MdotCO_t and fir_t)
        self.fir_tf=self.fir # value at t=tf (constant if tcoll<0)
        if MdotCO is None: # calculate Mdot CO based on fir
            if self.tcoll<0.:
                print('fixed CO input rate based on constant fractional luminosity')
            else:
                print('varying CO input rate based on final fractional luminosity and tcoll given by the user')
            self.MdotCO_tf= self.fco* 1.2e-3 * self.rbelt**1.5 / self.width  * self.fir_tf**2. * self.Lstar * self.Mstar**(-0.5) # Mearth/ yr
        elif MdotCO>0.:
            if self.tcoll<0.:
                print('fixed CO input rate based on Mdot given by the user')
            else:
                print('varying CO input rate based on final Mdot and tcoll given by the user')
            self.MdotCO_tf=MdotCO
        else:
            raise ValueError('input MdotCO must be a float greater than zero')

        # sampled at the output epochs until the simulation runs, then at every simulated step (ts_sim)
        self.ts_sim=self.ts_out*1.
        self.Nt=self.ts_sim.shape[0]
        self.MdotCO=self.MdotCO_t(self.ts_sim)
        self.fir=self.fir_t(self.ts_sim)

        ### expected surface density


        self.rho_dot=self.MdotCO_t(0.)*self.geometry_belt
        self.rho_eq_unshielded = self.rho_dot * 130.

        if self.co_reformation:
            # estimated reformation timescale, using the max C+O density reachable as the CO input rate density x the (radial) viscous timescale
            # (analogous to rho_eq_unshielded above, which uses the same rho_dot but the unshielded CO photodissociation timescale of 130 yr instead;
            # tvisr, not tvisv, matches Sigma_SS=MdotCO*tvis in Marino+2022, i.e. the reservoir that can build up under shielding)
            rho_CO_max=self.rho_dot*self.tvisr # Mearth/au3
            n_ref=np.max(rho_CO_max)*Mearth/au_cm**3./(12.*mp) # cm-3, proxy for both n_C and n_O (see R_CO_reformation)
            self.t_reform=1./(self.k_reform*n_ref) if n_ref>0. else np.inf # yr
            if self.dt>0.1*self.t_reform:
                print('WARNING: timestep (%1.1e yr) does not resolve the estimated CO reformation timescale (~%1.1e yr, from max C+O density = MdotCO_density x t_vis); reduce dt0 or k_reform to avoid unstable/unphysical results'%(self.dt, self.t_reform))

        # /(2.*np.pi*self.rbelt*np.sqrt(2.*np.pi)*self.sig_belt)
        # self.rho_eq_unshielded=self.Sigma_dot*130./(np.sqrt(2.*np.pi)*self.H)

        
        
        # self.Sigma_eq=self.MdotCO[0]*/(3.*np.pi*self.nur_au2_yr)
        # self.rho_eq_midplane=self.Sigma_eq/(np.sqrt(2.*np.pi)*self.H)
        # self.Sigma_dot=self.MdotCO[0]/(2.*np.pi*self.rbelt*np.sqrt(2.*np.pi)*self.sig_belt)
        # self.rho_eq_unshielded=self.Sigma_dot*130./(np.sqrt(2.*np.pi)*self.H)

        ######## initial condition
        self.rhos0=np.zeros((3, self.Nz)) 
        self.rhotot=np.zeros(self.Nz)
        self.rhotot= self.rho_eq_unshielded * np.exp( - 0.5* (self.zs/self.H)**2 )
        self.rhos0[1,:]=self.rhotot*1.0e-10
        self.rhos0[0,:]=self.rhotot*1.0e-10# -self.rhos0[1,:]*28./12

        self.verbose=verbose                           
        if self.verbose:
            print('Zmax = %1.1f au'%(self.zmax))
            print('Ntheta = %1.0f'%(self.Ntheta))
            print('Nz = %i'%(self.Nz))
            print('adaptive timestep: maximum relative change per step = %1.1e, maximum timestep = %1.1e yr'%(self.dt_tol, self.dt_max))
            # print('vertical diffusion timescale to cross one vertical bin = %1.1e yr'%(self.dz**2./self.nuv_au2_yr))
            print('t_diffusion = %1.1e yr'%self.tvisv)
            print('t_vis = %1.1e yr'%self.tvisr)
            print('MdotCO at t=0 is %1.1e Mearth/yr'%(self.MdotCO_t(0.)))
            print('MdotCO at t=%1.1e is %1.1e Mearth/yr'%(self.tf, self.MdotCO_t(self.tf)))
            print('SigmadotCO at t=%1.1e is %1.1e Mearth/yr/au2'%(self.tf, Sdot_comets[ibelt]*self.MdotCO_t(self.tf)))
            print('T = %1.1f K'%(self.Tb))
            if self.co_reformation:
                print('CO reformation on, k_reform = %1.1e cm3/s, estimated reformation timescale = %1.1e yr'%(self.k_reform, self.t_reform))
            if self.carbon_capture:
                print('carbon capture on, pcapture = %1.2f'%(self.pcapture))
    ##############################################
    ################ METHODS ###################
    ##############################################



    def Diffusion(self, rho_temp):
        # assume 0 index is midplane and -1 index is at Zmax
    
        rhosp1=np.concatenate([rho_temp[:,1][:,None],rho_temp], axis=1) # copies 2nd cell (just above the midplane) and puts it just below the midplane to extend vertical grid

    
        rho_tot=rhosp1[0,:]+(rhosp1[1,:]+rhosp1[2,:])*(28./12.) # CO+CI+CII+O, N+1
        eps=np.ones((3,self.Nz+1))
        mask_m=rho_tot>0.

        eps[0,mask_m]=rhosp1[0,mask_m]/rho_tot[mask_m]
        eps[1,mask_m]=rhosp1[1,mask_m]/rho_tot[mask_m]
        eps[2,mask_m]=rhosp1[2,mask_m]/rho_tot[mask_m]
    
        eps_dot_half=(eps[:,1:]-eps[:,:-1])/(self.dz) # Nz at cell boundaries # first derivative
    
        rho_tot_half=(rho_tot[1:]+rho_tot[:-1])/2. # Nz at cell boundaries
    
        F_half=(self.nuv_au2_yr*rho_tot_half*eps_dot_half) # Nz at cell boundaries
        
        rhodot_diff=np.zeros((3,self.Nz))    
        rhodot_diff[:,:-1]= (F_half[:,1:]-F_half[:,:-1])/(self.dz) # Nz-1 # 2nd derivative
        rhodot_diff[:,-1]= -F_half[:,-1]/self.dz # top cell: no flux through zmax, so it gains what the cell below loses
    
        return rhodot_diff

    def viscous_tau(self):

        return 2./3. * self.rbelt * np.sqrt(2.*np.pi)*(self.sig_belt/np.sqrt(2.)) / self.nur_au2_yr  # yr derived from steady-state condition from Metzger+2012. Factor 1/sqrt(2) comes from the fact that release rate is prop to sigma**2
    
    def Viscous_evolution(self, rho_temp, t):

        return rho_temp/self.viscous_tau()

    def Gas_input(self, MdotCO):
        
        # Mdot in earth masses / yr
        return MdotCO*self.geometry_belt


    def shielding_rates(self, NCOs, NCIs):
        """Angle-averaged shielding factors from the column densities above (index 0) and below (index 1)
        each cell, NCOs and NCIs of shape (2, Nz) in cm-2.
        Returns (f_ph, f_ion), each of shape Nz and summed over both sides: f_ph is the CO photodissociation
        shielding (CO self-shielding times CI shielding; 2 when unshielded) and f_ion the CI shielding
        of CI photoionisation (2 when unshielded)."""
        kcI=np.exp(-(NCIs[:,:,None]*sigma_c1)*self.inv_cos)          # (2, Nz, Ntheta)
        kco=self.shielding_CO_self(NCOs[:,:,None]*self.inv_cos)
        f_ph=np.einsum('szk,k->z', kco*kcI, self.w_theta)
        f_ion=np.einsum('szk,k->z', kcI, self.w_theta)
        return f_ph, f_ion

    def shielding_CO_self(self, NCO):
        """CO self-shielding factor for CO column densities NCO (cm-2, any shape): interpolated in log-log
        from the table, 1 below its range and 0 above it."""
        logN=np.log10(np.maximum(NCO, 1.0e-300)) # empty columns (or round-off below 0) are unshielded
        return 10.0**np.interp(logN, self.logNCO_table, self.logfCO_table, left=0., right=-np.inf)

    def shielding_CO(self, NCO, NCI):
        """CO photodissociation shielding factor along rays with column densities NCO and NCI (cm-2)."""
        return self.shielding_CO_self(NCO)*np.exp(-NCI*sigma_c1)

    def Photodissociation_CO(self, rho_temp):
        """CO photodissociation rate (Mearth/au3/yr) with the current column densities."""
        f_ph, _ = self.shielding_rates(*self.columns_stacked())
        return f_ph*rho_temp[0,:]/260.

    def R_ion(self):
        """CI photoionisation rate (1/yr) with the current column densities."""
        _, f_ion = self.shielding_rates(*self.columns_stacked())
        return f_ion/(2*self.t_ion)

    def columns_stacked(self):
        return np.stack([self.NCOs_top, self.NCOs_bottom]), np.stack([self.NCIs_top, self.NCIs_bottom])

    
    def R_recomb(self, rho_temp):
        # alpha in units of # units of cm3 s-1
        # alpha*ne. ne=ncII.
        
        return f_alpha_R(self.Tb) * (rho_temp[2,:]*Mearth/au_cm**3./(12.*mp))*year_s  # year-1, alpha * ncII


    def R_CO_reformation(self, rho_temp):
        # gas-phase CO reformation, C + O -> CO, rate proportional to n_C * n_O with free rate constant k_reform [cm3 s-1]
        # free atomic O is not tracked explicitly; since CO photodissociation is its only source and produces C and O in equal numbers,
        # and this reaction removes them in equal numbers too, n_O = n_CI+n_CII holds at all times (same assumption already used in rho_tot/eps above)
        n_CI  = rho_temp[1,:]*Mearth/au_cm**3./(12.*mp) # cm-3
        n_CII = rho_temp[2,:]*Mearth/au_cm**3./(12.*mp) # cm-3
        n_O   = n_CI+n_CII # cm-3

        Rn_CI  = self.k_reform*n_CI*n_O*year_s  # yr-1 cm-3, C0+O -> CO consumed from CI
        Rn_CII = self.k_reform*n_CII*n_O*year_s # yr-1 cm-3, C++O -> CO consumed from CII

        return Rn_CI, Rn_CII # yr-1 cm-3

    def R_c_capture(self, fir):
        # kinetic-theory collision rate between a carbon atom and dust grains: n_d(0)*sigma_d * v_th,C, evaluated at
        # the belt center (r=rbelt, z=0). n_d*sigma_d (total grain cross-sectional area per unit volume) is derived
        # from fir via two Gaussian normalizations: fir=sigma_tot/(4 pi rbelt^2) is converted to the peak (r=rbelt)
        # face-on optical depth of the belt using its radial width (sig_belt), then to a midplane volume quantity
        # using the vertical dust scale height (taken equal to the gas scale height, self.H); the relative velocity
        # is taken to be the carbon thermal speed, since gas and dust share the same bulk orbital motion and it is
        # the random/thermal motion that drives collisions
        v_th_C = np.sqrt(8.*kb*self.Tb/(np.pi*12.*mp)) # m/s
        v_th_C_au_yr = v_th_C*year_s/au_m # au/yr
        return v_th_C_au_yr * fir * self.rbelt / (np.pi * self.sig_belt * self.H) # yr-1

    def R_ion_CR_C(self):

        # estimate effect cosmic ray ionization could have via the Prasad-Tarafdar mechanism. For that we assume nh2/(nco+ncI+ncII)=1e4

        # n_h2=( rho_temp[0,:]/28 + rho_temp[1,:]/12. + rho_temp[2,:]/12 ) * (Mearth) / mp # mol/au3

        zeta_H2 = 1.0e-16 # s-1 per molelule of H2, Heays, A.~N. et al+2017 https://home.strw.leidenuniv.nl/~ewine/photo/display_h2_ca2bf3f6b7e18a508253e9521510a4b5.html
        A_C_CR = 1.94 # from Prasad & Huntress (1980, ApJS, 43, 1) table 2
        # A_C_CRP=2.6e2 # Heays, A.~N. et al+2017  KIDA database https://kida.astrochem-tools.org/reaction/2614/C_+_CRP.html?filter=Both
        
        R_cr = A_C_CR * zeta_H2 * year_s # yr-1

        return R_cr


    def R_ion_CR_O(self):

        # estimate effect cosmic ray ionization could have via the Prasad-Tarafdar mechanism. For that we assume nh2/(nco+ncI+ncII)=1e4

        # n_h2=( rho_temp[0,:]/28 + rho_temp[1,:]/12. + rho_temp[2,:]/12 ) * (Mearth) / mp # mol/au3

        zeta_H2 = 1.0e-16 # s-1 per molelule of H2, https://home.strw.leidenuniv.nl/~ewine/photo/display_h2_ca2bf3f6b7e18a508253e9521510a4b5.html
        A_O_CR = 2.8 # KIDA database (A or alpha parameter for C + CRP = C+ + e)
        A_O_CRP= 2.7 # https://kida.astrochem-tools.org/search.html?species=O&reactprod=reactants&astroplaneto=Both&ionneutral=ion&isomers=1&ids=
        
        R_cr = (A_O_CR+A_O_CRP) * zeta_H2 * year_s # yr-1

        return R_cr

    
    def column_densities(self, rho_CO, rho_CI):
        """CO and CI column densities (cm-2) above (index 0) and below (index 1) each cell, excluding the
        cell itself; the column below crosses the midplane into the other (mirrored) hemisphere.
        Returns NCOs, NCIs, each of shape (2, Nz)."""
        out=[]
        for rho, m in ((rho_CO, 28.), (rho_CI, 12.)):
            conv=Mearth/au_cm**2./(m*mp)
            N_tot=2*trapezoid(rho, self.zs)*conv
            N_top=np.zeros(self.Nz)
            N_top[:-1]=np.cumsum(rho[:0:-1])[::-1]*self.dz*conv # sum of the cells above
            N_bottom=N_tot-N_top-rho*self.dz*conv
            out.append(np.stack([N_top, N_bottom]))
        return out[0], out[1]

    def update_column_densities(self, rho_temp):
        NCOs, NCIs = self.column_densities(rho_temp[0,:], rho_temp[1,:])
        self.NCOs_top, self.NCOs_bottom = NCOs
        self.NCIs_top, self.NCIs_bottom = NCIs

    def time_decay(self, t):
        """Factor by which the fractional luminosity at time t exceeds its value at tf (1 if tcoll<0)."""
        if self.tcoll<0.:
            return np.ones_like(t, dtype=float) if np.ndim(t)>0 else 1.0
        return (1.+self.tf/self.tcoll)/(1.+np.asarray(t, dtype=float)/self.tcoll)

    def MdotCO_t(self, t):
        """CO input rate (Mearth/yr) at time t (yr)."""
        return self.MdotCO_tf*self.time_decay(t)**2.

    def fir_t(self, t):
        """Fractional luminosity at time t (yr)."""
        return self.fir_tf*self.time_decay(t)

    def max_rel_change(self, rho_old, rho_new):
        """Largest relative change of the CO, CI or CII density over a step, |drho|/max(rho_old, rho_new),
        among the cells above dt_floor_frac of each species' peak both before and after the step."""
        r=0.
        for k in range(rho_new.shape[0]):
            floor=max(self.dt_floor_frac*rho_new[k,:].max(), 1.0e-300)
            mask=(rho_new[k,:]>floor) & (rho_old[k,:]>floor)
            if np.any(mask):
                r=max(r, np.max(np.abs(rho_new[k,mask]-rho_old[k,mask])/np.maximum(rho_old[k,mask], rho_new[k,mask])))
        return r

    def vertical_evolution(self):
        ### function to evolve the disc until self.tf with an adaptive timestep:
        ### after each step dt is rescaled so that the densities change by ~dt_tol per step;
        ### a step that changes them by more than 2*dt_tol is repeated with a smaller dt.
        grow_max=1.5    # maximum growth factor of dt between steps
        shrink_min=0.2  # strongest reduction of dt after a rejected step

        self.ts=np.zeros(self.Nt2)
        self.rhos=np.zeros((3, self.Nz,self.Nt2 ))

        rho_temp=self.rhos0*1.0
        t=0.
        j=0 # next output epoch
        dt=min(self.dt_init, self.dt_max)
        ts_steps=[0.]
        self.n_rejected=0

        pbar=tqdm(total=self.tf, unit='yr', unit_scale=True)
        while j<self.Nt2:
            # save the output epochs reached
            if self.ts_out[j]<=t*(1.+1.0e-12):
                self.rhos[:,:,j]=rho_temp*1.
                self.ts[j]=t
                j+=1
                continue

            # shorten the step to land exactly on the next output epoch
            dt_step=min(dt, self.dt_max)
            to_output=self.ts_out[j]-t
            reaches_output=dt_step>=to_output
            if reaches_output:
                dt_step=to_output

            self.dt=dt_step
            rho_new=self.Rho_next(rho_temp, self.MdotCO_t(t+0.5*dt_step), self.fir_t(t+0.5*dt_step), t)
            r=self.max_rel_change(rho_temp, rho_new)

            if r>2.*self.dt_tol and dt_step>self.dt_min: # too large a change: repeat the step with a smaller dt
                dt=dt_step*max(shrink_min, self.dt_tol/r)
                self.n_rejected+=1
                continue

            rho_temp=rho_new
            t_new=self.ts_out[j] if reaches_output else t+dt_step
            pbar.update(t_new-t)
            t=t_new
            ts_steps.append(t)

            # next timestep (a step shortened to reach an output does not shrink the following one)
            dt_next=dt_step*(min(grow_max, self.dt_tol/r) if r>0. else grow_max)
            dt=max(dt_next, dt) if reaches_output else dt_next
        pbar.close()

        self.update_column_densities(rho_temp) # column densities of the final state
        # CO input rate and fractional luminosity at every simulated step
        self.ts_sim=np.array(ts_steps)
        self.Nt=self.ts_sim.shape[0]
        self.MdotCO=self.MdotCO_t(self.ts_sim)
        self.fir=self.fir_t(self.ts_sim)
        print('simulation finished')


    def Rho_next(self, rho_temp, MdotCO, fir, t):
        """Advance the CO, CI and CII densities by self.dt (operator split: transport, then CO input and
        photodissociation, then ionisation and recombination)."""
        ###########################################
        ################ viscous evolution (radial loss at a fixed rate, solved exactly)
        ###########################################
        if self.viscous:
            rho_next=rho_temp*np.exp(-self.dt/self.viscous_tau())
        else:
            rho_next=rho_temp*1.
        ###########################################
        ################ diffusion evolution (explicit: dt <= 0.3 dz^2/nu_v)
        ###########################################
        if self.diffusion:
            rho_next=rho_next+self.dt*self.Diffusion(rho_next)

        rho_dot_in=self.Gas_input(MdotCO)
        f_ion=None
        ###########################################
        ############## CO input + photodissociation
        ###########################################
        if self.photodissociation:
            # Solve drho_CO/dt = rho_dot_in - rho_CO/tau exactly over dt in each cell, with tau (which depends
            # on the CO and CI columns through shielding) evaluated at the mid-step state.
            rho_CO_start=rho_next[0,:].copy()
            rho_CI_start=rho_next[1,:].copy()

            # predictor: shielding including this step's input
            f_ph, _ = self.shielding_rates(*self.column_densities(rho_CO_start+self.dt*rho_dot_in, rho_CI_start))
            rho_CO_end, rho_CO_destroyed = self.CO_exact_step(rho_CO_start, rho_dot_in, f_ph)

            # corrector: shielding at the mid-step state
            rho_CO_mid=0.5*(rho_CO_start+rho_CO_end)
            rho_CI_mid=rho_CI_start+0.5*rho_CO_destroyed*muc1co
            f_ph, f_ion = self.shielding_rates(*self.column_densities(rho_CO_mid, rho_CI_mid))
            rho_CO_end, rho_CO_destroyed = self.CO_exact_step(rho_CO_start, rho_dot_in, f_ph)

            rho_next[0,:]=rho_CO_end
            rho_next[1,:]=rho_CI_start+rho_CO_destroyed*muc1co
        else:
            rho_next[0,:]=rho_next[0,:]+self.dt*rho_dot_in

        ###########################################
        ############## ionisation and recombination
        ###########################################
        # Solved exactly over dt for fixed rate coefficients: an explicit update becomes unstable
        # (CII oscillates and diverges) once dt exceeds the recombination time 1/(alpha*n_e).
        if self.ionization or self.cr_ion:
            k_ion=0.
            if self.ionization:
                if f_ion is None: # CI shielding from the columns after transport
                    _, f_ion = self.shielding_rates(*self.column_densities(rho_next[0,:], rho_next[1,:]))
                k_ion=k_ion+f_ion/(2*self.t_ion)                  # photoionisation, 1/yr
            if self.cr_ion: k_ion=k_ion+self.R_ion_CR_C()         # cosmic-ray induced ionisation, 1/yr
            c_rec=self.recomb_coeff() if self.ionization else 0.  # recombination: dRho_CII/dt = -c_rec*Rho_CII**2
            rho_next[1,:], rho_next[2,:] = self.ionization_exact_step(rho_next[1,:], rho_next[2,:], k_ion, c_rec)

        ###########################################
        ############## CO reformation
        ###########################################
        if self.co_reformation:
            Rn_CI, Rn_CII=self.R_CO_reformation(rho_next)
            # cap at the reservoir actually available after the previous operator-split substeps (rho_next): otherwise an
            # unresolved (large dt*rate) step can consume more C/O than exists, get silently clipped to
            # zero by the floor below, while the corresponding CO mass gain was already added in full,
            # manufacturing mass out of nothing and driving a runaway
            dCI=np.minimum(self.dt*Rn_CI*(12.*mp)*au_cm**3./Mearth, rho_next[1,:])
            dCII=np.minimum(self.dt*Rn_CII*(12.*mp)*au_cm**3./Mearth, rho_next[2,:])

            rho_next[0,:]=rho_next[0,:]+(dCI+dCII)*(28./12.)
            rho_next[1,:]=rho_next[1,:]-dCI
            rho_next[2,:]=rho_next[2,:]-dCII

        ###########################################
        ############## carbon capture by dust grains
        ###########################################
        if self.carbon_capture:
            Rcap=self.R_c_capture(fir)*self.pcapture # yr-1
            # same reservoir cap as CO reformation above, for the same reason
            dCI_cap=np.minimum(self.dt*rho_next[1,:]*Rcap, rho_next[1,:])
            dCII_cap=np.minimum(self.dt*rho_next[2,:]*Rcap, rho_next[2,:])

            rho_next[1,:]=rho_next[1,:]-dCI_cap
            rho_next[2,:]=rho_next[2,:]-dCII_cap

        rho_next[rho_next<0.]=0.

        return rho_next

    def CO_exact_step(self, rho_CO_start, rho_dot_in, f_ph):
        """Exact solution of drho_CO/dt = rho_dot_in - rho_CO/tau over self.dt, with tau=260 yr/f_ph fixed
        (f_ph: shielding factor summed over both sides, 2 when unshielded).
        Returns rho_CO at the end of the step and the rho_CO destroyed during it."""
        tau=260./np.maximum(f_ph, 1.0e-300) # yr
        f=-np.expm1(-self.dt/tau)   # 1 - exp(-dt/tau), accurate when dt/tau is tiny
        rho_CO_end=rho_CO_start*(1.-f)+rho_dot_in*tau*f
        rho_CO_destroyed=rho_CO_start+self.dt*rho_dot_in-rho_CO_end
        return rho_CO_end, rho_CO_destroyed

    def recomb_coeff(self):
        # recombination rate per unit CII mass density: R_recomb(rho) = recomb_coeff()*rho_CII  (1/yr per Mearth/au3)
        return f_alpha_R(self.Tb)*Mearth/au_cm**3./(12.*mp)*year_s

    def ionization_exact_step(self, rho_CI, rho_CII, k_ion, c_rec):
        """Exact solution over self.dt of dRho_CII/dt = k_ion*Rho_CI - c_rec*Rho_CII**2 with the total carbon
        Rho_CI+Rho_CII fixed (a Riccati equation; electrons come from carbon, so n_e = n_CII).
        Returns the new CI and CII densities; both stay non-negative and carbon is conserved."""
        rho_C=rho_CI+rho_CII
        k=np.broadcast_to(np.asarray(k_ion, dtype=float), rho_C.shape)
        a=k*rho_C # dRho_CII/dt = a - k*Rho_CII - c*Rho_CII**2
        D=np.sqrt(k**2+4.*a*c_rec)
        rho_CII_new=np.empty_like(rho_C)

        ok=D>0.
        # equilibrium written as 2a/(k+D) to avoid cancellation when 4ac << k**2
        rho_eq=2.*a[ok]/(k[ok]+D[ok])
        u0=rho_CII[ok]-rho_eq
        one_minus_E=-np.expm1(-D[ok]*self.dt)
        rho_CII_new[ok]=rho_eq+D[ok]*u0*(1.-one_minus_E)/(D[ok]+c_rec*u0*one_minus_E)

        # no ionisation and no CII (D=0): nothing changes; no ionisation with CII: pure recombination
        no=~ok
        rho_CII_new[no]=rho_CII[no]/(1.+c_rec*rho_CII[no]*self.dt)

        rho_CII_new=np.clip(rho_CII_new, 0., rho_C)
        return rho_C-rho_CII_new, rho_CII_new
        
    def plot_panels(self, ts_plot=None, cmap='magma'):

        # font size and style
        font= {'family':'Times New Roman', 'size': 10}
        rc('font', **font)

        cmap=plt.get_cmap('magma')
        vmin=0.1
        vmax=0.8
        if ts_plot is None:
            ts_plot=np.logspace(3, int(np.log10(self.tf)), int(np.log10(self.tf))-3+1)
        Ntplot=len(ts_plot)
        major_ticks_x=np.arange(0., 10.0, 2.0)
        minor_ticks_x=np.arange(0., 10.0, 0.5)

        fig=plt.figure(figsize=(8,5.))
        ax1=fig.add_subplot(231)
        ax2=fig.add_subplot(232)
        ax3=fig.add_subplot(233)
        ax4=fig.add_subplot(234)

        gs = fig.add_gridspec(2,3)
        ax5=fig.add_subplot(gs[1, 1:])


        for it, ti in enumerate(ts_plot):

            ## find right epoch
            for j in range(self.Nt2):
                if self.ts[j]>=ti:
                    break
            # plot the right epoch
            x=vmin+(vmax-vmin)*it/(Ntplot-1.)
            colori=cmap(x)
            time_str=sci_notation(ts_plot[it]/1.0e6, sig_fig=0)+' Myr'

            ax1.plot(self.zs/self.H, self.rhos[0,:,j], color=colori, label=time_str)
            ax2.plot(self.zs/self.H, self.rhos[1,:,j], color=colori)
            ax3.plot(self.zs/self.H, self.rhos[2,:,j], color=colori)

    
        ax1.plot(self.zs/self.H,self.rho_eq_unshielded, ls='--', color='grey')

        NCOs=np.cumsum(self.rhos[0,::-1,-1])[::-1]*self.dz*Mearth/au_cm**2/(28.*mp)
        NCIs=np.cumsum(self.rhos[1,::-1,-1])[::-1]*self.dz*Mearth/au_cm**2/(12.*mp)
        NCIIs=np.cumsum(self.rhos[2,::-1,-1])[::-1]*self.dz*Mearth/au_cm**2/(12.*mp)

        ax4.axhline(NCO_midplane/2., color='C0', ls=':')
        ax4.axhline(NCI_midplane/2., color='C1', ls=':')

        ax4.plot(self.zs[:]/self.H,NCOs, color='C0', label='CO')
        ax4.plot(self.zs[:]/self.H,NCIs, color='C1', label='CI')
        ax4.plot(self.zs[:]/self.H,NCIIs, color='C3', label='CII')


        Sigmas=2*np.sum(self.rhos[:,1:,:]*self.dz, axis=1)+self.rhos[:,0,:]*self.dz # N emisphere + midplane 

        ax5.plot(self.ts/1.0e6, Sigmas[0,:], color='C0', label='CO' )
        ax5.plot(self.ts/1.0e6, Sigmas[1,:], color='C1', label='CI')
        ax5.plot(self.ts/1.0e6, Sigmas[2,:], color='C3', label='CII')


        axs=[ax1,ax2,ax3, ax4]
        for i, axi in enumerate(axs):
            axi.set_xticks(major_ticks_x)                                                       
            axi.set_xticks(minor_ticks_x, minor=True)
            axi.set_xlim(0, self.zmax/self.H)
            if axi!=ax4: axi.set_ylim(0.,)
            axi.set_xlabel(r'$z/H$')

        ax1.set_ylabel(r'Gas density [$M_{\oplus}$ au$^{-3}$]')
        ax4.set_ylabel(r'Column density above z [cm$^{-2}$]')
        ax5.set_ylabel(r'Suface density [$M_{\oplus}$ au$^{-2}$]')
        ax5.set_xlabel('Time [Myr]')
        ts_left=self.ts[1] if (self.ts[0]==0. and self.ts.shape[0]>1) else self.ts[0] # avoid xlim(0,...) on a log axis
        ax5.set_xlim(ts_left/1.0e6, self.ts[-1]/1.0e6)

        for axi in axs[:-1]:
            axi.ticklabel_format(scilimits=(0,0))
        ax4.set_yscale('log')    
        ax5.set_xscale('log')    
        ax5.set_yscale('log')    
    
        locmaj = matplotlib.ticker.LogLocator(base=10,numticks=8) 
        locmin = matplotlib.ticker.LogLocator(base=10.0,subs=np.arange(2, 10) * .1,numticks=100) # subs=(0.2,0.4,0.6,0.8)
        ax4.yaxis.set_major_locator(locmaj)
        ax4.yaxis.set_minor_locator(locmin)
        locmaj = matplotlib.ticker.LogLocator(base=10,numticks=8) 
        locmin = matplotlib.ticker.LogLocator(base=10.0,subs=np.arange(2, 10) * .1,numticks=100) # subs=(0.2,0.4,0.6,0.8)
        ax5.yaxis.set_major_locator(locmaj)
        ax5.yaxis.set_minor_locator(locmin)


        ax1.set_title('CO')
        ax2.set_title('CI')
        ax3.set_title('CII')
        # ax4.set_title('Column densities')

        ax1.legend(loc=1, frameon=False, ncol=1, fontsize=8)
        ax4.legend(loc=3, frameon=False, ncol=1, fontsize=8)
        ax5.legend(loc=2, frameon=False, ncol=1, fontsize=8)
        ax5.yaxis.set_label_position("right")
        ax5.yaxis.tick_right()
        ax5.tick_params(which='both', left=True)

        plt.tight_layout()

        return fig

        


