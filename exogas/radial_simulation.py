import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from scipy import interpolate
import sys, os
from tqdm import tqdm

from exogas.constants import *
from exogas.functions_misc import *

class radial_simulation:
    """
    A class used to simulate the evolution of gas in debris discs considering CO gas release, viscous evolution, diffusion, CO photodissociation and carbon capture by dust. 

    ...

    Attributes
    ----------
    Mstar : float
        Stellar mass in units of solar masses
    Lstar : float
        Stellar luminosity in units of solar luminosity
    rmin : float
        minimum radius in the simulation grid
    rmax0 : float
        minimum maximum radius in the simulation grid in au. The actual maximum radius is calculated based on the viscosity, belt radius and length of the simulation 
    resolution: float
        ratio between the width and radius of radial bins (it is constant along the grid)
    rbelt : float
        center of the planetesimal belt, in au 
    width : float
        FWHM of the belt. The belt has a Gaussian profile.
    fir: float
        fractional luminosity of the disc at the end of the simulation.
    fco: float
        fraction of CO in planetesimals.
    alpha: float
        alpha viscosity parameter.
    fion: float
        fraction of carbon atoms that are ionised (uniform across the disc).
    mu0: float
        initial mean molecular weight.
    mus: 1d numpy array
        mean molecular weights as a function of radius, updated every timestep from the gas composition. The viscosity does not use it: nus stays fixed at its initial value (computed with mu0).
    Sigma_floor: float
        floor value of the surface density in Mearth/au**2 at the start of the simulation at rc.
    rc: float
        cut-off radius of the initial surface density in au.
    ts_out: numpy array 
        epochs that we want to obtain.
    dt0: float or None
        optional cap on the timestep in yr (default None: no cap beyond the stability limit dt_vis).
    dt_tol: float
        target maximum relative change of the CO and C surface densities per step (adaptive timestep).
    dt_max: float
        largest timestep allowed in yr: dt_vis, or dt0 if smaller.
    dt_floor_frac: float
        cells with surface densities below this fraction of the peak do not limit the timestep.
    dt_frac: float
        timestep as a fraction of the viscous timescale across the innermost radial cell (0.02).
    dt_vis: float
        dt_frac times the viscous timescale across the innermost radial cell, in yr.
    Tb: float
        temperature at the belt center in K.
    cs_b: float
        sounds speed at the belt center in m/s.
    tvis: float
        viscous timescale at the belt center in yr. 
    grid: sub-class
        class containing the radial grid parameters.
    Ts: 1d numpy array
        Temperature array in K
    cs: 1d numpy array
        sounds speeds in m/s.
    Omegas: 1d numpy array
        Keplerian frequencies in 1/yr.
    Omegas_s: 1d numpy array
        Keplerian frequencies in 1/s.
    nus: 1d numpy array
        viscosity in units of m**2/s.
    nus_au2_yr: 1d numpy array
        viscosity in units of au**2/yr.
    dt: float
        current timestep in yr (adaptive; after a simulation, the last one used).
    Nt: int
        number of simulated epochs (steps + 1), set by viscous_evolution.
    n_rejected: int
        number of steps repeated with a smaller timestep, set by viscous_evolution.
    ts_sim: 1d numpy array
        simulated epochs (the output epochs ts_out before viscous_evolution runs).
    MdotCO: 1d numpy array
        CO input rate in units of Mearth/yr at the epochs ts_sim (see MdotCO_t).
    fir: 1d numpy array
        fractional luminosity at the epochs ts_sim (see fir_t).
    log10tau_interp: function
        function that returns the CO photodissociation timescale.
    diffusion: boolean
        whether or not include radial diffusion.
    photodissociation: boolean
        whether or not to include CO photodissociation.
    carbon_capture: boolean
        whether or not to include carbon capture.
    pcapture: float
        probability that a dust grain will capture a carbon grain after a collision
    co_reformation: boolean, optional
        whether or not to include CO reformation
    preform: float, optional
        probability of CO reforming from captured carbon 
    Sigma0: 2d numpy array (2, Nr)
        Initial surface density
    ts: 1d numpy array
        output epochs (equal to ts_out: the timestep is adjusted to land on them)
    Sigma_g: Nd numpy array (2, Nr, Nt2)
        array containing the surface density of CO and C as a function of radius and time
    mixed: boolean, optional
             whether CO and carbon are vertically mixed or not.

    Methods
    -------
    Sigma_next(Sigma_prev, MdotCO, fir)
        evolves the surface density by one timestep and returns the evolved surface density array (2xNr)

    CO_exact_step(Sigma_CO_start, Sdot_in, tphCO)
        returns Sigma_CO after one timestep of CO input and photodissociation (solved exactly for a fixed tphCO) and the Sigma_CO destroyed

    Sigma_dot_vis(Sigmas)
        returns dSigma/dt and the radial velocity of the gas due to viscous evolution.

    Diffusion(Sigmas)
        returns dSigma/dt due to diffusion

    Sig_dot_p_Gauss(MdotCO)
        returns dSigma/dt due to CO release from planetesimals

    viscous_evolution()
        evolves the system and computes Sigma_g from t=0 to t=tf 

    R_c_capture(fir)
        returns  the rate at which one carbon atom is captured by dust grains

    """

    def __init__(self, Mstar=None, Lstar=None, rmin=None, resolution=None, rmax0=None, rbelt=None, width=None, fir=None, fco=None, alpha=None, fion=None, mu0=None, Sigma_floor=None, rc=None,  ts_out=None, dt0=None, dt_tol=None, verbose=True, viscous=True, diffusion=True, photodissociation=True, carbon_capture=False, pcapture=None, MdotCO=None, tcoll=None, co_reformation=False,  preform=None, mixed=False):
        """
        Parameters
        ----------
        Mstar : float, optional
             Stellar mass in units of solar masses
        Lstar : float, optional
             Stellar luminosity in units of solar luminosity
        rmin : float, optional
             minimum radius in the simulation grid
        rmax0 : float, optional
             minimum maximum radius in the simulation grid in au. The actual maximum radius is calculated based on the viscosity, belt radius and length of the simulation 
        resolution: float, optional
             ratio between the width and radius of the radial bin centered at the belt (the resolution increases with radius).
        rbelt : float, optional
             center of the planetesimal belt, in au 
        width : float, optional
             FWHM of the belt. The belt has a Gaussian profile.
        fir: float, optional
             fractional luminosity of the disc0 (value at the end of the simulation if fir decays with time).
        fco: float, optional
             fraction of CO in planetesimals.
        alpha: float, optional
             alpha viscosity parameter.
        fion: float, optional
             fraction of carbon atoms that are ionised (uniform across the disc).
        mu0: float, optional
             initial mean molecular weight.
        Sigma_floor: float
             floor value of the surface density in Mearth/au**2 at the start of the simulation at rc.
        rc: float, optional
             cut-off radius of the initial surface density in au.
        tf: float, optional
             simulation final time in yr.
        dt0: float, optional
             optional cap on the timestep in yr. The timestep is adaptive (see dt_tol) and never exceeds 0.02 times the viscous timescale across the innermost radial cell (the stability limit of the explicit viscous evolution and diffusion). By default (None) there is no other cap.
        dt_tol: float, optional
             target maximum relative change of the CO and C surface densities per step (default 0.01). Smaller values are more accurate and slower; errors scale roughly linearly with dt_tol.
        verbose: boolean, optional
             whether to print or not some values.
        diffusion: boolean, optional
             whether or not include radial diffusion.
        photodissociation: boolean, optional
             whether or not to include CO photodissociation.
        carbon_capture: boolean, optional
             whether or not to include carbon capture.
        pcapture: float, optional
             probability that a dust grain will capture a carbon grain after a collision
        co_reformation: boolean, optional
             whether or not to include CO reformation
        preform: float, optional
             probability of CO reforming from captured carbon    
        MdotCO: float, optional
             CO input rate in units of Mearth/yr. This is taken as constant if tcoll<0, or the value at t=tf if tcoll>0.
        tcoll: float, optional
             collisional timescale at t=0 in yr.
        mixed: boolean, optional
             whether CO and carbon are vertically mixed or not.
        Raises
        ------
        ValueError
            If the photodissociation timescale tables are not found in the working directory
        """
        
        ################################
        ### default parameters
        ################################

        # system
        default_Mstar=2.0 # Msun
        default_rmin=1.0  # au
        default_resolution=0.1
        default_rmax0=3.0e3 # au
        
        ## belt parameters
        default_rbelt=100.0 # au 
        default_width=default_rbelt*0.5  # au, FWHM
        default_sig_belt=default_width/(2.0*np.sqrt(2.*np.log(2.)))
        default_fir=1.0e-3 # fractional luminosity
        default_tcoll=-1.
        
        ## gas parameters
        default_fco=0.1
        default_alpha=1.0e-3
        default_fion=0.0
        default_mu0=14.0
        default_Sigma_floor=1.0e-50 # Mearth/au2
        default_rc=50. # au

        ##  simulation parameters
        default_tf=1.0e7 # yr
        default_dt0=None # yr, optional cap on the timestep (None: no cap beyond the viscous stability limit)
        default_dt_tol=0.01 # maximum relative change of the surface densities per step (adaptive timestep)
        default_Ntout=11
        default_ts_out=np.linspace(0., default_tf, default_Ntout)

        default_pcapture=1.
        default_preform=1.
        
        ### system
        self.Mstar=Mstar if Mstar is not None else default_Mstar
        self.Lstar=Lstar if Lstar is not None else M_to_L(self.Mstar)
        self.rmin=rmin if rmin is not None and rmin>0. else default_rmin
        
        if rmax0 is not None and rmax0>self.rmin:
            self.rmax0=rmax0 
        else:
            if default_rmax0> self.rmin:
                self.rmax0=default_rmax0
            else:
                raise ValueError('rmin>rmax')
    
        self.resolution=resolution if resolution is not None else default_resolution
        
        #### belt
        self.rbelt=rbelt if rbelt is not None else default_rbelt
        width=width if width is not None else self.rbelt*0.5 # width can be a scalar or array with inner and outer widths
        if np.ndim(width)==0: # symmetric radial profile (any scalar: float, int or numpy number)
            self.width=float(width)
        else: # asymmetric radial profile
            self.width=np.asarray(width, dtype=float)
            if self.width.shape!=(2,):
                raise ValueError('width must be a scalar or have two elements (inner and outer width)')
        self.sig_belt=self.width/(2.0*np.sqrt(2.*np.log(2.))) # sig_belt can be a scalar or array with inner and outer sigmas
        self.fir=fir if fir is not None else default_fir

        self.widthc=np.mean(self.width) # characteristic width (the width itself if symmetric)
        if self.resolution>self.widthc/self.rbelt/5.:
            print('Changing resolution to resolve belt width with 5 bins')
            self.resolution=self.widthc/self.rbelt/5.
            
        try: 
            if tcoll>0.:
                self.tcoll=tcoll
            else: self.tcoll=default_tcoll
        except:
            self.tcoll=default_tcoll
        #### gas parameters
        self.fco=fco if fco is not None else default_fco
        self.alpha=alpha if alpha is not None else default_alpha
        self.fion=fion if fion is not None else default_fion
        self.mu0=mu0 if mu0 is not None else default_mu0
        self.Sigma_floor=Sigma_floor if Sigma_floor is not None else default_Sigma_floor
        self.rc=rc if rc is not None else default_rc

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
        self.dt_frac=0.02 # maximum timestep as a fraction of the viscous timescale across the innermost cell (stability)
        self.dt_floor_frac=1.0e-3 # cells below this fraction of the peak surface density do not limit the timestep
        self.dt_init=1.0 # yr, first timestep
        self.dt_min=1.0e-6 # yr, steps this short are always accepted (guarantees progress)
        
        ################################
        #### calculate basic properties of the simulation
        ################################


        #### switches
        self.viscous=viscous
        self.diffusion=diffusion
        self.photodissociation=photodissociation
        self.carbon_capture=carbon_capture
        if self.carbon_capture:
            self.pcapture=pcapture if (pcapture is not None and (pcapture<=1. and pcapture>=0.)) else default_pcapture
        self.co_reformation=co_reformation
        if self.co_reformation:
            self.preform=preform if (preform is not None and (preform<=1. and preform>=0.)) else default_preform
        self.mixed=mixed
        
        #### temperature and viscosity at the belt center
        self.Tb=278.3*(self.Lstar**0.25)*self.rbelt**(-0.5) # K # Temperature at belt
        self.cs_b=np.sqrt(kb*self.Tb/(self.mu0*mp)) # m/s sounds speed at belt
        self.tvis=tau_vis(self.rbelt, self.alpha, self.cs_b, self.Mstar)

        #### spatial grid
        if self.tcoll>0.:
            rmax=max(self.rmax0, 3.0 * self.rbelt*(1.0+self.tf/self.tvis))# when Mdot becomes very small, the maximum radius is very important as it sets the evolution timescale.
        else:
            rmax=self.rmax0
        Nr=N_optim_radial_grid(self.rmin, rmax, self.rbelt, self.resolution)
        self.grid = radial_grid(rmin=self.rmin, rmax=rmax, Nr=Nr, p=0.5) 
        for ir in range(Nr):
            if self.grid.rs[ir]>self.rbelt:
                self.ibelt=ir
                break
        
        #### temporal grid
        self.Ts=278.3*(self.Lstar**0.25)*self.grid.rs**(-0.5) # K
        self.cs=np.sqrt(kb*self.Ts/(self.mu0*mp))
        self.Omegas=2.0*np.pi*np.sqrt(self.Mstar/(self.grid.rs**3.0)) # 1/yr
        self.Omegas_s=self.Omegas/year_s
        self.mus=np.ones(self.grid.Nr)*self.mu0
        self.nus=self.alpha*kb*self.Ts/(self.mus*mp)/(self.Omegas_s) # m2/s 1.0e13*np.ones(Nr) #
        self.nus_au2_yr=self.nus*year_s/(au_m**2.0)

        
        #### adaptive timestep: each step is chosen so that Sigma_CO and Sigma_C change by at most ~dt_tol
        #### (relative) in the cells above dt_floor_frac of their peak, and never exceeds dt_max:
        #### dt_frac times the viscous timescale across the innermost (shortest) cell, which keeps the
        #### explicit viscous evolution and diffusion stable, and dt0 if given. Steps are also shortened
        #### to land exactly on the output epochs ts_out.
        self.dt_vis=self.dt_frac*self.grid.hs[0]**2./self.nus_au2_yr[0] # yr
        self.dt_max=self.dt_vis if (self.viscous or self.diffusion) else np.inf # no transport: no stability limit
        if self.dt0 is not None:
            self.dt_max=min(self.dt_max, self.dt0)
        self.dt=min(self.dt_init, self.dt_max) # current timestep, updated during the simulation

        #### CO input rate and fractional luminosity (functions of time: MdotCO_t and fir_t)
        self.fir_tf=self.fir # value at t=tf (constant if tcoll<0)
        if MdotCO is None: # calculate Mdot CO based on fir
            if self.tcoll<0.:
                print('fixed CO input rate based on constant fractional luminosity')
            else:
                print('varying CO input rate based on final fractional luminosity and tcoll given by the user')
            self.MdotCO_tf= self.fco* 1.2e-3 * self.rbelt**1.5 / self.widthc  * self.fir_tf**2. * self.Lstar * self.Mstar**(-0.5) # Mearth/ yr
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
        self.MdotCO=self.MdotCO_t(self.ts_sim)
        self.fir=self.fir_t(self.ts_sim)


        ##########################################
        ### Grid of CO photodissociation timescales calculated using photon counting (a la Cataldi et al. 2020)
        ##########################################

        dir_path = os.path.dirname(os.path.realpath(__file__))+'/photodissociation/'
        SCO_grid=np.loadtxt(dir_path+'Sigma_CO_Mearth_au2.txt')
        SC1_grid=np.loadtxt(dir_path+'Sigma_C1_Mearth_au2.txt')
        if self.mixed:
            tauCO_grid=np.loadtxt(dir_path+'tau_CO_yr_mixed.txt')
        else:
            tauCO_grid=np.loadtxt(dir_path+'tau_CO_yr_layered.txt')

        self.log10tau_interp=interpolate.RectBivariateSpline( np.log10(SC1_grid),np.log10(SCO_grid), np.log10(tauCO_grid)) # x and y must be swaped, i.e. (y,x) https://github.com/scipy/scipy/issues/3164
                
       
        
        self.verbose=verbose                           
        if self.verbose:
            print('Rmin = %1.1f au'%(self.grid.rmin))
            print('Rmax = %1.1f au'%(self.grid.rmax))
            print('Nr = %i'%(self.grid.Nr))
            print('adaptive timestep: maximum relative change per step = %1.1e, maximum timestep = %1.1e yr'%(self.dt_tol, self.dt_max))
            print('viscous timescale to cross one radial bin = %1.1f yr'%(self.grid.hs[0]**2./self.nus_au2_yr[0]))
            print('tvis = %1.1e yr'%self.tvis)
            print('Mdot CO at t=0 is %1.1e Mearth/yr'%(self.MdotCO_t(0.)))
            print('Mdot CO at t=tf is %1.1e Mearth/yr'%(self.MdotCO_t(self.tf)))

        #### initial condition
        self.Sigma0=np.zeros((2, Nr))
        self.Sigma0[:,:]=self.Sigma_floor*(self.grid.rs/self.rc)**(-1.)*np.exp(-(self.grid.rs/self.rc))


    ##############################################
    ################ METHODS ###################
    ##############################################


    #### function to advance one step
    def Sigma_next(self, Sigma_prev, MdotCO, fir):
    
        ###########################################
        ################ viscous evolution
        ###########################################
        if self.viscous:
            Sdot_vis, Sigma_vr_halfs=self.Sigma_dot_vis(Sigma_prev)
            Snext= Sigma_prev + self.dt*Sdot_vis # viscous evolution

        else:
            Snext=Sigma_prev*1.
        ###########################################
        ############### inner boundary condition
        ###########################################

        #if np.all(Snext[:,2])>0.0:
        #    Snext[:,0]=np.minimum(Snext[:,1]*(nus_au2_yr[1]/nus_au2_yr[0]), Snext[:,1]*(rs[0]/rs[1])**(np.log(Snext[:,2]/Snext[:,1])/np.log(rs[2]/rs[1])))
        #else: 
        Snext[:,0]=Snext[:,1]*(self.nus_au2_yr[1]/self.nus_au2_yr[0]) # constant Mdot
    
        ###########################################
        ############# Outer boundary condition (power law or constant mass)
        ###########################################

        Sigma_out_Mdot=Snext[:,-2]*(self.nus_au2_yr[-2]/self.nus_au2_yr[-1]) # constant Mdot
        if np.all(Snext[:,-3]>0.0): # minimum between power law and constant Mdot
            # the power law is only defined where the second-to-last cell has gas; where it is empty
            # both options give 0, so constant Mdot is used there (avoids log(0))
            has_gas=Snext[:,-2]>0.0
            p=np.zeros(Snext.shape[0])
            p[has_gas]=np.log(Snext[has_gas,-2]/Snext[has_gas,-3])/np.log(self.grid.rs[-2]/self.grid.rs[-3])
            Sigma_out_pl=Snext[:,-2]*(self.grid.rs[-1]/self.grid.rs[-2])**p
            Snext[:,-1]=np.where(has_gas, np.minimum(Sigma_out_Mdot, Sigma_out_pl), Sigma_out_Mdot)
        else:
            Snext[:,-1]=Sigma_out_Mdot

        ###########################################
        ################ diffusion evolution (this has to come after photodissociation and input rate, otherwise we get weird strong wiggles that diverge resulting in nans)
        ###########################################
        if self.diffusion:
            Snext=Snext+self.dt*self.Diffusion(Snext)

        ###########################################
        ############### CO mass input rate
        ###########################################
        Sdot_in=self.Sig_dot_p_Gauss(MdotCO)

        ###########################################
        ############## CO input + photodissociation
        ###########################################
        if self.photodissociation:
            # Solve dSigma_CO/dt = Sdot_in - Sigma_CO/tau exactly over dt, with tau at the mid-step state.
            # (An explicit update underestimates unshielded CO by a factor (1-dt/tau) and
            # creates mass when dt>tau.)
            Sigma_CO_start=Snext[0,:].copy()
            Sigma_C_start=Snext[1,:].copy()

            # predictor: tau including this step's input (as in the previous scheme)
            tphCO=tau_CO_matrix(Sigma_CO_start+self.dt*Sdot_in, Sigma_C_start, self.log10tau_interp, fion=self.fion)
            Sigma_CO_end, Sigma_CO_destroyed = self.CO_exact_step(Sigma_CO_start, Sdot_in, tphCO)

            # corrector: tau at the mid-step state
            Sigma_CO_mid=0.5*(Sigma_CO_start+Sigma_CO_end)
            Sigma_C_mid=Sigma_C_start+0.5*Sigma_CO_destroyed*muc1co
            tphCO=tau_CO_matrix(Sigma_CO_mid, Sigma_C_mid, self.log10tau_interp, fion=self.fion)
            Sigma_CO_end, Sigma_CO_destroyed = self.CO_exact_step(Sigma_CO_start, Sdot_in, tphCO)

            Snext[0,:]=Sigma_CO_end
            Snext[1,:]=Sigma_C_start+Sigma_CO_destroyed*muc1co
        else:
            Snext[0,:]=Snext[0,:]+self.dt*Sdot_in


        ###########################################
        ############## carbon capture
        ###########################################

        if self.carbon_capture:
            Snext[1,:]=Snext[1,:]-self.dt*Snext[1,:]*self.R_c_capture(fir)*self.pcapture

            if self.co_reformation:
                Snext[0,:]=Snext[0,:]+self.dt*Snext[1,:]*self.R_c_capture(fir)*self.pcapture*self.preform*28./12.

    
        Snext[Snext[:,:]<0.0]=0.0
        
        return Snext


    def CO_exact_step(self, Sigma_CO_start, Sdot_in, tphCO):
        """Exact solution of dSigma_CO/dt = Sdot_in - Sigma_CO/tphCO over self.dt (tphCO fixed).
        Returns Sigma_CO at the end of the step and the Sigma_CO destroyed during it."""
        f=-np.expm1(-self.dt/tphCO)   # 1 - exp(-dt/tau), accurate when dt/tau is tiny
        Sigma_CO_end=Sigma_CO_start*(1.-f)+Sdot_in*tphCO*f
        Sigma_CO_destroyed=Sigma_CO_start+self.dt*Sdot_in-Sigma_CO_end
        return Sigma_CO_end, Sigma_CO_destroyed


    def Sigma_dot_vis(self, Sigmas):
  
        ########## CALCULATE VR*Sigma=F1
        
        Sigma_tot=Sigmas[0,:]+Sigmas[1,:]*(1.+4./3.) # CO+C+O
        eps=np.ones((2,self.grid.Nr))*0.5
        mask_m=Sigma_tot>0.0
        eps[0,mask_m]=Sigmas[0,mask_m]/Sigma_tot[mask_m]
        eps[1,mask_m]=Sigmas[1,mask_m]/Sigma_tot[mask_m]
    

        G1s=Sigma_tot*self.nus_au2_yr*np.sqrt(self.grid.rs) # Nr
        Sigma_vr_halfs=-3.0*(G1s[1:]-G1s[:-1])/(self.grid.rs[1:]-self.grid.rs[:-1])/np.sqrt(self.grid.rhalfs[1:-1]) # Nr-1
        
        ############## CALCULATE dSIGMA/dT
        eps_halfs=np.zeros((2,self.grid.Nr-1))
        eps_halfs[:,:]=np.where(Sigma_vr_halfs[:]>0.0, eps[:,:-1], eps[:,1:])
    
        G2s=self.grid.rhalfs[1:-1]*Sigma_vr_halfs  # Nr-1
        G3s=G2s*eps_halfs    #  2x(Nr-1)
        Sdot=np.zeros((2,self.grid.Nr))
        Sdot[:,1:-1]=-(G3s[:,1:]-G3s[:,:-1])*2./(self.grid.rhalfs[2:-1]**2.-self.grid.rhalfs[1:-2]**2.) # Nr-2

        return Sdot, Sigma_vr_halfs


    def Diffusion(self,Sigmas):

        Sigma_tot=Sigmas[0,:]+Sigmas[1,:]*(28./12.) # CO+C+O
        eps=np.ones((2,self.grid.Nr))*0.5
        mask_m=Sigma_tot>0.
        eps[0,mask_m]=Sigmas[0,mask_m]/Sigma_tot[mask_m]
        eps[1,mask_m]=Sigmas[1,mask_m]/Sigma_tot[mask_m]

        # # geometric average
        eps_half=np.sqrt(eps[:,1:]*eps[:,:-1]) # Nr-1 at cell boundaries
        eps_dot=(eps_half[:,1:]-eps_half[:,:-1])/(self.grid.hs[1:-1]) # Nr-2 at cell centers

        F=self.grid.rs[1:-1]*self.nus_au2_yr[1:-1]*Sigma_tot[1:-1]*eps_dot # Nr-2
        
        Sdot_diff=np.zeros((2,self.grid.Nr))    
        Sdot_diff[:,1:-2]= (F[:,1:]-F[:,:-1])/(self.grid.rs[2:-1]-self.grid.rs[1:-2])/(self.grid.rs[1:-2]) # Nr-3
    
        return Sdot_diff

    def Sig_dot_p_Gauss(self, MdotCO):
        Sdot_comets=np.zeros(self.grid.Nr)

        # make Sdot proportional to Sigma_dust**2
        
        if np.ndim(self.width)==0: # symmetric radial profile

            mask_belt=((self.grid.rs<self.rbelt+self.width) & (self.grid.rs>self.rbelt-self.width))
            Sdot_comets[mask_belt]=np.exp( -0.5* 2* (self.grid.rs[mask_belt]-self.rbelt)**2.0 / (self.sig_belt**2.) ) # factor 2 inside exponential is to make Mdot prop to Sigma**2
        else: # asymmetric: [inner, outer] widths (checked in __init__)
            mask_belt=((self.grid.rs<self.rbelt+self.width[1]) & (self.grid.rs>self.rbelt-self.width[0]))
            mask_out=mask_belt & (self.grid.rs>self.rbelt)
            Sdot_comets[mask_belt]=np.exp( -0.5* 2* (self.grid.rs[mask_belt]-self.rbelt)**2.0 / (self.sig_belt[0]**2.) ) # factor 2 inside exponential is to make Mdot prop to Sigma**2
            Sdot_comets[mask_out]=np.exp( -0.5* 2* (self.grid.rs[mask_out]-self.rbelt)**2.0 / (self.sig_belt[1]**2.) ) # factor 2 inside exponential is to make Mdot prop to Sigma**2
        # make it also inversely proportional to the orbital period 
        Sdot_comets[mask_belt]=Sdot_comets[mask_belt]*self.grid.rs[mask_belt]**(-3./2.)
        Sdot_comets[mask_belt]=MdotCO*Sdot_comets[mask_belt]/(2.*np.pi*np.sum(Sdot_comets[mask_belt]*self.grid.rs[mask_belt]*self.grid.hs[mask_belt]))

        return Sdot_comets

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

    def max_rel_change(self, Sigma_old, Sigma_new):
        """Largest relative change of Sigma_CO or Sigma_C over a step, |dSigma|/max(Sigma_old, Sigma_new),
        among the cells above dt_floor_frac of each species' peak both before and after the step
        (gas appearing in an empty cell, e.g. at the start, would otherwise give a change of 1 for any dt)."""
        r=0.
        for k in range(Sigma_new.shape[0]):
            floor=max(self.dt_floor_frac*Sigma_new[k,:].max(), 1.0e-300)
            mask=(Sigma_new[k,:]>floor) & (Sigma_old[k,:]>floor)
            if np.any(mask):
                r=max(r, np.max(np.abs(Sigma_new[k,mask]-Sigma_old[k,mask])/np.maximum(Sigma_old[k,mask], Sigma_new[k,mask])))
        return r

    def viscous_evolution(self):
        ### function to evolve the disc until self.tf with an adaptive timestep:
        ### after each step dt is rescaled so that the surface densities change by ~dt_tol per step;
        ### a step that changes them by more than 2*dt_tol is repeated with a smaller dt.
        grow_max=1.5    # maximum growth factor of dt between steps
        shrink_min=0.2  # strongest reduction of dt after a rejected step

        self.ts=np.zeros(self.Nt2)
        self.Sigma_g=np.zeros((2,self.grid.Nr,self.Nt2))

        Sigma_temp=self.Sigma0*1.0
        t=0.
        j=0 # next output epoch
        dt=min(self.dt_init, self.dt_max)
        ts_steps=[0.]
        self.n_rejected=0

        pbar=tqdm(total=self.tf, unit='yr', unit_scale=True)
        while j<self.Nt2:
            # save the output epochs reached
            if self.ts_out[j]<=t*(1.+1.0e-12):
                self.Sigma_g[:,:,j]=Sigma_temp*1.
                self.ts[j]=t
                j+=1
                continue

            # shorten the step to land exactly on the next output epoch
            dt_step=min(dt, self.dt_max)
            to_output=self.ts_out[j]-t
            reaches_output=dt_step>=to_output
            if reaches_output:
                dt_step=to_output

            # mus follows the gas composition, but the viscosity (self.nus) deliberately stays fixed at its
            # initial value (set with mu0 in __init__). mus is kept up to date for possible future use.
            mask_m=np.sum(Sigma_temp, axis=0)>0.0
            self.mus[mask_m]=(Sigma_temp[0,mask_m]+Sigma_temp[1,mask_m]*(1.+16./12.))/(Sigma_temp[0,mask_m]/28.+Sigma_temp[1,mask_m]/6.) # Sigma+Oxigen/(N)

            self.dt=dt_step
            t_mid=t+0.5*dt_step # input rate and fractional luminosity at mid-step (second-order accurate)
            Sigma_new=self.Sigma_next(Sigma_temp, self.MdotCO_t(t_mid), self.fir_t(t_mid))
            r=self.max_rel_change(Sigma_temp, Sigma_new)

            if r>2.*self.dt_tol and dt_step>self.dt_min: # too large a change: repeat the step with a smaller dt
                dt=dt_step*max(shrink_min, self.dt_tol/r)
                self.n_rejected+=1
                continue

            Sigma_temp=Sigma_new
            t_new=self.ts_out[j] if reaches_output else t+dt_step
            pbar.update(t_new-t)
            t=t_new
            ts_steps.append(t)

            # next timestep (a step shortened to reach an output does not shrink the following one)
            dt_next=dt_step*(min(grow_max, self.dt_tol/r) if r>0. else grow_max)
            dt=max(dt_next, dt) if reaches_output else dt_next
        pbar.close()

        # CO input rate and fractional luminosity at every simulated step
        self.ts_sim=np.array(ts_steps)
        self.Nt=self.ts_sim.shape[0]
        self.MdotCO=self.MdotCO_t(self.ts_sim)
        self.fir=self.fir_t(self.ts_sim)
        print('simulation finished')
        # return Sigma_g, ts2


    def R_c_capture(self, fir):

        if np.ndim(self.sig_belt)==0: # symmetric belt
            sig_r=self.sig_belt
            sig_norm=self.sig_belt
        else: # asymmetric belt: inner sigma inside rbelt, outer sigma outside (as in Sig_dot_p_Gauss)
            sig_r=np.where(self.grid.rs>self.rbelt, self.sig_belt[1], self.sig_belt[0])
            sig_norm=np.mean(self.sig_belt) # normalisation of a two-sided Gaussian: same integral as a symmetric one
        return self.Omegas * self.grid.rs * fir / (sig_norm *np.sqrt(np.pi*2.)) * np.exp(-0.5 * (self.grid.rs-self.rbelt)**2./ (sig_r**2.)) # 1/yr

    def plot_panels(self, ts_plot=None, cmap='magma', rmax_mtot=None):

        vmin=0.1
        vmax=0.8
        # font size and style
        font= {'family':'Times New Roman', 'size': 10}
        rc('font', **font)

        if ts_plot is None:
            ts_plot=np.logspace(3, int(np.log10(self.tf)), int(np.log10(self.tf))-3+1)

        ### critical surface densities
        sigma_C1c=2*(1./sigma_c1)*m_c1/Mearth*au_cm**2.0 # mearth/au2
        sigma_COc=2*(1./sigma_co)*m_co/Mearth*au_cm**2.0 # mearth/au2


        fig=plt.figure(figsize=(12,3))

        ax1=fig.add_subplot(131)
        ax2=fig.add_subplot(132)
        ax3=fig.add_subplot(133)

        if rmax_mtot==None: rmax_mtot=self.grid.rmax 
        mask_mtot=self.grid.rs<=rmax_mtot
        MCOs=np.sum(self.Sigma_g[0,mask_mtot,:].T*self.grid.hs[mask_mtot]*self.grid.rs[mask_mtot]*2.0*np.pi, axis=1)
        MC1s=np.sum(self.Sigma_g[1,mask_mtot,:].T*self.grid.hs[mask_mtot]*self.grid.rs[mask_mtot]*2.0*np.pi, axis=1)

        #### plottingg surface densities
        for i, ti in enumerate(ts_plot):
            it=0
            ### find epoch in time grid
            for k in range(len(self.ts)):
                if self.ts[k]>=ti:
                    it=k
                    break

            cmap=plt.get_cmap(cmap)
            x=vmin+(vmax-vmin)*i*1./(len(ts_plot)-1)
            colori=cmap(x)

            time_str=sci_notation(ts_plot[i]/1.0e6, sig_fig=0)+' Myr'

            ax1.plot(self.grid.rs, self.Sigma_g[0,:,it], color=colori, label=time_str)
            ax2.plot(self.grid.rs, self.Sigma_g[1,:,it]*(1.0-self.fion), color=colori)

        ### draw critical surface densities
        ax1.axhline(sigma_COc, color='grey', ls='dashed')
        ax2.axhline(sigma_C1c, color='grey', ls='dashed')

        # maximum and minimum surface densities to plot
        ymax=max( np.max(self.Sigma_g[0,:,:]), np.max(self.Sigma_g[1,:,:]), sigma_C1c)*2.0
        ymin=min( self.Sigma_g[0,self.ibelt,it], sigma_COc)/100.0

        for axi in [ax1, ax2]:
            axi.set_xlim(1.0, 3.0e3)
            axi.set_ylim(ymin, ymax)
            axi.set_xscale('log')
            axi.set_yscale('log')
            axi.set_xlabel('Radius [au]')
        ax1.legend(frameon=True, loc=3)
        ax1.set_ylabel(r'CO Surface density [$M_{\oplus}$ au$^{-2}$]')
        ax2.set_ylabel(r'CI Surface density [$M_{\oplus}$ au$^{-2}$]')

        #### plotting masses

        ax3.plot(self.ts/1.0e6, MCOs, color='C0', label='CO')
        ax3.plot(self.ts/1.0e6, MC1s*(1.0-self.fion), color='C1', label='CI')

        MCO_st=self.MdotCO*tau_CO_unshielded # solution in quasy steady state if CO is unshielded. Note that self.dotCO is larger than self.ts because it does not skip any epochs. Its corresponding time array is self.ts_sim
        MC1_st=self.MdotCO*m_c1/m_co * (2.*self.rbelt / (3.*self.nus_au2_yr[0]*(1./self.grid.rs[0])))*(1.+2.*(rmax_mtot/self.rbelt)**0.5-1.0) # From integrating Metzeger equations
        ax3.plot(self.ts_sim/1.0e6, MCO_st, color='C0', ls='dashed')
        ax3.plot(self.ts_sim/1.0e6, MC1_st, color='C1', ls='dashed')
        ax3.set_ylabel(r'Gas mass [$M_{\oplus}$]')
        ax3.set_xlabel(r'Time [Myr]')
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.set_xlim(ts_plot[0]/1.0e6, ts_plot[-1]/1.0e6)
        ax3.set_ylim(1.0e-8, 1.0e6)
        ax3.legend(frameon=True, loc=2)
        fig.tight_layout()

        return fig



    
            
class radial_grid:
    """
    A class used to represent the radial grid of a simulation


    Attributes
    ----------
    rmin : float
        minimum radius in au
    rmax : float
        maximum radius
    Nr : int
        number of radial bins
    p : float
        power law index to define radial grid spacing.
    rhalfs : 1d numpy array
        array containing the Nr+1 edges of the radial bins
    hs : 1d numpy array
        array containing the Nr widths of the radial bins
    rs : 1d numpy array
        array containing the Nr centers of the radial bins

    """
    
    default_rmin=1.0   # au
    default_rmax=3.0e3 # au
    default_Nr=100
    default_p=0.5
    
    def __init__(self, rmin=None, rmax=None, Nr=None, p=None):
        self.rmin=rmin if rmin is not None else default_rmin
        self.rmax=rmax if rmax is not None else default_rmax
        self.Nr=Nr if Nr is not None else default_Nr
        self.p=p if p is not None else default_p


        u=np.linspace(self.rmin**p, self.rmax**p, self.Nr+1) # Nr+1
        self.rhalfs=u**(1./p) # Nr+1
        self.hs=self.rhalfs[1:]-self.rhalfs[:-1] # Nr
        self.rs=0.5*(self.rhalfs[1:] + self.rhalfs[:-1])



    
