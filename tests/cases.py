"""Simulation set-ups shared by the tests and by make_reference.py.

Changing anything here invalidates the stored data in tests/data: rerun
`python tests/make_reference.py` afterwards.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Accuracy cases: full 10 Myr radial runs compared against a fine-timestep
# reference made with REFERENCE_DT. They cover unshielded-to-shielded CO,
# low and high input rates, and two viscosities.
# ---------------------------------------------------------------------------
TS_OUT = np.logspace(3., 7., 25)  # yr
REFERENCE_DT = 6.0                # yr, dt0 used to build the references

RADIAL_BASE = dict(Mstar=2.0, Lstar=16., rbelt=100., width=50., fco=0.1,
                   fion=0., tcoll=-1., mixed=False, diffusion=True)

ACCURACY_CASES = {
    # CO starts unshielded and becomes shielded by carbon after ~Myr
    'Mdot1e-7_alpha1e-2': dict(MdotCO=1e-7, alpha=1e-2),
    # increasingly shielded regimes
    'Mdot1e-5_alpha1e-2': dict(MdotCO=1e-5, alpha=1e-2),
    'Mdot1e-3_alpha1e-2': dict(MdotCO=1e-3, alpha=1e-2),
    'Mdot1e-4_alpha1e-3': dict(MdotCO=1e-4, alpha=1e-3),
    # low viscosity: the stability limit allows ~1e5 yr steps, so the adaptive step alone must keep
    # the carbon build-up accurate (it failed with fixed steps at the stability limit)
    'Mdot1e-4_alpha1e-4': dict(MdotCO=1e-4, alpha=1e-4),
}


def accuracy_kwargs(name, **overrides):
    kw = dict(RADIAL_BASE, ts_out=TS_OUT, **ACCURACY_CASES[name])
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# Regression snapshots: short runs with default numerics whose output is
# stored and must be reproduced (to round-off) by refactors and speed-ups.
# ---------------------------------------------------------------------------
SNAPSHOT_RADIAL = dict(RADIAL_BASE, MdotCO=1e-5, alpha=1e-2,
                       ts_out=np.linspace(0., 2.0e5, 6))

SNAPSHOT_VERTICAL = dict(ts_out=np.linspace(0., 1.0e5, 5), Mstar=1.5,
                         Lstar=10., rbelt=100., width=50., alphar=1e-5,
                         alphav=1e-5, MdotCO=1e-7, Nz=25, zmax_to_H=5.,
                         diffusion=True, photodissociation=True,
                         ionization=True, Ntheta=10)
