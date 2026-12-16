# Photodissociation tables

This folder holds the tables exogas uses to compute CO photodissociation rates, and the code that made them. Each table starts with a header (lines beginning with `#`) describing its contents. `np.loadtxt` skips those lines.

## Tables used by exogas

| File | Used by | Contents |
|---|---|---|
| `self-shielding.dat` | `vertical_simulation` | CO self-shielding factor along a single ray. Row 0 is the CO column density N_CO (cm⁻², 100 values from 1e10 to 1e24) and row 1 is the factor f(N_CO), which falls from 1 (unshielded) towards 0. The vertical model interpolates it in log–log space along rays from above and below each cell, and multiplies it by the CI shielding exp(−N_CI σ_CI). |
| `tau_CO_yr_layered.txt` | `radial_simulation` (default, `mixed=False`) | Average CO photodissociation timescale (yr) of a vertical column, for CO in a thin midplane layer (scale height H/3) and CI in thin layers at ±5H. It is a 50×50 matrix: row j is the CI surface density `Sigma_C1_Mearth_au2.txt[j]` and column i is the CO surface density `Sigma_CO_Mearth_au2.txt[i]`. |
| `tau_CO_yr_mixed.txt` | `radial_simulation` (`mixed=True`) | The same, for CO and CI well mixed vertically (both Gaussian with scale height H). |
| `Sigma_CO_Mearth_au2.txt`, `Sigma_C1_Mearth_au2.txt` | `radial_simulation` | The CO and CI surface-density grids (M⊕ au⁻², 50 values each) of the two timescale tables. The radial model interpolates log τ on these grids (`RectBivariateSpline`, in `functions_misc.tau_CO_matrix`), and outside the grid it uses the value at the nearest edge. |

## How they were made

### `self-shielding.dat`: `photon_counting.ipynb`

The notebook integrates the CO photodissociation cross section, weighted by the interstellar radiation field, over wavelength:

f(N_CO) = ∫ φ_λ σ_d exp(−N_CO σ_d) dλ / ∫ φ_λ σ_d dλ

Here φ_λ is the radiation field (`ISRF.dat`) and σ_d the photodissociation cross section from `CO.txt`. The notebook also:
- gives the unshielded CO lifetime (130.6 yr);
- shows the shielding by carbon;
- compares the result with Visser et al. (2009);
- compares single-ray self-shielding with photon-counting column averages (Cataldi et al. 2020). Earlier versions of exogas used those column averages through the table `tau_CO_yr.txt`, which is no longer saved or used.

Inputs:
- `ISRF.dat`: the interstellar radiation field (photons s⁻¹ cm⁻² nm⁻¹ against wavelength in nm). It is in this folder.
- `CO.txt`: CO cross sections from the [Leiden database for photodissociation and photoionisation](https://home.strw.leidenuniv.nl/~ewine/photo/) (Heays et al. 2017), for an excitation temperature of 100 K and a Doppler width of 1 km/s. At 56 MB it is not in the repository. Download the CO cross sections at that resolution from the database into this folder as `CO.txt`, where `.gitignore` keeps it out of git. The file used for the shipped table was last modified by A. Heays on 2017-03-01, and has columns wavelength (nm), photoabsorption, photodissociation and photoionisation cross sections (cm²).

Running the notebook overwrites `self-shielding.dat`. With the 2017 cross sections it reproduces the shipped table to round-off (2e-16).

### `tau_CO_yr_*.txt` and `Sigma_*_Mearth_au2.txt`: `compute_tau_CO_matrix.py`

The script uses the vertical model (`exogas.vertical_simulation`, with Nz=300, zmax=10H and Ntheta=30) to compute the mass-weighted average photodissociation timescale of a column, τ = Σ_z ρ_CO / Σ_z R_ph, on a 50×50 grid of CO and CI surface densities, for the two vertical distributions above. Because R_ph comes from the vertical model, these tables inherit `self-shielding.dat`. Run it from this folder to overwrite the four files:

    python compute_tau_CO_matrix.py           # add --plot to see the tables

The tables were last regenerated in December 2026, with the vertical model after it was changed to normalise its angle integral so that an unshielded cell gets exactly the unshielded rate. The unshielded timescale is now exactly 130 yr. The previous tables (November 2021, exogas commit `43cee6f`, which reproduces them to round-off) had all timescales 0.12% longer, and their CO grid was converted with the carbon mass (see below). Regenerating the tables changes radial results, so update the radial test references and snapshots at the same time (`python tests/make_reference.py`).

Both surface-density grids span column densities of 1e5–1e25 cm⁻², converted with the mass of a CO molecule (28 m_p) for CO and of a carbon atom (12 m_p) for CI. Until December 2026 both grids were converted with 12 m_p, so the CO grid then covered N_CO = (12/28) × (1e5–1e25) cm⁻². Those tables were still self-consistent, because τ was computed at exactly the surface densities in the grid file, so the change only moved the CO grid points.

## References

- Cataldi, G. et al. 2020, ApJ, 892, 99
- Heays, A. N., Bosman, A. D. & van Dishoeck, E. F. 2017, A&A, 602, A105
- Marino, S. et al. 2020, MNRAS, 492, 4409
- Visser, R., van Dishoeck, E. F. & Black, J. H. 2009, A&A, 503, 323
