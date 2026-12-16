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

## Shielding by H₂, H, C, H₂O and OH (in development, branch `vertical-hydrogen`)

### `line_shielding.npz`: `compute_line_shielding.py`

Not yet used by exogas. CO and H₂ are photodissociated, and CI photoionised, by photons between 91.2 and ~112 nm. There CO, H₂ and H (Lyman series) absorb in narrow, partly overlapping lines, and CI, H₂O and OH in broad continua. Along a single ray, the shielding factor of process X (X = CO, H₂ or C) is

f_X = ∫ φ_λ σ_d,X exp(−Σ_i N_i σ_i) dλ / ∫ φ_λ σ_d,X dλ

with σ_d,X the photodissociation cross section of CO or H₂, or the photoionisation cross section of C, and σ_i the photoabsorption cross sections of all six absorbers. (`self-shielding.dat` used σ_d in the exponent instead.) The line absorbers must be tabulated together, but a table in all six columns is impractical, so the continua are applied separately in each of 8 wavelength bins b (the "binned method"):

f_X = Σ_b F_X,b(N_CO, N_H₂, N_H) · g_C,X,b(N_CI) · g_H2O,X,b(N_H₂O) · g_OH,X,b(N_OH)

F_X,b is the share of X's unshielded rate that falls in bin b and survives the lines, and g_Y,X,b(N) = ⟨exp(−N σ_Y)⟩ is the continuum transmission of Y averaged over X's photons in that bin. This is exact if, within each bin, the transmission of each continuum is independent of the line transmission and of the other continua. The bin edges differ for each X and were chosen by `optimise_shielding_bins.py` (below). `shielding_factor()` in `compute_line_shielding.py` evaluates f_X from the file, which holds:
- `log10F_CO`, `log10F_H2`, `log10F_C`: log₁₀ F_X,b, of shape 8 × 113 × 105 × 79: the bins, then log₁₀ N_CO (10–24), log₁₀ N_H₂ (11–24) and log₁₀ N_H (12–25), with 8 points per decade (coarser for N_H < 1e16 cm⁻², where H shields by less than 0.4%). Floored at 10⁻³⁰ and stored as float16, which rounds by less than 0.2% for F > 1e-4 and keeps the file at 6.7 MB (56 MB as float32). Interpolating linearly in log F and log N is accurate to 4% or better wherever f > 1e-6. At the lowest grid columns every factor is > 0.9995.
- `log10f_CO`, `log10f_H2`, `log10f_C`: log₁₀ of the line shielding alone, Σ_b F_X,b, on the same grid.
- `bin_edges_CO`, `bin_edges_H2`, `bin_edges_C`: the bin edges (nm).
- `log10g_Y_X` for Y = C, H2O, OH and X = CO, H2, C: log₁₀ g_Y,X,b, of shape 8 × 201, against log₁₀ N_Y (`logN_cont`, 10–20 in steps of 0.05). `g_C,X` replaces the single exponential exp(−N_CI σ_CI) with σ_CI = 1.6e-17 cm² that exogas uses now. All CO-dissociating photons (λ ≤ 107.7 nm) and essentially all H₂-dissociating ones lie below the 110.1 nm CI threshold, where the Leiden CI cross section is nearly flat (1.64–1.78e-17 cm²), so CI alone shields CO and H₂ almost exactly as exp(−N_CI σ_eff) with σ_eff = 1.71e-17 (CO) and 1.69e-17 cm² (H₂). The 6% higher σ_eff makes exogas's exponential 11% too high at N_CI = 1e17 cm⁻² and 2.6 times too high at 1e18. (`C.txt` has points only at 110.107 and 110.120 nm across the threshold. The script makes the threshold sharp at 110.107 nm instead of interpolating linearly between them: the 0.013 nm ramp let weakly absorbed photons through, so the CI self-shielding levelled off at ~1e-6–1e-8 for N_CI ≥ 1e18 cm⁻².)
- `k0_CO`, `k0_H2`, `k0_H2O`, `k0_OH`: unshielded photodissociation rates in the ISRF (s⁻¹): lifetimes of 131, 558, 41 and 74 yr. `k0_C`: unshielded CI photoionisation rate, 3.39e-10 s⁻¹ (93.5 yr). All five rates match the ISRF rates tabulated by the Leiden database (`photo_rates.csv`) to the three digits given there. They are integrated on the union of each species' and the ISRF's wavelength grids, within the ISRF's range: `C.txt` has only three continuum points between 91.2 and 110.1 nm, so its own grid gave 96.2 yr. The vertical model uses this value (`t_ion` = 93.53 yr) since December 2026. Before, it used 100.4 yr, from `DebrisDiscs/Gas/Photoionization/calculate_unshielded_ionization.py`: the same ISRF with a constant σ_CI = 1.6e-17 cm² up to 110.2 nm. The change raises CII by 3.5% (CII ∝ √k_ion where CII supplies the electrons) and leaves CO and CI almost unchanged. The 7% difference is the cross section (the Leiden continuum rises from 1.64e-17 at 91.6 nm to 1.78e-17 cm² at 108–110 nm, where the ISRF is strongest).

Run `python compute_line_shielding.py` from this folder (about a minute). Inputs, all from the Leiden database (Heays et al. 2017) except `ISRF.dat`:
- `CO.txt` (see above);
- `H2.txt` (56 MB) and `H.txt` (178 MB, Lyman series lines and continuum): git-ignored, download them from the database's cross-section page. Neither the header of `H2.txt` nor Heays et al. (2017) states its H₂ level populations. Measured from the Lyman (0–0) line strengths, they are J = 0–4: 0.26, 0.44, 0.23, 0.06, 0.007, i.e. ~300 K within each spin species with ortho:para ≈ 1, and b ≈ 1 km/s. Its ISRF rate (5.7e-11 s⁻¹) matches the ortho:para = 3:1 value in their Table 4. Cold debris-disc H₂ (mostly J = 0, 1) would shield differently at N_H₂ ≳ 1e20 cm⁻²;
- `C.txt` (71 MB, git-ignored): photoionisation continuum below 110.1 nm and bound–bound lines;
- `H2O.txt` and `OH.txt`;
- `ISRF.dat`.

Checks made when the tables were computed (December 2026):
- **Visser et al. (2009)** (`visser2009_CO_shielding/`, their CO shielding by CO and H₂ for b_CO = 0.3 and 3 km/s, Tex = 100 K): f_CO agrees within ~10–40% (b_CO = 0.3 km/s) or ~10–90% (3 km/s) for N_H₂ ≤ 1e18 cm⁻². At N_H₂ = 1e20–1e21 our f_CO is higher by factors of ~1.5–8, and at 1e22 by up to ~25 for N_CO = 1e15–1e16 cm⁻² (within 30% for N_CO ≤ 1e12). Visser et al. assumed b_H₂ = 3 km/s and populated H₂ rotational levels (`Tex(CO,H2) = 100, 1000 K` in their headers), so more H₂ lines overlap CO bands. The excitation of the Leiden `H2.txt` is not stated in its header.
- **Heays et al. (2017) shielding functions** (Leiden database, CO photodissociation in the ISRF, shielding by each species alone): CO self-shielding agrees within 1–3% from 1e13 to 1e24 cm⁻², and shielding by H within 1%. Shielding by H₂ agrees within 1% up to N_H₂ = 1e19 cm⁻²; above that ours is stronger (K lower by factors of 0.88, 0.81, 0.19 and 0.01 at 1e20, 1e21, 1e22 and 1e23). This is not their coarser wavelength grid (0.001 nm; recomputing ours on it changes it by < 7%), and Visser et al., with warm H₂ (Tex = 354 K, b = 3 km/s), agree with ours there, so it most likely reflects colder H₂ populations in their calculation. `CO_shielding_comparison.png` shows these comparisons, in the style of Marino et al. (2022), Fig. 1.
- **Separable approximations do not work:** f_X(N_CO, N_H₂, 0) × f_X(0, 0, N_H) is wrong by up to a factor of 2.7 for CO and 70 for H₂, so the full 3D tables are needed.
- **Continuum absorbers:** the binned method was tested against exact integrals on 3,000 random column sets (N_CO 1e12–1e19, N_H₂ 1e14–3e22, N_H 1e14–1e22, N_CI, N_H₂O and N_OH 1e12–1e19 cm⁻², each continuum absorber left out in a quarter of the sets; sets with f_X > 1e-5), evaluated with `shielding_factor()` from the saved file, so including interpolation and float16 rounding. Errors |f/f_exact − 1|:

  | | median | 99% | worst |
  |---|---|---|---|
  | CO | 0.4% | 16% | 29% |
  | H₂ | 0.2% | 13% | 30% |
  | CI | 0.3% | 14% | 42% |

  The worst cases are at N_H₂O ≳ 1e18 cm⁻². Simpler methods fail there. With one bin (a product of separate factors, f_X × g_C,X × g_H2O,X × g_OH,X) the 99th percentile is a factor of 1.7–7 and the worst cases ×4–450: once the lines saturate, the photons that remain sit where H₂O's and OH's cross sections, which vary by ~100 across the band, may be low or high, which a factor averaged over all of X's photons cannot know. A single exponential exp(−N σ_eff), with σ_eff averaged over the photons the lines leave, fails by tens of orders of magnitude: at large N the transmission is dominated by the photons with the lowest σ. Bins with a mean cross section, exp(−N σ̄_b), stall at ~25% even with 0.02 nm bins, because H₂O's cross section has structure on finer scales. Eight equally spaced bins leave worst cases of ×2–21. H2O.txt has σ = 0 at several points near 106.3 nm, which let 0.2% of CO's photons through even at N_H₂O = 1e19 cm⁻²; three of CO's bins are there to resolve them, so if these zeros are artefacts of the measured spectrum, the large-N_H₂O shielding of CO is underestimated.

### `optimise_shielding_bins.py`

Chooses `BIN_EDGES` in `compute_line_shielding.py` (about 1.5 minutes): it computes exact shielding factors for 6,000 training and 3,000 test column sets, with the line-shielded weights summed in 0.02 nm micro-bins, so that the binned approximation for any choice of edges costs only a few array operations. For each target it adds bins one at a time where they reduce the error most, then moves each edge to its best position until none moves, minimising the rms of |log₁₀(f/f_exact)| over the training sets. A simulated annealing (Metropolis random walk on the edges) did not improve on this. It prints the edges and the errors on the test set for one bin, 8 equally spaced bins and 8 optimised bins. The edges sit where a continuum cross section changes strongly and the target still has photons: around CO's 106.3 nm band (H₂O's windows), at OH's dip at 95.5–99 nm and peak near 100 nm, and along H₂O's structure at 101.5–110 nm, where most of CI's photons are.

### `shielding_diagram.svg`

Which absorbers reduce which photo-rates. CO, H₂ and H enter through the 3D line tables, and C, H₂O and OH through continuum factors applied in each of the 8 wavelength bins. Both reduce the CO and H₂ dissociation rates and the CI ionisation rate. H₂O and OH dissociation are unshielded for now: the dashed lines mark their main absorbers, which are mostly at 112–190 nm, outside the tables' range. O is not included: `O.txt` holds only its photoionisation continuum, which ends at 91.04 nm, below the radiation field, and not its resonance lines from the ³P ground term. The strongest in the tables' range are the multiplets at 97.17–97.39, 98.86–99.08, 102.58–102.82 and 103.92–104.17 nm (oscillator strengths up to 0.055), plus the 130.22–130.60 nm triplet outside it (NIST Atomic Spectra Database v5.12, Kramida et al. 2024, https://doi.org/10.18434/T4W30F; transition probabilities from Wiese, Fuhr & Deters 1996). They could shield CO and H₂ slightly where they overlap their bands; the 102.58 nm line coincides with H Lyβ.

### `cross_sections.png`

The Leiden cross sections of CO, H₂, H, H₂O, OH, C and O (photoabsorption, photodissociation and photoionisation) from 50 to 300 nm (logarithmic axis), with the ISRF and the band of the shielding tables. Where photoabsorption equals photoionisation (C below 110.1 nm, O everywhere), the photoionisation curve hides the photoabsorption one. `O.txt` (33 KB) holds only the O photoionisation continuum below 91.04 nm, with no bound-bound lines; the figure marks O's resonance lines with oscillator strengths above 0.005 (NIST Atomic Spectra Database v5.12). It is used only for this figure. `line_shielding_overview.png` shows the line tables (top row; CO shielding by H₂ compared with Visser et al. 2009) and the shielding of CO, H₂ and CI by CI, H₂O and OH through the binned method, with and without line shielding, against exact integrals and the product method (bottom row). `CO_shielding_comparison.png` compares the CO shielding with Heays et al. and Visser et al.

## References

- Cataldi, G. et al. 2020, ApJ, 892, 99
- Heays, A. N., Bosman, A. D. & van Dishoeck, E. F. 2017, A&A, 602, A105
- Marino, S. et al. 2020, MNRAS, 492, 4409
- Visser, R., van Dishoeck, E. F. & Black, J. H. 2009, A&A, 503, 323
