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

Here φ_λ is the radiation field (`ISRF.dat`) and σ_d the photodissociation cross section from `CO_2019.txt`. The notebook also:
- gives the unshielded CO lifetime (122.5 yr, `tau_CO_unshielded` in `constants.py`);
- shows the shielding by carbon;
- compares the result with Visser et al. (2009);
- compares single-ray self-shielding with photon-counting column averages (Cataldi et al. 2020). Earlier versions of exogas used those column averages through the table `tau_CO_yr.txt`, which is no longer saved or used.

Inputs:
- `ISRF.dat`: the interstellar radiation field (photons s⁻¹ cm⁻² nm⁻¹ against wavelength in nm). It is in this folder.
- `CO_2019.txt`: CO cross sections for an excitation temperature of 100 K and a Doppler width of 1 km/s, made by `make_CO_2019.py`. It is too large for the repository (`.gitignore` keeps it out of git). It is made of:
  - **90–108 nm:** `12C16O_Tex100K_b1km.s-1.hdf5` (A. Heays, 2019-07-10; line model of Visser et al. 2009), all of the CO photodissociation in the ISRF.
  - **108–170 nm:** the C–X (0–0), B–X (1–0, 0–0) and A–X (0–0 to 13–0) bands as calculated rotational lines. They absorb without dissociating CO, so they shield only CI (C–X, below the 110.1 nm threshold), H₂O and OH. See "CO bands beyond 108 nm" below.
  - **below 90 nm:** `CO.txt`, from the [Leiden database for photodissociation and photoionisation](https://home.strw.leidenuniv.nl/~ewine/photo/) (Heays et al. 2017), last modified on 2017-03-01.

Until December 2026 `CO.txt` was used at all wavelengths. It has two problems:
- **No lines from J ≥ 10.** These levels hold ~6% of the molecules at 100 K. The other lines agree with the 2019 file. The unshielded lifetime was 130 yr instead of 122.5 yr, and the self-shielding factor differed by −9 to +14% for N_CO ≤ 3e20 cm⁻².
- **Low resolution beyond 108 nm** (~0.4–0.8 nm, an electron energy-loss spectrum), which turns the bands into a continuum. At 108–110.1 nm this shielded CI ionisation too much in the multi-species tables (f_C = 0.80 instead of 0.91 at N_CO = 1e17 cm⁻²).

**CO bands beyond 108 nm.** The lines in `CO_2019.txt` are part measured, part calculated (`make_CO_2019.py`):

| Ingredient | Source |
|---|---|
| Strength of each band (f) | measured: area under the smooth band in `CO.txt` (Chan et al. 1993, through the Leiden database) |
| Line positions | calculated from the measured constants of Huber & Herzberg (1979), ignoring perturbations of single levels |
| Share of f in each line | calculated: level populations at 100 K and rotational line-strength (Hönl–London) factors |
| Line shapes | calculated: Doppler width of 1 km/s and natural width |

The strengths are not calculated because that needs a quantum-chemistry model of the electronic states, which is less reliable than measurements (theoretical f of C–X 0–0 listed by Federman et al. 2001: 0.065–0.118). The low resolution of `CO.txt` spreads a band but keeps its area, and avoids the saturation of strong narrow lines that affects absorption measurements. Comparison with Federman et al. (2001):

| Band | f from `CO.txt` | Federman et al. (2001) |
|---|---|---|
| C–X (0–0) | 0.114 | 0.123 ± 0.016 |
| B–X (0–0) | 0.0070 | 0.0067 ± 0.0007 |
| B–X (1–0) | 0.00063 | 0.00080 ± 0.00012 |
| A–X (5–0) | 0.0147 | 0.0145 (their reference value) |

An 8% stronger C–X band would change the CI ionisation rate by at most 0.2% at N_CO = 1e20 cm⁻².

Blurred to a resolution of 0.058 eV, the lines reproduce the bands of `CO.txt`. The weak signal that `CO.txt` has between the bands (1e-20 to 5e-19 cm² at 116–123 nm) is left out: it is ragged, is also there at 157–165 nm, beyond the last allowed band, and cannot be a continuum, since CO cannot dissociate beyond 111.8 nm. If it came from weak lines, they would lower the H₂O and OH rates by another 1–2%.

Running the notebook overwrites `self-shielding.dat`. 

### `tau_CO_yr_*.txt` and `Sigma_*_Mearth_au2.txt`: `compute_tau_CO_matrix.py`

The script uses the vertical model (`exogas.vertical_simulation`, with Nz=300, zmax=10H and Ntheta=30) to compute the mass-weighted average photodissociation timescale of a column, τ = Σ_z ρ_CO / Σ_z R_ph, on a 50×50 grid of CO and CI surface densities, for the two vertical distributions above. Because R_ph comes from the vertical model, these tables inherit `self-shielding.dat`. Run it from this folder to overwrite the four files:

    python compute_tau_CO_matrix.py           # add --plot to see the tables

The tables were last regenerated in December 2026, after the vertical model started placing its rays at Gauss–Legendre points. They agree with tables made with 200 rays to 0.003%; the ones before (exogas commit `cc80936`, 30 equally spaced angles) had timescales up to 1.8% too long, at N_CI ~ 1e14 cm⁻². They were then made again with the 2019 CO cross sections, which changed the timescales by −14 to −2% (where below 1e7 yr). The unshielded timescale is 122.5 yr (130 yr before). The tables before those (November 2021, exogas commit `43cee6f`, which reproduces them to round-off) had all timescales 0.12% longer, and their CO grid was converted with the carbon mass (see below). Regenerating the tables changes radial results, so update the radial test references and snapshots at the same time (`python tests/make_reference.py`).

Both surface-density grids span column densities of 1e5–1e25 cm⁻², converted with the mass of a CO molecule (28 m_p) for CO and of a carbon atom (12 m_p) for CI. Until December 2026 both grids were converted with 12 m_p, so the CO grid then covered N_CO = (12/28) × (1e5–1e25) cm⁻². Those tables were still self-consistent, because τ was computed at exactly the surface densities in the grid file, so the change only moved the CO grid points.

## Shielding by H₂, H, C, H₂O and OH (in development, branch `vertical-hydrogen`)

### Cross sections: `cross_sections.py`

CO and H₂ are photodissociated, and CI photoionised, by photons between 91.2 and ~112 nm. There CO, H₂ and H (Lyman series) absorb in narrow, partly overlapping lines, and CI, H₂O and OH mostly in broad continua. Along a single ray, the shielding factor of process X (dissociation of CO, H₂, H₂O or OH, or ionisation of CI) is

f_X = ∫ φ_λ σ_d,X exp(−Σ_i N_i σ_i) dλ / ∫ φ_λ σ_d,X dλ

with σ_d,X the photodissociation (for C, photoionisation) cross section, and σ_i the photoabsorption cross sections of the six absorbers. (`self-shielding.dat` used σ_d in the exponent instead.) `cross_sections.py` reads the cross sections and the radiation field for the scripts below. Inputs, all from the Leiden database (Heays et al. 2017) except `ISRF.dat`:
- `CO_2019.txt` (see above);
- `H2.txt` (56 MB) and `H.txt` (178 MB, Lyman series lines and continuum): git-ignored, download them from the database's cross-section page. Neither the header of `H2.txt` nor Heays et al. (2017) states its H₂ level populations. Measured from the Lyman (0–0) line strengths, they are J = 0–4: 0.26, 0.44, 0.23, 0.06, 0.007, i.e. ~300 K within each spin species with ortho:para ≈ 1, and b ≈ 1 km/s. Its ISRF rate (5.7e-11 s⁻¹) matches the ortho:para = 3:1 value in their Table 4. Cold debris-disc H₂ (mostly J = 0, 1) would shield differently at N_H₂ ≳ 1e20 cm⁻²;
- `C.txt` (71 MB, git-ignored): photoionisation continuum below 110.1 nm and bound–bound lines. All CO-dissociating photons (λ ≤ 107.7 nm) and essentially all H₂-dissociating ones lie below the 110.1 nm CI threshold, where the Leiden CI cross section is nearly flat (1.64–1.78e-17 cm²), so CI alone shields CO and H₂ almost exactly as exp(−N_CI σ_eff) with σ_eff = 1.71e-17 (CO) and 1.69e-17 cm² (H₂). The 6% higher σ_eff makes the exponential of `vertical_simulation` (σ_CI = 1.6e-17 cm²) 11% too high at N_CI = 1e17 cm⁻² and 2.6 times too high at 1e18. (`C.txt` has points only at 110.107 and 110.120 nm across the threshold. The script makes the threshold sharp at 110.107 nm instead of interpolating linearly between them: the 0.013 nm ramp let weakly absorbed photons through, so the CI self-shielding levelled off at ~1e-6–1e-8 for N_CI ≥ 1e18 cm⁻².)
- `H2O.txt` and `OH.txt`;
- `ISRF.dat`.

The tables also hold `k0_CO`, `k0_H2`, `k0_H2O` and `k0_OH`, the unshielded photodissociation rates in the ISRF (s⁻¹): lifetimes of 122.5, 558, 41 and 74 yr. `k0_C`: unshielded CI photoionisation rate, 3.39e-10 s⁻¹ (93.5 yr). All but the CO one (see `CO_2019.txt`) match the ISRF rates tabulated by the Leiden database (`photo_rates.csv`) to the three digits given there. They are integrated on the union of each species' and the ISRF's wavelength grids, within the ISRF's range: `C.txt` has only three continuum points between 91.2 and 110.1 nm, so its own grid gave 96.2 yr. The vertical model uses this value (`t_ion` = 93.53 yr) since December 2026. Before, it used 100.4 yr, from `DebrisDiscs/Gas/Photoionization/calculate_unshielded_ionization.py`: the same ISRF with a constant σ_CI = 1.6e-17 cm² up to 110.2 nm. The change raises CII by 3.5% (CII ∝ √k_ion where CII supplies the electrons) and leaves CO and CI almost unchanged. The 7% difference is the cross section (the Leiden continuum rises from 1.64e-17 at 91.6 nm to 1.78e-17 cm² at 108–110 nm, where the ISRF is strongest).

Checks of the integrals (`CO_shielding_comparison.png`, in the style of Marino et al. 2022, Fig. 1):
- **Visser et al. (2009)** (`visser2009_CO_shielding/`, their CO shielding by CO and H₂ for b_CO = 0.3 and 3 km/s, Tex = 100 K; compared when the tables were made with `CO.txt`): f_CO agrees within ~10–40% (b_CO = 0.3 km/s) or ~10–90% (3 km/s) for N_H₂ ≤ 1e18 cm⁻². At N_H₂ = 1e20–1e21 our f_CO is higher by factors of ~1.5–8, and at 1e22 by up to ~25 for N_CO = 1e15–1e16 cm⁻² (within 30% for N_CO ≤ 1e12). Visser et al. assumed b_H₂ = 3 km/s and populated H₂ rotational levels (`Tex(CO,H2) = 100, 1000 K` in their headers), so more H₂ lines overlap CO bands. The excitation of the Leiden `H2.txt` is not stated in its header.
- **Heays et al. (2017) shielding functions** (Leiden database, CO photodissociation in the ISRF, shielding by each species alone): with `CO.txt`, CO self-shielding agrees within 1–5% from 1e13 to 1e24 cm⁻². With `CO_2019.txt` it is within 16% up to 1e21 cm⁻² and stronger above, where f_CO < 1e-5 and only the far wings of the lines matter. Shielding by H agrees within 1.3%. Shielding by H₂ agrees within 1.5% up to N_H₂ = 1e18 and 3% at 1e19 cm⁻²; above that ours is stronger (K lower by factors of 0.88, 0.81, 0.20 and 0.02 at 1e20, 1e21, 1e22 and 1e23). This is not their coarser wavelength grid (0.001 nm; recomputing ours on it changes it by < 7%), and Visser et al., with warm H₂ (Tex = 354 K, b = 3 km/s), agree with ours there, so it most likely reflects colder H₂ populations in their calculation.
- **Separable approximations do not work:** f_X(N_CO, N_H₂, 0) × f_X(0, 0, N_H) is wrong by up to a factor of 2.7 for CO and 70 for H₂, so the absorbers must be treated together.
- **Windows in H₂O:** `H2O.txt` has σ = 0 at several points between 106 and 114 nm. They let 0.06% of CO's and 0.8% of CI's photons through whatever the H₂O column, so if these zeros are artefacts of the measured spectrum, the shielding by large H₂O columns (≳1e19 cm⁻²) is underestimated.

### `fast_shielding.npz`: `compute_fast_shielding.py`

The tables `vertical_simulation_multispec` uses. They hold the integrals above in two forms, both averaged exactly over an isotropic radiation field from one side, ⟨f⟩ = ∫₀¹ f(N/μ) dμ:

- **CO and CI only** (the default species): f_X against (N_CO, N_CI), computed exactly without bins (`lnf_CO_C_X`, natural log; 16 and 32 points per decade), and its direction average (`lnfavg_CO_C_X`). Interpolation error < 1%.
- **Any mix of CO, H₂, H, CI, H₂O and OH:** 320 effective wavelengths per X, for X = CO, H₂, H₂O and OH photodissociation and CI ionisation, with weights `w_X` and cross sections `s_X` (320 × 6, in the order of `absorbers`), f_X = Σ_q w_q exp(−τ_q), τ_q = Σ_i N_i s_qi. This has the form of the exact integral, so it stays between 0 and 1 and decreases with every column. Each term averages over directions to the exponential integral E₂(τ_q).

`effective_wavelengths.ipynb` explains with plots how they are found.

The effective wavelengths are fitted to 60,000 random column sets (see the script's header) and tested on 10,000 others. Errors along single rays for f_X > 1e-5, all methods on the same test sets except PCA (narrower sets: N_CO, N_CI, N_H₂O and N_OH ≤ 1e19 cm⁻²):

| | CO median / 99% / worst | H₂ | CI |
|---|---|---|---|
| **320 effective wavelengths** | 0.07% / 2.5% / 9% | 0.08% / 2.1% / 7% | 0.04% / 0.7% / 3% |
| 192 | 0.16% / 4.5% / 16% | 0.09% / 3.1% / 10% | 0.05% / 1.2% / 7% |
| 96 | 0.5% / 7% / 20% | 0.5% / 7% / 21% | 0.2% / 4% / 19% |
| 8 wavelength bins with separate factors per continuum absorber (removed from exogas) | 0.2% / 40% / ×5 | 0.2% / 42% / ×30 | 0.2% / 49% / ×66 |
| neural network (6–128–128–3, tanh) | 3% / 34% / ×4 | 3% / 32% / ×4 | 3% / 39% / ×4 |
| PCA of the line-shielded spectrum, 64 components | 0.1% / 12% / 76% | 0.1% / 25% / ×8 | 0.02% / 8% / 17% |

**H₂O and OH.** Only 25–30% of their dissociation is by photons below 112 nm, so for all integrals the wavelength grid continues to 265 nm, where H₂O, OH, H Lyα and CI lines absorb. They remain exposed to photons behind much larger columns than CO does, so they are fitted to and tested on columns up to N_CI = 3e21, N_H₂O = 1e24 and N_OH = 1e22 cm⁻²: errors 0.04% / 0.7% / 5% (H₂O) and 0.03% / 0.9% / 2% (OH). One approximation: all H₂O goes to OH + H (the branch to O + H₂ or O + 2H is mentioned in the header of `H2O.txt`, but the file has no column for it).

CO shields H₂O and OH beyond 112 nm with its B–X (115 nm) and A–X (125–155 nm) bands, included since 22 December 2026 as narrow lines (see `CO_2019.txt`). They lower the rates by:

| N_CO (cm⁻²) | 1e17 | 1e18 | 1e19 | 1e20 | 1e21 |
|---|---|---|---|---|---|
| H₂O dissociation | 0.5% | 0.9% | 1.5% | 2.4% | 4.1% |
| OH dissociation | 0.7% | 1.1% | 1.7% | 2.7% | 4.9% |

With an H₂O (OH) column of 1e18 cm⁻² as well, the numbers are 1.5–3 times larger (3% at N_CO = 1e19, up to 9% at 1e21). In simulations with H₂O/CO = 1 the bands raise the H₂O column at 1 Myr by 2% for Ṁ_CO = 1e-6, 5% for 1e-5 and 17% for 1e-4 M⊕/yr (OH: 3–8%), lower O and H by up to 4%, and leave CO, CI and CII unchanged (< 0.2%). The H₂O and OH rates in these runs agree with exact integrals within 0.5%. Used as the smooth bands of `CO.txt`, they would block 45–60% at N_CO = 1e19 cm⁻².

The cross sections of H₂O and OH are mostly real continua, but not everywhere resolved: `OH.txt` represents its lines (~5% of the rate) as Gaussians 1 nm wide, which changes f_OH by at most ~5%, and `H2O.txt` is sampled every 0.05 nm at 114–123 nm (16% of the rate).

The rows other than 320 were measured before the change to `CO_2019.txt`.

PCA's components have both signs, so at strong shielding the result is a small difference of large terms. The neural network was trained for 1.5 minutes only; more training would help, but it needs more operations per ray than the effective wavelengths and has to learn the limits that they have built in.

**Effect on simulations** (measured with 192 effective wavelengths, and H₂O and OH unshielded). Against runs whose photorates were corrected to exact integrals (four 1 Myr cases, with and without H₂O and H₂), every column density after 1e3 yr is within 0.25% with these tables. Until December 2026 both vertical models used 10 equally spaced angles with the trapezoidal rule, which gave photorates up to ~7% too low in some cells. `vertical_simulation`, and the multi-species model when `Ntheta` is given, now use Gauss–Legendre points in √cos θ (`ray_directions` in `functions_misc.py`): with 10 of them the error is 0.06%. The timestep tolerance (`dt_tol` = 0.01) now dominates, with errors up to ~1%.

### `isotopologue_shielding.npz`: `compute_isotopologue_shielding.py`

Shielding of 12CO, 13CO and C18O, used by `vertical_simulation_multispec` when `species` includes `'13CO'` or `'C18O'`. The method is that of `fast_shielding.npz`: 320 effective wavelengths for each of the three, with 8 absorbers (12CO, 13CO, C18O, H₂, H, CI, H₂O and OH), so the isotopologues shield themselves and each other.

| | median / 99% / worst error, 10,000 random columns, f > 1e-5 | worst at interstellar ratios (77, 560) |
|---|---|---|
| 12CO | 0.12% / 3.4% / 19% | 0.4% |
| 13CO | 0.11% / 4.1% / 13% | 1.9% |
| C18O | 0.15% / 4.6% / 17% | 2.0% |

- **Cross sections:** 100 K, Doppler width 1 km/s, model of Visser et al. (2009), updated in 2019 (HDF5 files, not in this repository). The exact integrals agree with the shielding functions of Visser et al. (2009).
- **Same 12CO as the other tables:** `CO_2019.txt` uses the same 12C16O file, so tracking 13CO or C18O does not change the cross sections of 12CO. The 13CO and C18O unshielded rates are 1.002 and 0.925 times that of 12CO.
- **Effect on the other rates:** 13CO and C18O are added to the CO column in `fast_shielding.npz`. For interstellar ratios this is within 2% of exact integrals for CI, 3% for H₂ and, since CO's A–X bands were added, an estimated ~1% for H₂O and OH (the A–X lines of 13CO and C18O are shifted from those of 12CO, but are treated as if they overlapped).
- **Not included:** isotope exchange (13C⁺ + 12CO ⇌ 12C⁺ + 13CO), and other temperatures or line widths.

### `shielding_diagram.svg`

Which absorbers reduce which photo-rates. All six absorbers reduce all five rates (`fast_shielding.npz`). For H₂O and OH dissociation, 70–75% of which is by photons beyond 112 nm, the main absorbers are H₂O and OH themselves; the others matter mostly below 112 nm. O is not included: `O.txt` holds only its photoionisation continuum, which ends at 91.04 nm, below the radiation field, and not its resonance lines from the ³P ground term. The strongest at 91.2–112 nm are the multiplets at 97.17–97.39, 98.86–99.08, 102.58–102.82 and 103.92–104.17 nm (oscillator strengths up to 0.055), plus the 130.22–130.60 nm triplet outside it (NIST Atomic Spectra Database v5.12, Kramida et al. 2024, https://doi.org/10.18434/T4W30F; transition probabilities from Wiese, Fuhr & Deters 1996). They could shield CO and H₂ slightly where they overlap their bands; the 102.58 nm line coincides with H Lyβ.

### Figures: `make_figures.py`

`python make_figures.py` (about 10 seconds) draws the three figures below. `heays2017_CO_shielding.txt` (git-ignored) is the Leiden database's table of CO shielding functions in the ISRF; without it, the curves of Heays et al. are left out.

- **`cross_sections.png`:** the cross sections of CO, H₂, H, H₂O, OH, C and O from 50 to 300 nm, with the ISRF. CO beyond 108 nm is calculated lines. Where photoabsorption equals photoionisation (C below 110.1 nm, O everywhere), the photoionisation curve hides the photoabsorption one. `O.txt` (33 KB) holds only the O photoionisation continuum below 91.04 nm and is used only here; O's resonance lines with oscillator strengths above 0.005 are marked (NIST Atomic Spectra Database v5.12).
- **`shielding_overview.png`:** each of the five rates shielded by one absorber at a time, from the effective wavelengths of `fast_shielding.npz` (lines) and exact integrals (circles).
- **`CO_shielding_comparison.png`:** CO shielding by CO and H₂ (exact integrals) against Heays et al. (2017) and Visser et al. (2009).

## References

- Cataldi, G. et al. 2020, ApJ, 892, 99
- Chan, W. F., Cooper, G. & Brion, C. E. 1993, Chem. Phys., 170, 123
- Federman, S. R. et al. 2001, ApJS, 134, 133
- Heays, A. N., Bosman, A. D. & van Dishoeck, E. F. 2017, A&A, 602, A105
- Huber, K. P. & Herzberg, G. 1979, Constants of Diatomic Molecules (NIST Chemistry WebBook)
- Marino, S. et al. 2020, MNRAS, 492, 4409
- Visser, R., van Dishoeck, E. F. & Black, J. H. 2009, A&A, 503, 323
