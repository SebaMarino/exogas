# exogas tests

```bash
pip install pytest
pytest                      # everything, ~1 min
pytest -m "not slow"        # skip the 10 Myr accuracy runs, ~50 s
```

| File | What it checks | Fails when |
|---|---|---|
| `test_physics.py` | CO input normalisation, mass budget (CO + C/μ = Ṁt), unshielded CO equilibrium M_CO = Ṁτ(1−e^(−t/τ)), finite and non-negative output | conservation or an analytic limit breaks |
| `test_vertical.py` | vertical runs: mass budget with diffusion and ionisation (including gas at the top boundary) and with a decaying input rate, unshielded CO equilibrium, outputs exactly at `ts_out`, `plot_panels` | conservation, an analytic limit or plotting breaks |
| `test_vertical_multispec.py` | multi-species vertical runs: conservation of C, O and H atoms, analytic limits, the exact reformation and capture steps, agreement with `vertical_simulation`; the shielding tables against exact integrals (`data/reference_shielding.npz`, made by `compute_fast_shielding.py --test-reference`, and `data/reference_isotopologue_shielding.npz`, made by `compute_isotopologue_shielding.py`) | conservation, an analytic limit or the shielding precision breaks |
| `test_accuracy.py` (`slow`) | five 10 Myr radial runs (alpha from 1e-2 to 1e-4) at default numerics against fine-timestep (dt ≤ 6 yr) references: total CO and C mass within 5%, Σ(r) within 10% where Σ > 10% of the peak, 3% where Σ > 50% ; five 1 Myr vertical runs (unshielded to shielded, fast mixing, low top boundary, decaying input) against references with a 100× tighter step tolerance: CO, CI and CII columns within 3%, ρ(z) within 6% where ρ > 10% of the peak | the answer changes beyond tolerance |
| `test_regression.py` (`regression`) | short radial and vertical runs reproduce stored output to 1e-8 | **any** change in the results |

Runtime and deprecation warnings raised inside exogas (e.g. `log(0)`, overflow, deprecated NumPy calls) are turned into errors (see `[tool:pytest]` in `setup.cfg`), so they fail the suite instead of scrolling past.

## What to run after a change

- **Refactor or speed-up that must not change the physics** (vectorising, Numba, a compiled core): everything must pass, including `test_regression.py`.
- **Intentional change to physics or numerics** (timestep control, implicit solver): `test_physics.py` and `test_accuracy.py` must pass. `test_regression.py` is expected to fail; once you're happy, regenerate the snapshots with `python tests/make_reference.py --snapshots` and commit them.

## Known issues

Mark a test for a known bug with `@pytest.mark.xfail(strict=True, reason=...)`: the suite still passes, and because the marker is *strict*, the test turns into a failure (XPASS) once the bug is fixed, which is the cue to delete the marker.

## Reference data

`tests/data/*.npz` is made by `tests/make_reference.py` (the cases are in `tests/cases.py`). Regenerate the accuracy references (`--references`, a few minutes) only if `cases.py` changes, or once a more accurate scheme can make a better reference. The current ones come from the adaptive scheme capped at dt0 = 6 yr (in practice fixed 6 yr steps after the first few hundred years). The photodissociation scheme was first checked against references from the previous explicit scheme, and the adaptive controller against fixed-step references.
