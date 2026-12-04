# Change of unit convention to M0 = 1 (2026-12-04)

The solver was written with the reference mass fixed at M0 = 1/3 (curvature radius of the
asymptotic hyperboloid equal to 1). It now carries the reference mass explicitly
(`src/z4c_hyperboloidal/units.hpp`, `docs/z4c_hyperboloidal/units.md`) and defaults to M0 = 1.
`-DZ4C_HYPERBOLOIDAL_LEGACY_UNITS=ON` restores M0 = 1/3. Compact coordinates are unchanged.

## Shown (workstation, CPU, 12 ranks)

Reduced single-hole problem: no static refinement, single-rate RK4, four steps, histories every
step. Comparison by `tst/z4c_hyperboloidal/unit_scaling/compare.py`; numbers are the largest
relative deviation over columns that carry signal.

| check | result | file |
|---|---|---|
| Legacy-units build of the converted kernels against the code before the conversion (2713076c7), unperturbed | identical in most columns, worst 7.7e-13 | `local-identity-unperturbed.txt` |
| Effect of the later rewrite of the reference jets (below), legacy units, perturbation 1e-4 | bulk constraints 5.5e-11, scri shells and defects 7e-11 to 2e-9 | `local-reference-jet-change.txt` |
| M0 = 1 against legacy units after rescaling each column by 3^w, perturbation 1e-4 | bulk 6.3e-9, scri 7e-8 to 1.5e-6 | `local-scaling.txt` |
| same, perturbation 1e-2 | bulk 6.0e-11, scri 7e-10 to 1.5e-8 | `local-scaling-amp1e-2.txt` |

The deviation in the scaling check falls by 100 when the perturbation grows by 100: it is an
absolute difference of order 1e-10, the round-off of the finite-difference reference jets (which
differs between conventions because 1/3 is not a binary fraction), not an error in a weight.
Columns reported as failures in the files have magnitudes below 1e-11 (round-off) and do not
scale; the horizon time column fails only through its six-digit print format.
Horizon mass 0.99998 (M0 = 1) against 0.33333; area ratio 9.000.

Unit tests (`ctest`): 11 of 12 pass in both conventions. `hyperboloidal_reference_accuracy`
fails in both and failed before the conversion (geometry residual of the reference 7e-8 against
a tolerance of 1e-9, since f34a06e41).

The deck guard works: a deck with `<z4c_hyperboloidal> reference_mass` different from the
build's reference mass is refused in either direction.

## Reference jets

`SphericalReference3D::Radial` used to remove the stored offsets of lapse, trace and shift and
`At` restored them. With M0 = 1 the offsets are not exactly representable and the
finite-difference Hessian amplified the lost bit to 2e-8 in the reference rates of D^i. The
radial function now works with the lapse and trace themselves and with beta^r/r, which is exactly
constant on the CMC plateau; the gauge residual of the reference is 3.8e-11 (M0 = 1) and
3.9e-11 (legacy). Consequently the legacy-units build is no longer bit-identical to 2713076c7;
the difference is the second row of the table.

## Not shown

- No GPU run, no multirate integrator, no adaptive mesh, no binary, no import of legacy
  initial data (`HYPERBOL_BINARY_V1` rescaling), no restart. The Aurora job for these
  (`tst/z4c_hyperboloidal/unit_scaling/aurora_regress.pbs`: production single-hole and binary
  N12 decks, old executable, legacy-units build and M0 = 1 build) was prepared but not run.
- Four steps only. Nothing is claimed about long evolutions in the new convention.
- The Python drivers and the oracle programs under `tst/z4c_hyperboloidal/` that are not part
  of the CMake test list were not converted and not run. Several pass legacy times or compare
  against legacy constants; they must be checked before use with the converted decks.
- `ReferenceGauge` and the fast-flow parameter `flow_alpha_beta_const` (assumed weight -2) are
  untested. External writers of `.hbi` initial data still produce V1 (legacy) files, which are
  rescaled on import.
- Decks under `docs/z4c_hyperboloidal/evidence/` are records of past runs and remain in legacy
  units. Production runs and checkpoints remain on the old executable; checkpoints of the other
  convention are refused.
