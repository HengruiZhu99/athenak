# Unit-convention regression

The solver is written for a general reference mass (`src/z4c_hyperboloidal/units.hpp`,
`docs/z4c_hyperboloidal/units.md`). Two checks establish that the conversion from the earlier
hard-coded convention (M0 = 1/3, curvature radius 1) changed nothing but the units.

1. **Legacy identity.** Build with `-DZ4C_HYPERBOLOIDAL_LEGACY_UNITS=ON` and run a legacy deck.
   The output must equal that of the code before the conversion (commit 2713076c7).
2. **Scaling.** Build without the option (M0 = 1), convert the deck with `to_m0.py`, run, and
   compare with the legacy-units run: every history column must equal the legacy column times
   `3^w` for one integer weight `w`.

`compare.py BASE NEW [tol]` does the comparison for all `*.hst` and `*.txt` histories of two run
directories; it finds `w` per column and reports the largest relative deviation over rows that
carry signal.

A stationary single hole is too quiet for check 2: away from the puncture the residuals are at
round-off and do not scale. `single_hole_perturbed_legacy.athinput` therefore sets
`<z4c_hyperboloidal> test_perturbation = 1e-4`, which adds a smooth perturbation carrying the
length weight of each field to the initial state (regression aid only; it violates the
constraints). The deck is a reduced single-hole problem (no static refinement, single-rate RK4,
four steps) that runs on a workstation:

    mpirun -np 8 <legacy build>/src/athena -i single_hole_perturbed_legacy.athinput   # in run A
    python3 to_m0.py single_hole_perturbed_legacy.athinput m0.athinput
    mpirun -np 8 <M0=1 build>/src/athena -i m0.athinput                              # in run B
    python3 compare.py A B 1e-6

`aurora_regress.pbs` runs both checks on Aurora for the production single-hole and binary N12
decks (multirate integrator, adaptive mesh, initial data imported from legacy files).
Results are recorded in `docs/z4c_hyperboloidal/evidence/m0-units-20261204/` (workstation checks only so far;
the Aurora job has not been run).
