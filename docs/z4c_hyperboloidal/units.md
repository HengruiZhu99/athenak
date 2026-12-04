# Units of the hyperboloidal solver

`src/z4c_hyperboloidal/units.hpp` fixes the convention. The compact coordinates `x^i` are
dimensionless and scri is at `|x| = 1`. Everything else is in units of the reference mass
`units::mass` (M0). The default is **M0 = 1**. The reference slice approaches a hyperboloid of
curvature radius `units::length = 3*M0` (L below), so K -> -3/L = -1/M0 at scri.

Before this change the code had L = 1 written into its formulas (M0 = 1/3). Building with
`-DZ4C_HYPERBOLOIDAL_LEGACY_UNITS` restores exactly that: L == 1.0 and every factor is the
identity.

## Length weights

A quantity Q has weight w if `Q[M0=1] = L^w * Q[legacy]` with L = 3. A formula is correct in
both conventions when every term of a sum has the same weight; a bare numerical constant that
stands for a dimensionful quantity must carry `L^w` (or `units::mass^w`).

| quantity | w |
|---|---|
| coordinate time t, time step dt, any time scale tau | +1 |
| compact coordinates x^i, r, grid spacing, d/dx | 0 |
| d/dt, any rate, damping coefficient eta, kappa1, eta_D, penalty rates, KO strength | -1 |
| Omega and its x-derivatives; plateau value | -1 |
| rescaled lapse alpha (= Omega alpha_phys) | -1 |
| shift beta^i | -1 |
| K, Khat = P = K - 2 Theta, Theta | -1 |
| nu_Omega = -beta.dOmega/alpha (`OmegaJet::normal`) | -1 |
| chi (= chi_Z4c/Omega^2), conformal metric, A_ij (= Atilde/Omega), Lambda^i, D^i, Z_i | 0 |
| B_i (telegrapher covector, as stored) | +1 |
| mass M, areal radius R, isotropic radius rho, ADM/Bondi energy | +1 |
| angular momentum | +2 |
| map scale k in x = k X ("isotropic_scale") | -1 |
| inner shift coefficient k^2 ("inner_gamma"), chi guard k^2 1e-5 | -2 |
| F = alpha^2 + 4 L Omega^2 alpha, mu = 1.5 chi F, squared coordinate speeds | -2 |
| physical-frame Hamiltonian and momentum constraints | -2 |
| time derivative (RHS) of a field of weight w | w - 1 |
| pole numerator S_U (RHS = R_U + S_U/Omega) of a field of weight w | w - 2 |
| Bondi news | 0 |
| strain h at scri (R h), memory | +1 |

## Reference values (legacy value -> general)

| legacy | general |
|---|---|
| Omega = (1-r^2)/2 near scri, dOmega = -x, Hessian -1 | (1-r^2)/(2L), -x/L, -1/L |
| reference lapse A = (1+r^2)/2; lapse 1 at scri | (1+r^2)/(2L); 1/L |
| reference shift -x; stored `beta + x` | -x/L; `beta + x/L` |
| asymptotic K = -3; stored `P + 3` | -3/L; `P + 3/L` |
| mass 1/3 (also hidden as `2/(3*R)`, `1/(3*R)`, `k/6`) | `units::mass` |
| chi Q = 1 at scri (dimensionless) | unchanged |
| limit of S/Omega at scri: -dS/dr | -L dS/dr |
| shear condition A_ij = [chi DD Omega]^TF | A_ij = L [chi DD Omega]^TF |

Stored field offsets (slots of `Fields`): 13 holds `P + 3/L`, 18 holds `alpha - (1+r^2)/(2L)`,
22..24 hold `beta^i + x^i/L`.

## Runtime parameters

Dimensionful runtime parameters and `<time>` entries (tlim, dt, output intervals) are in units
of M0. Parameters written as multiples of M (names ending in `_M`) and dimensionless ones are
unchanged. `outer_lapse_damping` stays a dimensionless multiple of 1/L.

## Decks

`<time>` entries, output intervals, puncture masses and horizon tolerances in a deck are in the
units of the build. A deck may declare `<z4c_hyperboloidal> reference_mass`; the solver refuses
a deck whose value differs from its own. The decks under `inputs/` and `tst/` declare
`reference_mass = 1`. `tst/z4c_hyperboloidal/unit_scaling/to_m0.py` converts a legacy deck.

## Files

Checkpoints carry the convention in their signature; a checkpoint of the other convention is
rejected. Binary initial-data files written before the tag existed (`HYPERBOL_BINARY_V1`) are in
the legacy convention; an M0 = 1 build rescales them on import (slots 13, 14, 18, 22..24 by 1/3,
slots 19..21 by 3) and says so in the log. New files are tagged (`HYPERBOL_BINARY_V2 <tag>`).

## Verification

See `tst/z4c_hyperboloidal/unit_scaling/README.md`.
