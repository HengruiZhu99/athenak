# Angular-momentum state for the axisymmetric Boltzmann transport

Status: design, revised after independent verification (branch `science/photon-jcons`), 2026-12-01.
Verification reports, scripts and measured orders: `docs/design/jcons_verification/`.

## Goal

Evolve a state whose sum over the mesh and the momentum bins is the photon angular momentum about the
symmetry axis, so that this angular momentum is conserved to round-off: it can change only through
fluxes across the outer boundary, and those fluxes are tallied exactly. The option has to cost no more
per step than the present energy state, and it must leave every other part of the scheme (maps, caps,
refinement, ghosts, moments, coupling) as it is.

Input: `boltzmann/conserved = energy | angular_momentum` (default `energy`, which is the present scheme
bit for bit).

## 1. Continuum

Notation follows `geometry.hpp`. The reverse Cholesky frame orders the legs (rho, z, phi) and builds them
phi first, so the third leg is e_(2) = xi/|xi| exactly, with xi = d/dphi the Killing vector and
|xi| = co[2][2] = sqrt(g_phiphi) = |rho| sqrt(g_yy). A photon of Eulerian energy eps and frame direction
n = (s cos psi, s sin psi, mu), s = sqrt(1 - mu^2), has

    p_phi = p_i xi^i = eps n_i xi^i = eps mu |xi| .                                         (1.1)

(p_i = eps n_i holds for any shift: p_i = beta_i p^t + gamma_ij p^j with p^t = eps/alpha and
p^j = eps (n^j - beta^j/alpha).) Axisymmetry gives dp_phi/dlambda = 0 along every null geodesic.
`Characteristics` reproduces this algebraically: force[2] = 0 and the frame matrices are upper triangular,
so dn[2] = -mu (q + Gamma) with q = dln(eps)/dt and Gamma = dln|xi|/dt along the ray, built from the same
discrete metric gradients; hence d(eps mu |xi|)/dt = 0 holds identically for the discrete rates, and
mu_dot = 0 at mu = 0, so sign(mu) = sign(p_phi) never changes.

Let N = sqrt(gamma) eps^2 f be the phase-space density per (x, eps, Omega) in the coordinates
(rho, z, xi, eta) of the adaptive maps, Jacobians included. Liouville's theorem in these coordinates is

    d_t N + d_i(xdot^i N) + d_a(ndot^a N) + d_eps(epsdot N) = 0 ,   epsdot = q eps,      (1.2)

with xdot^i, ndot^a independent of eps (null rays). The present state is the energy moment
e = int eps N deps (gray, energy-integrated). Multiplying (1.2) by eps and integrating gives the present
equation

    d_t e + d_i(xdot^i e) + d_a(ndot^a e) = q e .                                           (1.3)

Multiplying (1.2) instead by p_phi = eps |mu| |xi| (the absolute value makes the weight positive in both
hemispheres; sign(mu) is constant along rays, so |mu| = sign(mu) mu is as good a weight as mu) gives

    d_t(p_phi N) + d_i(xdot^i p_phi N) + d_a(ndot^a p_phi N) + d_eps(epsdot p_phi N)
        = N (d_t + xdot^i d_i + ndot^a d_a + epsdot d_eps) p_phi = N dp_phi/dt = 0 .

Integrating over eps (the eps-boundary terms vanish) and writing k = int p_phi N deps = |mu| |xi| e:

    d_t k + d_i(xdot^i k) + d_a(ndot^a k) = 0 .                                              (1.4)

(1.4) has the same characteristic speeds as (1.3) and no source. The photon angular momentum is

    J = 2 pi * copies * int drho dz dxi deta sign(mu) k ,                                      (1.5)

and int sqrt(gamma) S_phi d^3x of the photons equals (1.5).

## 2. Discretisation

The state of the new option is the phase-cell mean of k,

    u_n(m, j, i) = < sqrt(gamma) I |mu| |xi| (dmu/dxi)(dpsi/deta) >_{cell x (xi,eta)-bin},     (2.1)

i.e. the present state with the extra weight w = |mu| |xi| inside the mean. Transport is the present
`FluxesFourth` with two changes and nothing else:

* the d = 4 pass (redshift source), its `Characteristics` value a[4] (and the theta_source cubic) and its
  |a4| share of the donor budget are not computed; `source` stays identically zero;
* every face speed a[0..3], the FV4 `Product`/`PolarFlux` reconstruction, the donor caps, the ALE map
  terms, the equatorial flux pairing, the multilevel flux sharing and refluxing are unchanged and act on u.

### 2.1 Exact conservation (claim to be verified)

Let Q = sum_{blocks, cells, n} sign(mu_n) u_n dx1 dx2 dxi deta (per refinement level, cell areas of that
level; covered coarse cells excluded as in the energy sums). Per Euler sub-step of the SSPRK(10,4)
Shu–Osher form, Update applies u += dt beta [ -dF_x1/dx1 - dF_x2/dx2 - dF_mu/dxi - dF_psi/deta ]. Then
Q changes only by outer outflow faces, because

* rho faces: the axis face has zero speed (minus_shift = triad = 0); interior faces are single-valued
  (one block computes each face it owns; multilevel FV4 shares face fluxes by minmod and the coarse side of a
  fine/coarse face is overwritten by the area mean of the fine fluxes before Update, with a global dt);
* z faces: interior faces single-valued; the reflecting equator pairs (F, -F) in ReflectEquatorialFlux,
  so the pair sum is zero for any partner and both partners share the band (same sign(mu));
* mu (xi) faces: zero at band % nmu_half == 0 (mu = 0) and at the poles; never coupling hemispheres;
* psi (eta) faces: periodic, stored once;
* donor caps rescale single face fluxes (conservative), and only the d = 4 sink cap was non-conservative;
  it is gone;
* the RK stages are linear combinations of states with common coefficients.

Caveat: two blocks that both compute a shared single-level face must produce bitwise equal fluxes. The
map tables are evaluated independently on each block, so a face flux may differ at the last bit; this
gives a round-off random walk in Q, not a truncation error. To make Q exact to the last bit we can
(optionally) share single-level face fluxes as the multilevel path already does.

Positivity: u >= 0 in both hemispheres (|mu|), so the caps, the prolongation positivity scaling, the
occupancy sentinel and every `fmax(0, u)` keep their present meaning on the state.

### 2.2 Energy for the moments, the map and the step bound (K -> E converter), revised

Every consumer that interprets the state as energy (cell moments and coupling, history photon_E, the
AdaptMap deposit, the step-bound occupancy and peak, the torus audit) reads an energy array v_n, the
phase-cell mean of e (the present energy state, same normalisation and the same EVEN convention across
the axis), recovered from u. v is formed once at the top of GeometryAndStress, after BuildMap and before
the fixed-metric early return, on interior cells plus one ghost layer; FluxesFourth (peak, occupancy,
step_diagnostic) and AdaptMap read that array, so Synchronize, AcceptedStress and a restart give the same v.

The weight w = |mu| |xi| vanishes linearly at the axis and at mu = 0, and a plain FV4 quotient u/<w>
amplifies the O(h^2) covariance error to O(h) in the first cell and the first band (a 3.7 % error in the
axis cell that does not converge; verified numerically, see jcons_verification/). So the two linear zeros
are divided out exactly and the FV4 product rule is used only for a smooth, nonvanishing factor:

    w = rho * xi_h * w_hat,   xi_h = |xi| measured from the hemisphere start (mu = 0) in xi units,
    w_hat(x, xi) = (|M(xi; x)| / xi_h) * sqrt(g_yy)        (smooth, > 0; = sqrt(g_yy) for uniform bands).

Step 1 (FV4 quotient by the smooth factor): with delta_d A = A_{+1} - A_{-1} and delta2_d the centred
second difference,

    Phat_cb  = < |M| / xi_h >_xi over band b at cell centre c (new map slot; uniform: 1) * sqrt(g_yy)_c
    What_cb  = Phat_cb + (delta2_rho Phat + delta2_z Phat)/24             (point-to-mean, 4th order)
    P0       = u / What
    P        = ( u - sum_{d = rho, z, xi} delta_d What delta_d P0 / 48 ) / What      (= <rho xi_h e>).

delta_xi stays inside the hemisphere and is one-sided (2nd order) at its ends; delta_rho at the axis cell
uses the even ghost copy (What is even, so delta_rho What = O(h^2) there and the rotation kink of the ghost
does not matter at 4th order).

Step 2 (exact weighted 1D inversions): along rho, for each cell i (global index from the axis,
rho_c/h = i + 1/2) fit a quartic q over the five cells first..first+4, first = max(i - 2, 0) near the axis
(one-sided, interior cells only), centred elsewhere, such that <t q>_s = P_s with t = rho, and take <q>_i;
then the same along xi with t = xi_h inside the hemisphere (first = clamp(b - 2, 0, nmu_half - 5)). The
coefficients depend only on the global cell index (resp. band index) and can be tabulated once; away from
the zero they are equivalent to the FV4 quotient. Measured orders (two-step prototype, kq.py):
interior 4.0, mu = 0 band 4.0, pole band 4.0, axis cell 3.0 (error/|<e>| = 4e-7 at N = 128), L1 4.0,
also for a position-dependent adaptive map. Requires nmu_half >= 5.

Ghosts of v: the axis ghost column is filled by the same continuation Ghosts() applies to u (band kept,
sector s -> (3S/2 - 1 - s) mod S), so v is even across the axis like the energy state. Other ghost-layer
cells use the available ghost u with stencils clamped to the data (accuracy there only matters for
source_order = 2).

Positivity: v = v0 + theta (v_ho - v0) with the largest theta in [0, 1] that keeps v >= 0, where v0 is the
step-1 estimate divided by the exact means of the two linear factors; the number of limited cells is
reported in history.

No conversion is needed in psi: w does not depend on psi.

### 2.3 Initial data

`FillPhotons` (photon_torus family V4) gets a weight flag. In the angular-momentum state each Gauss node
contributes e rho psi4^1.5 * psi4^0.5 |rho_node| * B_mu(band) * B_psi(sector) / (nq^2 dmu dpsi), where
B_mu now integrates |mu| Phi(mu) exactly over the mapped band (`ProfileIntegral` with the extra factor;
degree 2k+1 <= 15, still exact with the 8-point rule) and psi4^0.5 = sqrt(g_yy) of the conformally flat
data. The initial map passes run in the energy state (as now) and a final fill writes the K state.
`Boltzmann::InitializeRing` multiplies each of its 16 Gauss terms by |mu_q| |r_q| sqrt(g_yy) and is
restricted to latitude = mu in K mode. The node weight is written even in rho (e rho^2 psi^8). The
FamilyBins hemisphere check uses the unweighted band sums. During the initial map passes the energy fill
goes into v (AdaptMap reads v); u receives only the final K fill, with no BuildMap in between. In K mode
the pgen runs a state ghost exchange (as Synchronize does) before the first GeometryAndStress, because the
converter has a spatial stencil. boltzmann_flrw and the non-family (V1-V3) torus initialisers throw in K
mode.

### 2.4 Restart, history, outputs

* `<boltzmann_restart> conserved = energy|angular_momentum`; mismatch aborts; a missing key means energy.
* History in K mode: photon_Jz = copies 2 pi dxi deta sum dx1 dx2 sum_n sign(mu_n) u_n (exact);
  escaped_Jz = the escaped accumulator applied to the K fluxes with each outflow flux multiplied by
  sign(mu_n) of its BAND INDEX (never the mapped mu) (exact); photon_Jext = the same state sum restricted
  to the cells outside the horizon (exact); photon_E from v; escaped_E = outer K flux divided by the face
  weight |mu|_band |xi|_face (2nd order, documented); metric_work = 0 (no source); the energy budget
  closes only to truncation in K mode (gate tst/unit/boltzmann/evolution.py check_energy on the mode).
  content and min_photon are state (K) quantities; clip/flux/pole/axis columns are K rates and *_src = 0.
* `boltzmann_bins` writes the state as stored, labelled k_<n> in K mode (f_<n> in energy mode), so the
  output records the mode.

### 2.5 Scope

FV4 (`transport_order = 4`) with `latitude = mu` or `adaptive`; `theta` and the FV2 path throw in K mode.
`sign` may be prograde, retrograde or both (weight |mu|). K mode requires mesh x1min = 0 with an axis
inner_x1 boundary and nmu_half >= 5. In K mode the flux loop bound is hard-wired to 4 passes regardless of
source_free, `source` is zeroed once and never written, and Update drops the q term (and work).
Exactness: on multilevel meshes both blocks' face fluxes are reconciled by minmod before Update (bitwise);
on single-level multi-block meshes each block computes shared faces itself, so Q has a round-off random
walk (~ sqrt(steps * faces) * eps), not a truncation error.

## 3. Cost

Removes the d = 4 flux pass (one of five) and the a[4] characteristic evaluations; adds one quotient
kernel per stage over (cells + 1 ghost layer) x bins with a 3-point stencil in three directions, and one
extra state-sized array v. The step bound loses the |a4| term, so the step can only grow.

## 4. Tests

1. Flat space, fixed metric, torus ring, single and multi-rank, single level and two levels:
   |Q(t) - Q(0) + escaped| / Q(0) at round-off for 10^3 steps; energy L1 against the exact straight-ray
   reference (flat_reference.py) converges at 4th order before the pole passage, comparable to the energy
   state.
2. Kerr beam on a fixed curved metric (non-zero redshift): Q exact, energy accurate.
3. Regression: conserved = energy reproduces the present results bit for bit.
4. Restart in K mode reproduces a continuous run bit for bit; a mismatched restart aborts.
5. Dynamic narrow-beam member (E_gamma = 1, J/M^2 = 1, w = 2.6, dpsi = 10 deg, dmu = mu0/4) on Aurora:
   photon J drift (energy state lost 2.8–3.2 %), constraints, minimum lapse, step count and time per step
   against the energy state at equal resolution.
