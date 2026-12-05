# Angular-momentum state for the axisymmetric Boltzmann transport

Status: implemented (branch `science/photon-jcons`), revised after independent verification and two
rounds of code review, 2026-12-01; weighted flux reconstruction (2.7) added the same day.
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
* every face speed a[0..3], the FV4 `Product`/`PolarFlux` product rule, the donor caps, the ALE map
  terms, the equatorial flux pairing, the multilevel flux sharing and refluxing are unchanged and act on u;
* the face value of u along rho and along the latitude is reconstructed with the weight divided out
  (`boltzmann/flux_reconstruction = weighted`, the default of this state; `plain` is the FV4 quartic of u
  itself). See 2.7. It changes face values only, so 2.1 holds as it stands.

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
AdaptMap deposit, the torus audit) reads an energy array v_n, the
phase-cell mean of e (the present energy state, same normalisation and the same EVEN convention across
the axis), recovered from u on interior cells plus one ghost layer. The recovery is lazy
(`EnsureEnergyState`): it runs only when a consumer reads v and u, its ghosts, the map or the metric changed
since the last recovery; v is a function of (u, map, metric) only, so Synchronize, AcceptedStress and a
restart see the same v for the same state.

* Staleness. Update and RecvState mark v stale. BuildMap marks v and the smooth weight factor stale when it
  retabulates; in K mode it retabulates only when the map moved (a ramp in progress, AdaptMap with zero
  duration, Synchronize, restart), also on an evolving metric, because the table does not depend on the
  metric (energy mode keeps retabulating every stage there). The metric is tracked by `Z4c::adm_epoch`, the
  number of `Z4cToADM` calls: on an evolving metric EnsureEnergyState marks v and the weight stale when the
  epoch differs from that of the last recovery. Synchronize marks everything stale.
* Consumers. GeometryAndStress recovers v only when its moments feed something: with back-reaction (every
  stage it computes), at stage 0 (Synchronize, the problem generator) and for the accepted stress. Without
  back-reaction the moments of the run-task stages feed nothing (outputs, history and refinement read the
  accepted ones), so they are formed from the last recovered v, i.e. from the previous accepted state, on a
  prescribed or an evolving metric. FluxesFourth never recovers v. When it computes the step bound with an
  occupancy threshold (bound_step and timestep_floor > 0) it reads the low-order energy u / <w> instead
  (`FormOccupancy`, written to the step-1 scratch on the interior and one ghost layer), with
  <w> = <rho> <xi_h> <w_hat>; it needs only a fresh smooth weight (`EnsureSmoothWeight`, which also runs while
  the energy is pinned). Otherwise its reads of v (the occupancy comparisons of the bound, the multilevel
  coarse donors, step_diagnostic) compare v with threshold = -1, which v > -1 satisfies for any v >= 0, so a
  stale v cannot change them. Why not v: the radial inversion was one-sided at the axis (when this was measured) and bounded only in
  latitude, so radiation passing a few cells off the axis rings into the axis cell. With timestep_floor =
  1e-6 that ringing marked the axis cell's near-pole bins occupied, and their psi rate ~ 1 / rho set the
  step: on the Delta psi = 10 deg, J/M^2 = 1 member (StellarAI, 24 x 48 adaptive bins, t = 40) the K run
  took 7550 steps against 3700 for the energy run at the same cost per step, the occupied limiter sitting
  in the axis cell from t = 10 on while the energy run's stayed 2-5 cells off the axis. A photon there
  would need J/E ~ rho, far below the ring's. With u / <w> the same K run took 5650 steps (813 s against
  1112 s; J budget +2.0e-14 at t = 40, photon_E 0.849 against 0.832 for the energy run). u / <w> approximates
  the energy-state ordinate e = rho sqrt(gamma) I (the energy per coordinate rho-z-Omega cell, already
  carrying one factor rho), which energy mode compares by default, so the two states test the same
  quantity; the remaining gap is that u / <w> is only second order and still marks some near-axis bins
  occupied that the energy state's own e does not. `boltzmann/occupancy = content` (default `intensity`, a
  historical name for the e test) compares rho e with timestep_floor * its peak instead: rho u / <w> in K
  mode, rho u in energy mode (its own scratch array). The extra rho discounts the cells next to the axis,
  where a ring of finite J can hold only numerical diffusion tails; it is a heuristic, not a content test
  in the strict sense. The option changes the step in both states, so the comparison is made with both
  states on the same setting. AcceptedStress recovers v before AdaptMap, and RingHistory before it integrates
  photon_E (both normally find it fresh).
* Count per SSPRK(10,4) step (kernel call counts, N = 48, 12 x 24 bins, 8 steps, see section 3): one
  recovery (AcceptedStress) without back-reaction, on a prescribed or an evolving metric and with either
  latitude map; ten with back-reaction on an evolving metric (stages 2-10 and AcceptedStress; stage 1 finds
  the accepted v fresh, since u, the map and adm_epoch are unchanged in between). The smooth weight is rebuilt
  with each recovery on an evolving metric and only after a map change on a prescribed one.

The weight w = |mu| |xi| vanishes linearly at the axis and at mu = 0, and a plain FV4 quotient u/<w>
amplifies the O(h^2) covariance error to O(h) in the first cell and the first band (a 3.7 % error in the
axis cell that does not converge; verified numerically, see jcons_verification/). So the two linear zeros
are divided out exactly and the FV4 product rule is used only for a smooth, nonvanishing factor:

    w = rho * xi_h * w_hat,   xi_h = |xi| measured from the hemisphere start (mu = 0) in xi units,
    w_hat(x, xi) = (|M(xi; x)| / xi_h) * sqrt(g_yy)        (smooth, > 0; = sqrt(g_yy) for uniform bands).

Step 1 (FV4 quotient by the smooth factor): with delta_d A = A_{+1} - A_{-1} and delta2_d the centred
second difference,

    Phat_cb  = < |M| / xi_h >_xi over band b at cell centre c (K-mode table weight_ratio, filled by
               BuildMap; uniform: 1) * sqrt(g_yy)_c
    What_cb  = Phat_cb + (delta2_rho Phat + delta2_z Phat)/24             (point-to-mean, 4th order)
    P0       = u / What
    P        = max( u - sum_{d = rho, z, xi} delta_d What delta_d P0 / 48, 0 ) / What  (= <rho xi_h e>).

P is the mean of a non-negative quantity, so it is kept >= 0. On resolved positive data the correction is
O(h^2) relative to u and the clip never acts (the converter unit test output is unchanged digit for digit).
It acts at the mu = 0 band under a sharp adaptive latitude map. There the one-sided xi differences of What
(2.43, 1.04, 0.72 across bands 0-2 in a ring-beam cell) and of P0 multiply to a correction up to ~1e3 times
u, whose exact energy content is ~3e-6 of E. That made P(band 0) about -23 % of P(band 1), and the
latitude quartic turned it into a negative energy lobe that the positivity clamp removed. Measured offline
on the flat ring at t = 0 (12 x 24 adaptive bins, energy relative to the exact 1e-9; the photon_E column is
v = max(high, 0)):

| step 1 | negative part of high | photon_E | L1(v - exact) |
|---|---|---|---|
| as first coded | -1.08 % | +0.271 % | 0.316 % |
| P >= 0 (adopted) | -0.14 % | +0.283 % | 0.327 % |
| xi term dropped at kh = 0 | -0.14 % | +0.281 % | 0.326 % |
| xi term dropped at kh = 0, 1 | -0.002 % | +0.118 % | 0.370 % |
| no step-1 correction | -0.003 % | -0.534 % | 0.751 % |

At t = 2 (N = 24) the adopted clip gives -0.17 % against -1.03 %, with the same L1. Dropping the xi term
outright would lower the mu = 0 band of smooth mapped data to first order, so the clip is used instead.
The remaining 0.14 % comes from the latitude quartic extrapolating toward xi = 0 from steep bands 1-4,
which is the positivity clamp's legitimate job.

delta_xi stays inside the hemisphere and is one-sided (2nd order) at its ends; delta_rho at the axis cell
uses the even ghost copy (What is even, so delta_rho What = O(h^2) there). The product-rule error this leaves
in P is O(h^4), and in the axis cell P ~ h^2 (rho e ~ rho^2), so the axis cell is third order in absolute
error but only second order relative to |<e>| whenever What varies with rho (an adaptive map, a curved
metric); when What does not depend on rho (flat space, uniform latitude) that term is absent.

Step 2 (exact weighted 1D inversions): along rho, for each cell i (global index from the axis,
rho_c/h = i + 1/2) fit a quartic q over the five cells first..first+4, first = max(i - 2, 0) near the axis
(one-sided, interior cells only), centred elsewhere, such that <t q>_s = P_s with t = rho, and take <q>_i;
then the same along xi with t = xi_h inside the hemisphere (first = clamp(b - 2, 0, nmu_half - 5)). The
coefficients depend only on the global cell index (resp. band index) and can be tabulated once; away from
the zero they are equivalent to the FV4 quotient. Measured orders (two-step prototype kq.py, identical to
the C++ unit test tst/unit/boltzmann/angular_momentum_converter.cpp): interior 4.0, pole band 4.0, L1 4.0;
axis cell 3.0 absolute (3.01, 2.93, 3.04, 3.04 for uniform, uniform+rot, map, map_x) and 2.0 relative
('axis rel': 2.02, 1.94, 2.04, 2.04; error/|<e>| = 4e-7 at N = 128), all test fields having a
rho-dependent What. The mu = 0 band is 4.0 for uniform bands but 3.0 for a mapped
latitude (also position dependent): there W_hat varies in xi, the one-sided second-order xi difference of
W_hat in step 1 leaves O(h^4), and step 2 divides by xi_h ~ h (map: 3.06, map_x: 3.03; kq.py 3.12). A
third-order one-sided xi difference at the hemisphere ends would restore 4. Outflow-ended data (one-sided
step-1 differences, clamped radial stencils) keep order 4 at the data ends. Requires nmu_half >= 5.

Ghosts of v: the axis ghost column is filled by the same continuation Ghosts() applies to u (band kept,
sector s -> (3S/2 - 1 - s) mod S), so v is even across the axis like the energy state. Other ghost-layer
cells use the available ghost u with stencils clamped to the data (accuracy there only matters for
source_order = 2).

Latitude limiter (replaces the positivity-only blend, which reduced to max(v_ho, 0) and let the quartic
xi inversion overshoot by tens of percent for beams narrower than a few bands). With R_p = the radially
inverted step-1 quotient at band position p (= <xi_h e> per dxi, already computed for the five stencil bands),
the low-order energy is v0_p = R_p / (p + 1/2) / dxi, and at the mu = 0 band, where that is only first order,
the linear weighted fit through bands 0 and 1, v0_0 = (19 R_0 - R_1) / (8 dxi). v_ho is clipped to
[min, max] of v0 over the band and its hemisphere neighbours, widened by half the smallest same-signed
second difference of v0 around the band (zero when the second differences change sign, as at an
under-resolved peak; at the hemisphere ends the two nearest interior second differences), and then to v >= 0.
The allowance keeps smooth extrema and the mu = 0 band at full order: the unit test fields are never limited
and their orders are unchanged; on the under-resolved ring beam (mu0 = 0.2, half-width 0.1) the band-sum
energy error at 12 uniform bands drops from +47 % to +8 %, at 6 bands with mu0 = 0.5 from +32 % to +2.6 %
(tst/unit/boltzmann/angular_momentum_converter.cpp, 'beam'). All of it is in `RecoverEnergy` /
`BoundedEnergy` (angular_momentum.hpp), which the kernel and the unit test share. History reports the two
parts separately: the bound clip (e_clip_n cells, e_clip_dE energy added) and the positivity clamp
(e_pos_n, e_pos_dE); see 2.6 for their usual size. Tried and not
adopted: clipping without the allowance (smooth L1 order drops to 2, Linf to 1), falling back to v0 instead
of clipping, and adding the hard per-band bounds R_p / (p + 1) <= v dxi <= R_p / p (both within 1 % of the
adopted limiter, within one percentage point of photon_E, in the flat ring runs).

Axis: symmetric reconstruction. The radial inversion of the cells next to the axis was first one-sided (cells
0-4; axis-cell weights 2.98, -0.66, 0.31, -0.10, 0.014), and the latitude bounds, computed from the radially
inverted quotient, inherit its ringing: when radiation passed a cell or two off the axis the axis cell overshot
by a large factor (in the back-reacting J/M^2 = 1 run of 4.1 its Eulerian energy density reached 25 times its
neighbour's and up to 1000 times the energy-state run's). The axis cell and cell 1 now use the centred
five-cell stencil across the axis (cells -2..2 and -1..3) on the step-1 quotients of the axis ghost columns,
with signed cell positions (t < 0 in the ghosts):

* Ghosts. Ghosts() fills the axis ghosts of u with the same band and the mirrored sector, s -> (3S/2 - 1 - s)
  mod S (psi -> pi - psi: n_rho = s cos psi flips, n_z and the band, mu = n_phi, the physical p_phi, stay).
  W_hat is even. Its axis ghost columns are formed from the mirrored interior points (FormSmoothWeight folds
  the column index), so the ghost weight equals the mirrored interior weight bit for bit. Before, the ghost
  columns read the cell-centred metric adapter directly; that is fourth order only down to is - 3, and the
  second difference of column is - 3 read the second-order value at is - 4, so on a curved metric the ghost
  quotient differed from the mirrored one at the 1e-6 level (not at all on the flat tests).
  Step 1 already runs on the ghost columns; at ghost cell -1-k it gives
  P of the mirrored sector at cell k (the delta_rho differences of W_hat and of P0 both flip sign).
* Parity. With the energy state e (it carries |rho|) and q = <xi_h e>, the continuation of a sector to signed
  rho < 0 is minus the mirrored sector's value at |rho|. With the signed weight t = rho, t q is then even and
  the ghost P enters the weighted fit as it is. A distribution smooth in Cartesian coordinates near the axis
  is F0 + x (a s cos psi - b mu sign x) / p_perp: the mirror-symmetric part (F0, giving e odd in rho) and the
  mirror-odd part (a cos psi, a net radial momentum, even in rho) continue smoothly and the centred stencil
  is exact for them; a net rotation (b) continues as rho |rho| within a band, because the band label is the
  physical p_phi (the convention of the ghosts, the same the transport uses). A prograde-only distribution
  that is smooth in Cartesian coordinates vanishes to all orders at the axis (its retrograde directions are
  empty and at the axis all directions in the plane are equivalent), so the kink concerns only data with net
  rotation at the axis and both hemispheres. A fully smooth continuation of that part would read the
  opposite hemisphere's band in the ghosts (sign = both only; not done).
* Weights. WeightedInverse with first = -2 (axis cell) and -1 (cell 1), tabulated with the others by global
  index and offset. The systems are regular (0 is a node of the stencil, so the degenerate quintic, the
  derivative of the node polynomial, is nonzero at t = 0) and better conditioned than the one-sided ones
  (2e2 against 1.3e4); the axis-cell weights are 0.012, -0.20, 2.04, -0.079, 0.007.

Converter unit test (both treatments; the one-sided reference run reproduces the previous output digit for
digit): every smooth, mapped, outflow, layout and latitude-beam case keeps its orders, and the new mirror-odd
fields (uniform+-asym, ghosts from the mirrored sector) are fourth order in L1 and third in the axis cell. With
net rotation (uniform+rot, map_x+rot+asym) the axis cell and cell 1 are second order (relative first) and L1
third; the absolute axis-cell error at N = 16 is 9e-5 (relative 1e-3). Rings near the axis, axis-cell error /
peak, symmetric against one-sided: rings of half-width 0.8 cells at 1.6, 2.4 and 3.2 cells off the axis
0.040 / 0.096, 0.0031 / 0.34, 0.0062 / 0.044 (N = 16); an axis-centred ring of half-width 0.8 cells 0.0085 /
0.41; resolved rings centred 0-1 cells off the axis between 0.026 and 0.10 (one-sided 0.013-0.32); summed L1
2.8e-3 against 9.8e-3. Tried and removed: a radial bound of the axis cell (latitude-limited low-order energies
of cells 0-3, <q>_0 = (79 P_0 - P_1) / 48, odd continuation): with the one-sided stencil it reduced the
overshoot only partly (0.34 -> 0.25), bounding cell 1 too clipped resolved peaks (cell-1 error up 15-300x),
and with the symmetric stencil it only clipped correct values (0.0085 -> 0.071).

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
goes into v (AdaptMap reads v); u receives only the final K fill, with no BuildMap in between. The fill also
writes the exact energy projection on the final map into v and pins it (`PinEnergyState`): the
problem generator's own consumers (its GeometryAndStress, SetInitialConstraints, the torus audit) read that
projection, because the converter needs exchanged ghosts of u and MeshRefinement (needed for the exchange
on a multilevel mesh) is built only after the problem generator. The first RecvState (the driver's
Synchronize) unpins v, and from then on v is recovered from u. In cartoon mode Driver::Initialize recomputes
the constraints after Synchronize, so the initial output already reflects the recovered v.
`InitializeRing` writes the unweighted projection the same way. boltzmann_flrw throws in K mode.

The impact-band files (V1-V3: density P(b) P(nu) with b = radius mu, radius = rho psi^2) are filled on the
adaptive map and in the K state as well (2026-12-03; they threw before). On an adaptive map each bin takes
its band from `MapEdges` and its sector from `SectorEdges`; the sector share sums `BinMass` over the periodic
images -1, 0, 1 because a mapped sector need not lie inside one period of the launch half. The slope
correction of the mean impact parameter uses the bin centres of the map. The K fill uses the exact weighted
bin integral: `BinMass(..., weighted = true)` integrates |b| / radius = |mu| over the bin, and the node term is
e rho psi4^1.5 * psi4^0.5 |rho_node| * radius * share_w / mass (the energy term with the bin's energy replaced
by its |mu|-weighted share). On a uniform map in the energy state the statements are the original ones,
unchanged in shape (an extra factor changes the FMA contraction on arm64), and the result is bit-identical
to the base build (checked with the R = 12, J/M^2 = 0.8 file, `latitude = mu`, both histories). A band that
crosses b = 0 (V2, e.g. J/M^2 = 0.5) needs `boltzmann/sign = both`.

Radius-12 members of this family (launch radius 12 instead of 6, width 1.6, impact half-width 0.65, vertical
half-width 0.10, M_ADM = 1; `momentum-map-tests/jcons/torus/make_torus.py`, nt = 192), loaded locally in the
K state with adaptive latitude:

| J/M^2 | file | photon_E (elliptic solve) | photon_Jz | map centre, width in mu |
|---|---|---|---|---|
| 0.8 | V1 | 0.933744 (0.93360) | 0.79998525, constant to 1e-15 over 2 steps | 0.062, 0.058 |
| 0.5 | V2, sign = both | 0.931893 (0.9336), clip at mu = 0 of -5.1e-4 | 0.49997608 | 0.039, 0.057 |

Evolution on StellarAI (deck `jcons/amr/torus12_h10gs.in`, tree `source-torus`, K state, adaptive latitude
and longitude, npsi = 48, 2026-12-03/04; run dirs `runs/t12j{05,08,10}/narrow_jcons-h10gs`):

| J/M^2 | outcome | first accepted surface | last state | J budget error before the find |
|---|---|---|---|---|
| 0.5 | collapse | t = 17.74 | t = 31.8: M_irr 0.900, M 0.942, a 0.564; then `invalid Boltzmann spatial metric` | 1.4e-15 |
| 0.8 | collapse | t = 25.68 | t = 59.1: M_irr 0.797, M 0.942, a 0.902 (chain ended, not an abort) | 4.9e-15 |
| 1.0 | no accepted surface to t = 57.8 | - | matter peak turns at rho = 0.3-0.6 (t = 25-30) and is at rho = 17 by t = 57.5 | 2.0e-14 |

The matter peak before the find is 5-10 cells wide and 4-8 cells thick in the 0.8 run (1-4 x 1 for the 0.905
member of the smooth ring family). The 0.8 horizon has 7.6-10 cells across its minimum radius for
t = 26.0-26.4 (six searches) and M_irr dips from 0.729 to 0.677 at t = 27 before recovering (caused by the
finder alternating between the outer and inner surfaces at t = 26.1-27.4, not an area decrease). In the 1.0
run C-norm2 grows to 7.6e4 and the mesh goes to level 10-11 after t = 52 although the matter has left (cured
by the axis closure fix in 2.9).

Threshold search on StellarAI (tree `source-axis`, quad-section controller `momentum-map-tests/stellar/quad/quad.py`,
2026-12-04/05; collapse = >= 3 accepted surfaces, integrated 10 M further; disperse = at t = 80 no accepted
surface, min lapse > 0.4, centroid > 5 M):

| J/M^2 | deck | outcome | verified numbers |
|---|---|---|---|
| 0.85, 0.90 | `torus12_h10gs.in` (`h10gax`) | collapse | 0.90 first accepted surface t = 56.8 |
| 0.9125 | `torus12_h10gs.in` (`quad`) | collapse | first accepted surface t = 55.6253 (cycle 6380), M_irr = 0.31521, 145 accepted (rerun on `h10gl` queued) |
| 0.91875 | `torus12_h10gl.in` (`quadl`) | undecided (running) | prev link reached t = 53.753, min lapse 1.63e-2, L15, dt 2.0e-5, 0 accepted (14,864 `pointwise_expansion`, min dres 1.83e-3, M_irr 0.276) |
| 0.925 | `torus12_h10gl.in` (`quadl`) | undecided (running) | restarted from t = 50: t = 56.249, min lapse 3.58e-3, L15, dt 2.2e-5, 0 accepted (see 2.8 for `ingoing_expansion` diagnosis) |
| 0.93125 | `torus12_h10gl.in` (`quadl`) | disperse | t = 80.0, min lapse 0.9173, centroid 27.26 M, 0 accepted |
| 0.9375 | `torus12_h10gs.in` (`quad`) | disperse | t = 80.0, min lapse 0.9206, centroid 28.53 M, 0 accepted (rerun on `h10gl` queued) |
| 0.95, 1.0 | `torus12_h10gs.in` (`h10gax`) | disperse | 1.0 to t = 80 cleanly, axis constraint < 1, max level 9 |

Verified bracket as of 2026-12-05: 0.9125 (collapse, `h10gs`) to 0.93125 (disperse, `h10gl`).

Horizon (TACC, aarch64 + 4 GB200/node) reproduction and strong scaling of J/M^2 = 0.9125 (`torus12_h10gs.in`,
exact StellarAI `ring.adm`, verified via `momentum-map-tests/jcons/stellar/cmp_horizon.py`):
* Reproduction (2 nodes = 8 GB200, `hzn-t12q0.9125000-repro` vs StellarAI 8 GPUs `t12q0.9125000-quad`): same
  cycle counts throughout; first accepted surface at cycle 6380 on both (t = 55.625326 vs 55.625329, M_irr =
  0.315207 vs 0.315206). `minLapse` agrees to 8.0e-13 for t < 20 and 1.3e-5 (rel 3.5e-4) for t = 55.5-60.5;
  `M_irr` agrees to <= 3.4e-5 over t = 56-60.5; `photon_Jz` agrees to 4.4e-16 before horizon formation.
* Scaling: Horizon 2-node (8 GB200) runs at 0.4801 s/cycle overall (4633 s for 9650 cycles to t = 65.96) vs
  Horizon 1-node (4 GB200, `hzn-t12q0.9125000-repro1`) at 0.7396 s/cycle (7100 s for 9600 cycles to t = 65.75),
  strong-scaling speed-up 1.54x. Per-cycle time on Horizon 2-node is ~13 % slower than StellarAI 8-GPU
  (0.371-0.620 vs 0.322-0.559 s/cycle across matched time windows; StellarAI/Horizon ratio 0.86-0.93).

### 2.4 Restart, history, outputs

* `<boltzmann_restart> conserved = angular_momentum`, written only in K mode; a missing key means energy;
  a mismatch aborts. `boltzmann/conserved` is read without adding a default, so energy-mode parameter dumps
  (output headers, restart files) are byte for byte those of a build without the option.
* History in K mode: photon_Jz = copies 2 pi dxi deta sum dx1 dx2 sum_n sign(mu_n) u_n (exact);
  escaped_Jz = the escaped accumulator applied to the K fluxes with each outflow flux multiplied by
  sign(mu_n) of its BAND INDEX (never the mapped mu) (exact); photon_Jext = the same state sum restricted
  to the cells outside the horizon (exact); photon_E from v; e_clip_n, e_clip_dE, e_pos_n, e_pos_dE (labels
  are at most ten characters) = interior phase cells the bound clip and the positivity clamp of the latitude
  limiter changed at the last recovery, and the photon energy each added (signed, integrated like photon_E);
  escaped_E = outer K flux divided by the face
  weight |mu|_band |xi|_face (2nd order, documented); metric_work = 0 (no source); the energy budget
  closes only to truncation in K mode; tst/unit/boltzmann/evolution.py check_energy(conserved=
  "angular_momentum") checks photon_Jz + escaped_Jz instead.
  content and min_photon are state (K) quantities; clip/flux/pole/axis columns are K rates and *_src = 0.
* Z4c history, `<z4c>/history_constraint_exterior = true` (read only if present; default off, history
  unchanged): six columns appended last, ext-C2, ext-H2, ext-M2, ext-Z2, ext-Vol, ext-CLinf = the sums of
  C-norm2, H-norm2, M-norm2, Z-norm2, Volume and the maximum of |C|, over the points outside every surface
  the Cartoon finder currently accepts (rho^2 + (z - z_c)^2 >= R(theta)^2, R sampled at 129 angles from the
  finder's expansion, linear in between). Other exclusions (excise_chi, history_constraint_radius) as in the
  full columns. The mask is the last accepted surface, so it lags by up to find_interval cycles and is absent
  while the finder rejects. Checked: without a surface the six equal the full columns bit for bit (1 and 2
  ranks, flat ring); on the J/M^2 = 0.88 run restarted at t = 95.25 with excise_chi = 0 the full C-norm2 is
  5668 and ext-C2 is 0.01938, and with the default excise_chi = 0.0625 both are 0.01936: there the default chi
  excision already removes the whole interior (it removes slightly more volume than the surface mask). That is
  not general: in the 0.91 run the constraint maximum sat inside the surface and was not chi-excised.
  A restart takes the key from a second deck: `-r <rst> -i <file with the z4c key>`.
* Photon excision, `<boltzmann>/excise_horizon_scale = s` (read only if present; default off, nothing
  changes): cells whose centre has r < s R(theta) of the accepted Cartoon surface hold no photons, and every
  frame the solver builds there (cell geometry, face frames of both transport orders, vertex source frame,
  history frames, the smooth weight's sqrt(g_yy)) is the flat one (alpha = 1, beta = 0, identity triad), so no
  Cholesky factor is taken of the metric near the puncture. Purpose: the `invalid Boltzmann spatial metric`
  abort after horizon formation. The mask is rebuilt from the finder state at stage 1 of each step (and in
  Synchronize) and is fixed during the step. Cells entering the mask are zeroed at stage 1 and their signed
  content added to excised_j; at every stage the signed update the masked cells would receive is accumulated
  with the same low-storage recursion as escaped_j, then the cells are set to zero. In K mode
  photon_Jz + escaped_Jz + excised_Jz is therefore constant to rounding; the history gains a last column
  excised_Jz and the restart header `boltzmann_restart/excised_j`. In energy mode the cells are zeroed but
  excised_Jz stays 0 (no exact budget there). The interior J for the horizon spin is then
  J_0 - escaped_Jz - photon_Jext (the excised part is inside the horizon). The Z4c source inside the mask is
  zero from then on; this changes the spacetime only inside s R(theta) < R. Not covered: a non-positive metric
  at a point outside s R(theta), or before the first accepted surface, still aborts.
  `<boltzmann>/excise_test_radius = a` replaces the surface by a sphere of radius a about the origin (tests).
  Checked (flat ring, 24^2, 2 ranks, K mode, sphere a = 9 which removes 97 % of J in t = 6): budget residual
  2.5e-15 (1.6e-15 with a = 0); energy mode without the key bit-identical to base; evolution.py
  angular_momentum residual 3.0e-15.
  Deck `jcons/amr/narrow_amr16_exc.in` = narrow_amr16.in + excise_horizon_scale = 0.25,
  `<z4c>` lapse_sign_horizon_scale = 0.25, floor_chi = true, chi_min_floor = 1e-10, lapse_min_floor = 1e-10.
* Z4c keys that go with it (read only if present; energy mode bit-identical to base without them):
  `<z4c>/lapse_min_floor` floors alpha after each RK update in the Z4cFloorChi pass (which now loops over the
  layout's evolved points, so the last vertex on the VC grid is included, and is queued when either floor is
  set); `<z4c>/lapse_sign_horizon_scale = s` waives the alpha > 0 requirement of the state check at
  r < s R(theta).
* Collapse members with excision (J/M^2 = 0.905, 0.91, 0.92; 16-level cap; StellarAI gpu-test, 30 min):
  - excision alone (tag amr16x): all three stop 3-4 after the first find (t = 58.04, 56.95, 59.86) on the
    Z4c state check, reason nonpositive_lapse at the origin vertex (alpha = -3e-8 .. -4e-7, chi 1e-3 .. 4e-3,
    Theta -6 .. -11). Without excision 0.905 ran to t = 100, so the excision brings this on.
  - excision + sign waiver (amr16y): same cycles, now `Z4c timestep contract: nonfinite ... rate`.
  - excision + waiver + floors 1e-10 (amr16z): no abort. 0.905 to t = 100; 0.91 to t = 100 (previously
    aborted on the Boltzmann metric at t = 65.0); 0.92 to t = 80.8 at the wall limit (previously t = 62.6).
    J budget (photon_Jz + escaped_Jz + excised_Jz) 2.4e-14, 3.6e-14, 2.7e-14.
    0.91: surface accepted at all 329 searches from t = 54.13; excised_Jz 0.936 of J_0 = 1.0116 by t = 100,
    photon_Jext 0.076; M_irr 0.754 -> 0.964 (t = 70) -> 0.908 (t = 100, a 6 % fall after the peak);
    with exact J: M = 1.044 = 0.990 M_ADM, a = 0.859 at t = 100; ext-C2 8.8 (t = 57) -> 0.94 (t = 100).
    0.92: accepted at 365 of 378 searches; photon_Jext 0.880 (t = 57) -> 0.825 (constant from t ~ 70);
    M_irr 0.431 -> 0.476, M = 0.519, a = 0.73 at t = 80; ext-C2 14.6 -> 6.6.
    0.905: identical to the run without excision up to t = 66 (M_irr at t = 60: 0.7737 vs 0.7743, ext-C2 9.6
    both); the finder accepts nothing after t = 66.31 in either run (iteration_limit, pointwise_expansion,
    underresolved_surface), so its late C-norm2 (227 at t = 100) is a whole-domain sum. Not explained.
    0.94, 0.96 (same deck, 2026-12-03): no surface accepted in 568 / 486 searches (iteration_limit,
    meridional_stagnation), so the excision never acts (excised_Jz = 0); wall limit at t = 83.8 / 78.3, no
    abort. Minimum lapse 0.072 (t = 34.3) / 0.086 (t = 24.0), then recovering to 0.65-0.85; centroid
    <sqrt(g_phiphi)>_E minimum 1.05 / 1.08 at t = 16.8, then monotonically outward from t ~ 41 to 29.1 /
    28.3 at the end, at d<R>/dt = 0.79 for t > 70. Dispersal by the user's rule (no accepted surface);
    the bracket of the threshold on this deck is 0.92 < J/M^2 < 0.94. J budget 2.1e-14 / 1.9e-14.
    Flags: photon_E falls from 1.000 to 0.78 / 0.80 with escaped_E = 0 (redshift-dependent sum, not a
    conserved quantity, but the 13 % overshoot at t = 32 in 0.94 is not explained); whole-domain C-norm2
    grows to 2.5e4 / 3.1e4 after t ~ 65 while only 8 levels are ever used.
* Horizon resolution floor, `<z4c_amr>/horizon_cells_min = N` (opt-in; `horizon_cells_reach`, default 1.5):
  with an accepted Cartoon surface of minimum radius r and maximum radius R, every block within reach * R of
  its centre refines while its cells exceed r / N and is not released while its parent's would. Applied in
  `LimitByHorizonSize` after every other criterion (overrides the horizon mask, the deep-level gate and the
  photon criteria); needs horizon_cells_max >= 2 N. The last accepted surface is kept in the Z4c_AMR object
  when later searches are rejected (not restarted). Note: every other horizon-based rule (photon excision,
  lapse-sign waiver, exterior sums, photon_Jext, the mask and the cap) follows the latest search only and
  switches off at a rejected search.
  Gauge of these runs, for reference: d_t alpha = beta.grad alpha - 2 alpha Khat + chi div B (1+log with the
  telegraph field B_a, tau = kappa = 0.1, fixed prescription); d_t beta^a = Gamtilde^a + beta.grad beta^a -
  0.4 beta^a (integrated Gamma-driver).
  Results 2026-12-03 (tree source-h10; decks `narrow_amr16_h10.in` = exc + horizon_cells_min = 10, and
  `narrow_amr16_h10g.in` = that + deep_log_gradient 0.2 -> 0.1; 30 min wall limit each):
  - Diagnosis of 0.905 (level 8, dx = 1/32): the finder converges at every search after t = 66.3 (direct
    residual 3e-4) but the surface fails `pointwise_expansion`, later `underresolved_surface` (r_min < 2 dx).
    r_min / dx = 4.8 at the first find, 3.5 at t = 70, 1.9 at t = 80; M_irr 0.783 -> 0.598 (t = 100).
    0.88 and 0.90 start at 5.1 / 4.7 cells but grow to 10 by t = 50 / 85 with M_irr rising.
  - 0.905, floor only (h10): level 9 at t = 57.75, level 10 at t = 63.0; r_min / dx 10.5-19.1 from t = 60;
    every search accepted t = 58-71, 381 of 665 in all, last at t = 79.9 (run ends t = 81.5). The surface
    still shrinks: r_min 0.165 -> 0.081, M_irr 0.783 -> 0.665. So the M_irr decline is NOT cured by
    resolving the horizon after it forms, and searches are still rejected at 10-13 cells after t = 72.
  - 0.905, floor + gate 0.1 (h10g): level 9 from t = 22.25 (before any horizon). First find t = 61.05 (was
    54.95) at 7.0 cells, M_irr 0.608, 354 of 355 searches accepted; M_irr rises to 0.821 (t = 70) then falls
    to 0.689 (t = 85.1); r_min / dx 15-32; ext-C2 0.63 -> 0.12. The outcome depends on the resolution
    before formation: level 8 is not converged for this member.
  - 0.88, floor + gate 0.1: level 9 from t = 21.75, level 10 for t = 41.75-45.5; first find t = 41.43 (was
    42.99) at 6.5 cells; 618 of 618 accepted; r_min / dx 11.3-12.5 after t = 46; M_irr 0.757 -> 0.786
    (t = 74.8), monotonic, against 0.790 -> 0.829 at level 8 (5 % apart at t = 75); C-norm2 0.007-0.010
    (0.024 at level 8). Cost: t = 74.75 in 30 min against t = 100 in 19 min (2.4 x).
  - Bisection with `narrow_amr16_exc.in`: 0.935 disperses (no accepted surface, lapse back to 0.71, centroid
    26.6 at t = 82). 0.925 (t = 60.3 at the wall limit) and 0.93 (`invalid Boltzmann spatial metric` at
    t = 53.5) have no accepted surface (2139 / 939 searches, iteration_limit) while the minimum lapse falls
    to 0.011 / 0.020 and levels 10 / 11 are in use, with the centroid moving out (5.6 / 4.1): unclassified.
    A fixed `refined_region` at level 9 is released by the adaptive mesh (run amr16zl9 stayed at level 8).
  - Not explained: the fall of M_irr after its peak (0.905 h10g: -16 %; 0.91: -6 %; 0.905 h10: from the
    first find), whether the finder follows an inner surface, and whether 0.925 / 0.93 hold a small horizon
    the seeds (1.2, 4.8) miss.
* Restart chains and small finder seeds (2026-12-03). `momentum-map-tests/stellar/chain.sbatch` carries one
  run over several 30 min gpu-test jobs (Slurm signals the script 150 s before the limit; it submits the next
  link, which starts from the newest restart file; LINKS bounds the chain). Histories of a chained run repeat
  the stretch after each link's last restart file: read them with `jcons/stellar/dedupe.py`. Restart check:
  0.905 (h10g) from its t = 80 file agrees with the uninterrupted run to 3e-14 (relative) over t = 80.25-81.75.
  `<fastflow>/cartoon_small_seeds_0 = n` (opt-in): n extra spherical origin trials of radius
  initial_radius / 4^k while the origin lapse is below cartoon_fast_lapse_0. Deck `narrow_amr16_h10gs.in` =
  h10g + 3 small seeds; tree source-seed.
  - 0.905, h10g, chained to t = 100: 593 of 594 searches accepted from t = 61.05; r_min / dx 15-32;
    M_irr 0.608 -> 0.821 (t = 70) -> 0.689 (t = 88) -> 0.719 (t = 100); photon_Jext 0.2352 of J_0 = 1.0060
    at the end (constant to 1 % from t = 76); exact-J mass and spin at t = 100: M = 0.897, a = 0.958
    (0.979 at t = 88); ext-C2 0.63 -> 0.021. J budget 3.5e-14.
  - 0.925, h10gs: t = 79.75 after five links. No accepted surface (1439 searches). Level 9 from t = 22,
    levels 10-11 at t = 51-53.5; minimum lapse after t = 30: 0.053 at t = 35.5; lapse back to 0.7-0.8 by t = 60 (0.61 at the end),
    centroid 19.5 at t = 75. Dispersal. At level 8 (amr16z) the lapse of this member was 0.011 and falling
    at t = 60.
  - 0.93, h10gs: t = 94.5. No accepted surface (894 searches); minimum lapse after t = 30: 0.060 at t = 35.0, 0.63 at t = 55; centroid
    33.6 at t = 90. Dispersal. At level 8 the run aborted at t = 53.5 with lapse 0.020.
  - So on the gated deck the bracket is 0.905 (collapse) < threshold < 0.925 (dispersal), and the level-8
    results for 0.91 and 0.92 (collapse) are not confirmed at this resolution.
  - Whole-domain C-norm2 of the dispersing runs again grows to 1e4 after t ~ 70 (ext equals whole-domain
    there, no horizon); not explained.
  - Chain inefficiency: a link that advances less than the restart interval (5 in t) writes no restart file
    and its successor repeats it (0.93: two links from file 18).
* Diagnosis of the M_irr dip after formation (2026-12-03, existing data only; figures
  `jcons/centroid/horizon_dip_0905.png`, `horizon_dip_members.png`, script `plot_horizon_dip.py`).
  Verified:
  - Size of the dip (peak to later minimum): 0.88 none (levels 8 and 9); 0.90 -0.6 %; 0.905 -16 % (level 9
    before formation), -20 % by t = 100 with no rise at all (level 8); 0.91 -6.9 %; 0.92 -0.9 %.
  - Not the resolution of the surface: 0.905 (h10g) has 22-32 cells across r_min during the fall, 0.91 has
    21-22. Not excision or floors: the level-8 run without either falls the same way.
  - Not an inner surface: the theta = -0.006 companion surface lies inside with 0.983-0.989 of the area
    throughout, and at level 8 the trials from radius 4.8 return the same surface.
  - The peak is too high rather than the tail too low for 0.91: M(area, exact J) = 1.079 = 1.023 M_ADM at
    t = 70.6, above M_ADM for t = 65.3-78.8, 0.990 M_ADM at t = 100.
  - Constraint state: 0.88 (level 9) has C-norm2 0.007-0.010 and Theta-norm 1e-4 throughout; 0.905 and 0.91
    reach C-norm2 4-9 BEFORE the first find, with the maximum at rho 0.2-0.5, |z| < 0.3 (where the surface
    then forms), and Theta-norm rises to 0.40 / 0.13 at the M_irr peak and decays during the fall.
  - Level 9 lowers C-norm2 of 0.905 by 10-50 for t = 26-41 (0.75 -> 0.07 at t = 41), but it then grows
    back to the level-8 value by t = 47-50 (0.03, 0.27, 1.2, 3.2 at t = 38, 44, 47, 50).
  - Matter during the hover (tmunu snapshots, t = 35-45): an equatorial ring at rho = 0.23-0.27 whose
    half-maximum extent is 1-3 cells (level 8) / 2-4 cells (level 9) along rho and 1 cell along z at both
    levels; its peak energy density is 0.208 / 0.399 at t = 35 and 0.218 / 0.356 at t = 40 (level 8 / 9),
    i.e. it doubles when the cell halves. The ring is at the grid scale at both resolutions.
  Hypothesis (not verified): the unresolved ring sources constraint violation during the long hover of the
  near-threshold members; the horizon forms in that state, its area overshoots, and relaxes as Theta
  decays (kappa1 = 0.02). The dip is therefore not shown to converge away: only two pre-formation
  resolutions exist, and both leave the ring one cell thick. `refine_error_level = 7` stops the photon
  criterion above level 7 while its estimate at level 8 is 3e2-2e3 against a threshold of 0.05.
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

### 2.6 Recovered energy: band count per spatial level

J is exact for any grid, but every energy consumer reads v, and v is only as good as the latitude
resolution of the beams. Two effects add up when a beam spans one or two bands:

* the recovery itself: inside one band [p, p + 1] (dxi units) the state fixes only <xi_h e>, so the mean
  energy is undetermined within [R_p / (p + 1), R_p / p] unless neighbouring bands constrain it (the
  limiter of 2.2 bounds this, it cannot remove it);
* the transport: numerical latitude diffusion moves k between bands, and k carried toward mu = 0 holds more
  energy per unit k (1 / |mu|). The energy state has the mirror image (it loses J). With a pure low-order
  recovery (v0 everywhere, no quartic) the K runs drift as much as with the limited quartic (flat ring,
  uniform 12 bands: +33 % against +36 %; two-level axis SMR, 6 adaptive bands: +20 % against +37 %), so
  this part is not a converter error.

Flat ring (id/ring.adm, mu0 = 0.2, half-width 0.1, tlim 6, 4 ranks), photon_E + escaped_E against the
exact 1e-9 (energy mode is exact), initial / final:

| mesh | bands (adaptive) | K mode, limiter |
|---|---|---|
| 24^2 | 5 x 12 | +11.4 % / +62 % |
| 24^2 | 6 x 12 | +8.4 % / +9.1 % |
| 48^2 | 6 x 12 | +8.4 % / +26 % |
| 24^2, axis block refined (SMR) | 6 x 12 | +8.4 % / +37 % |
| 24^2, axis block refined at t = 1 (AMR) | 6 x 12 | +8.4 % / +36 % |
| 24^2, outer block refined (SMR) | 6 x 12 | +8.4 % / +13 % |
| 24^2 | 12 x 24 | +0.27 % / +0.36 % (max 0.45 %) |
| 24^2 | 24 x 24 | +0.02 % / +0.23 % |
| 24^2, axis block refined (SMR) | 12 x 24 | +0.27 % / +0.22 % |
| 48^2 | 12 x 24 | +0.27 % / +0.17 % |
| 24^2, uniform latitude | 6 x 12 | -15 % / +9.5 % (max 20 %) |
| 24^2, uniform latitude | 12 x 12 | +8.1 % / +36 % |

Size of the limiter (history e_clip_dE and e_pos_dE over photon_E, in %; signed, + adds energy; the value
of largest magnitude with its time, then the value at t = 0 and at the end; adaptive map, 4 ranks, the
non-negative step-1 quotient of 2.2 and the corrected tally; the first version of this table counted the
tally with an extra factor rho, about 10 times too large on this ring at rho ~ 10). The last two columns are
the K-state energy budget at t = 6 (max over t <= 6) and the J budget:

| mesh, ring | bands | bound clip | positivity clamp | E budget at t = 6 | max dJ / J |
|---|---|---|---|---|---|
| 24^2, prograde | 6 x 12 | -12.9 (0.9) / +0.18 / +4.2 | +0.51 (5.7) / +0.001 / +0.33 | -0.33 % (10.8 %) | 1.0e-15 |
| 24^2, both streams | 6 x 12 | -9.1 (0.8) / +0.32 / +7.1 | +0.65 (2.3) / +0.001 / +0.30 | -1.24 % (8.4 %) | 6.7e-16 |
| 24^2, prograde, t <= 12 | 12 x 24 | -0.56 (12) / 0 / -0.56 | +8.3 (12) / +0.14 / +8.3 | +0.13 % (0.20 %) | 1.3e-15 |
| 24^2, axis block refined (SMR) | 12 x 24 | +0.27 (5.3) / 0 / +0.22 | +0.35 (2.7) / +0.14 / +0.18 | -0.01 % (0.20 %) | 1.6e-15 |
| 24^2, both streams | 12 x 24 | +0.13 (3.4) / 0 / +0.06 | +0.25 (1.1) / +0.07 / +0.06 | 0.00 % (0.13 %) | 8.9e-16 |
| 48^2, prograde, t <= 12 | 12 x 24 | +0.56 (8.0) / 0 / -0.02 | +0.37 (1.4) / +0.14 / +0.09 | -0.05 % (0.13 %) | 2.4e-15 |
| 48^2, dpsi = 20 deg, t <= 12 | 12 x 24 | +0.19 (7.1) / 0 / -0.02 | +0.38 (1.3) / +0.14 / +0.11 | -0.18 % (0.18 %) | 3.6e-15 |

At 6 bands the beam is not resolved in latitude: the bound clip removes up to 13 % of photon_E (the
unlimited quartic overshoots and the recovered energy is set by the limiter's bounds), and the energy
budget swings by 10 %. At 12 adaptive bands both limiters stay below 0.6 % of photon_E through t = 6 and,
at N = 48, through the axis passage to t = 12. At N = 24 the clamp grows to 8 % at t = 12 as the ring
passes the axis (negative lobes of the quartic in the nearly empty bands, clamped to zero); the energy
budget of that run is +12 % at its maximum (4.1). Before the step-1 clip the clamp was 1.08 % at t = 0
in every 12 x 24 run, almost all in the mu = 0 band (2.2). Use e_clip_dE / photon_E as the resolution
monitor: above a few % the beams are not resolved in latitude. The table was measured with the one-sided
radial inversion at the axis (before the symmetric axis reconstruction of 2.2).

At 6 bands the drift grows with spatial resolution near the axis (more cells where the latitude advection
rate ~ 1 / rho is large); at 12 adaptive bands it does not. Guidance: K mode needs the adaptive map with at
least 12 bands per hemisphere for beams of this width (about 2.5 bands across the beam's half-width after the
map), on every spatial level; uniform bands need more. The constructor warns below nmu_half = 12. The
energy-mode results at the same grids (photon J drift 2-5 %) are the price on the other side.

### 2.7 Weighted flux reconstruction

Diagnosis (flat ring, N = 24, 12 x 24 adaptive bins, t = 12, per-bin dumps of u from `boltzmann_bins`). The
excess energy of the axis cell is in the transported state, not in the recovery: the low-order energy
u / <w> of the axis cell gives 2.06e-12 against 2.19e-12 from the converter and 3.76e-14 in the energy
state. 78 % of it is in the mu = 0 band (mapped centre mu = 0.07), 83 % of that in one outgoing sector: the
corner where both zeros of the weight w = |mu| rho meet. The amount of state there is small, 0.4 % of the
peak of u, and the energy state has the same relative tail in its own variable (0.4 % of its peak in the
same bin). The transport is linear in what it carries, so its tails are a fixed fraction of the peak of the
transported variable; a tail of u reaching a cell where w is small holds energy u / w, amplified by
w_peak / w_cell = (0.8 x 2.33) / (0.07 x 0.33) = 80 here. The FV4 quartic of u does not know that u must
vanish with w, and the donor caps rectify its ringing (a negative face value reverses the flux, which the
empty donor then cuts), so the tail of an under-resolved beam is pumped toward mu = 0 and toward the axis.

Fix. Along rho and along the latitude the state is k = t q with t the coordinate that vanishes at the zero
of the weight (t = rho, signed across the axis; t = xi_h inside the hemisphere) and q smooth. The face value
is reconstructed as t_f q(t_f), with q the quartic fitted to the weighted means <t q>_s = u_s of the same
upwind five cells the plain reconstruction uses (`WeightedFace`, the node-value counterpart of
`WeightedInverse`; both share `WeightedFit`). The reconstructed k is a quintic that vanishes at t = 0. It is
linear in u with weights that depend only on the face index and the upwind side:

* radial: by global face index (the same on every level) and side, cells face - 3 + side .. face + 1 + side;
  for faces 1-3 the stencil crosses the axis and reads the axis ghosts with signed t, the convention of the
  symmetric axis reconstruction (2.2, same parity argument). Face 1, outward side: (-1, 14, 94, 14, -1) / 60;
* latitude: by band and side, the stencil slid into the hemisphere as before; in the retrograde hemisphere
  the weights are those of the mirrored face with the cells reversed. They go in the (band, side, cell) table
  the theta rule uses (never both: the state requires latitude = mu or adaptive);
* far from the zero the weights tend to the plain ones, (2, -13, 47, 27, -3) / 60, as 1 / face: maximum
  difference 3.2e-2, 7.9e-3, 2.0e-3 at face 16, 64, 256. Both are fifth-order face values, so the formal
  order is unchanged.

The product rule (`Product`, `PolarFlux`), the psi reconstruction, the caps and everything else are as
before. A tail of the scheme is now a tail in q, i.e. of the size the energy state has, instead of in k.
Not weighted: the transverse covariance terms of the product rule and the prolongation of u at level
boundaries (both still act on k). Unit test (tst/unit/boltzmann/angular_momentum_converter.cpp): the weights
reproduce t_f q(t_f) for every quartic q on faces 1-256, both sides, to 1.2e-14, and approach the plain
weights at the rate above. Results in 4.1; cost in 3.

### 2.8 Mesh refinement criteria

Regridding acts on u (k in the K state) with the flux-form operators: restriction is the mean of the four
children, prolongation (`ProlongOrdinatesFourth`) adds deviations that sum to zero, scaled by one common
factor where a child would go negative. Both keep sum u, so J is exact through a regrid in the K state as
long as the parent mean is not negative. Verified on the flat ring (4 -> 28 blocks, two refinements,
`momentum-map-tests/jcons/amr_flat.in`): J + escaped J constant to 1e-16 of J.

`photon_torus` runs take their flags from `<amr_criterion> method = user`:

* `<z4c_amr> method = chi_truncation` alone when no photon threshold is set;
* with `boltzmann/refine_energy > 0` the peak-energy flag (`FlagEnergy`): a block is raised to
  `refine_level` (or the finest level above `refine_energy_deep`) by its peak energy density alone, however
  smooth the radiation is;
* with `boltzmann/refine_error > 0` the truncation flag (`FlagTruncation`, new, off by default). The
  sensor is the one chi uses (`z4c::ChiDerivativeTruncationError`: seven-point estimates of the D5 and D6
  terms of fourth-order differences, made dimensionless by a fixed length), applied in rho and in z to the
  Eulerian photon energy density (moment 6, regular on the axis) of the active cells, in units of the
  global peak density and of `refine_error_length`. Stencils whose seven samples all lie below
  `refine_error_floor` (default 0.01) of the peak are skipped, so tails never flag. A block is refined
  while its largest error exceeds `refine_error` and its level is below `refine_error_level` (default: the
  finest), which is the cap that keeps the radiation from being refined as far as the metric. The
  threshold scales as (`refine_error_reference_nx1` / nx1)^4 like `chi_error_reference_nx1`.

The flags combine as: refine if either sensor asks; a block is released only if the metric sensor asks
for it and the photon error is below `refine_error` times min(`refine_error_derefine_factor`,
`refine_error_parent_derefine_factor` / 16) (defaults 0.25, 0.25: 1 / 64, the parent of a smooth
fourth-order field has 16 times the error). Without `<z4c_amr>` the photon flag releases on its own.

Axis rule (`refine_axis_uniform`, default true with `refine_error`): the weighted flux of 2.7 does not
cover the prolongation at level boundaries, so the blocks touching the axis whose peak density exceeds
`refine_axis_floor` (default `refine_error_floor`) of the global peak follow the finest of them, one level
per regrid, and are released only when all of the finest ask for it. `refine_report = true` prints, at
each check, the peak and per level the largest error and the number of blocks / asking / kept
(`PHOTON_REFINE`). Parameters are read only when `refine_error` is present in the deck. Why this sensor and
not the alternatives: the recovery limiters (K state only) measure the angular and axis resolution of the
recovery, not the spatial truncation, and |grad E| h / E is first order, so it keeps asking on a ring
edge that is already resolved to fourth order. Results in 4.1.

Lapse-scale criterion, `<z4c_amr>/lapse_log_gradient = g` (opt-in, added 2026-12-04; `lapse_gradient_floor`,
default 0.01). With S = h |grad alpha| / max(alpha, floor), maximised over the block's points outside
`horizon_mask_scale` R(theta) of an accepted surface, a block refines while S > g (up to `max_ref_lev`) and
is not released while S > 0.4 g. It runs after the chi and photon criteria and before the horizon size
limits (`RefineLapseScale`), prints `LAPSE_REFINE time scale threshold refine keep` at each check, and does
nothing when the key is absent (energy mode bit-identical: `bitid-lapse` against `bitid-base`).
Why: the chi criterion above level `deep_level` ignores the chi < `deep_chi_min` core, the horizon floor
needs an accepted surface, and the photon criterion follows the radiation only. In the radius-12 member
J/M^2 = 0.925 (deck `torus12_h10gs.in`) the photon criterion took the centre to level 13 at t = 51.5; when
the radiation left, the mesh fell back to level 11 while the lapse minimum went from 0.169 to 0.016 in a well
2-4 cells wide, and the run aborted at t = 52.78 (`invalid Boltzmann spatial metric`, no accepted surface).
Deck `torus12_h10gl.in` = `torus12_h10gs.in` + `lapse_log_gradient = 0.1` (10 cells per e-fold of the
lapse) is the deck of the threshold search from 2026-12-04 on. Status (verified 2026-12-05 on J/M^2 = 0.925
restarted from t = 50 with `-r <rst> -i <deck>`): the lapse criterion prevented the t = 52.78 mesh-loss
abort; the run passed t = 52.78 at levels 12-15 and reached t = 56.25 (min lapse 3.58e-3, `LAPSE_REFINE`
scale 0.243 at t = 56.16). However, once any single origin block refines to level 14-15 (via `chi_truncation`
+ `deep_log_gradient = 0.1` or `lapse_log_gradient = 0.1`), `boltzmann/refine_axis_uniform = true` propagates
that finest level to all lit axis blocks (44-88 blocks at L15 in 0.925, 56 in 0.91875), shrinking dt to
2.0-2.2e-5 and forming a narrow axial refinement needle (`rho <= 0.0176` at L14).

Diagnosis of persistent `pointwise_expansion` rejections on near-threshold members (`<fastflow>/cartoon_expansion_report_0`,
opt-in diagnostic added 2026-12-05, energy mode bit-identical to `bitid-base`; tested on 0.9125 and 0.925
restarted from t = 55.0 on StellarAI `gpu-test`):
* Resolution across the candidate horizon is NOT under-resolved by the 10-cell rule (verified from `tmunu`
  block geometry): 0.925 at t = 55.0 has L12 (`dx = 0.00195`) covering `rho <= 0.0703, z <= 0.352` (28.5 cells
  across `R_eq = 0.0556`, up to 114 cells near the pole); 0.91875 at t = 52.5 has L11 (`dx = 0.00391`) covering
  `rho <= 0.141, z <= 0.563` (30.6 cells across `R_eq = 0.1194`); 0.9125 at t = 55.0 has L10 (`dx = 0.00781`,
  20.1 cells across `R_eq = 0.1569`).
* In 0.925 over t = 55.10-55.20, **0 of 299** reported candidates (`lmax = 24, ntheta = 56`) and **0 of 150**
  (`lmax = 40, ntheta = 96`) have negative `ingoing_expansion`: `in_exp = +6.9` to `+8.4` (`scaled_in = +2.2`
  to `+2.7`). With `lmax = 40`, all 291/291 validation angles pass `pointwise_expansion` at t = 55.1083
  (`dres = 2.00e-4`, max `|scaled| = 3.57e-3 < 6.0e-3`), and the candidate is immediately rejected for
  `ingoing_expansion`. Thus the 0.925 candidate at t = 55.1-55.2 is NOT a future-trapped apparent horizon
  (contrast 0.9125, where `in_exp` flips from `+3.95` at t = 55.156 to `-3.00` at t = 55.180 and `-3.14` at
  acceptance t = 55.6253).
* When `dres < 1e-3`, `pointwise_expansion` failures in both 0.9125 and 0.925 peak at the prolate pole
  (`theta = 0` or `0.006 deg`, outside the Gauss-Legendre collocation nodes), amplified by the length ratio
  `2 M_irr / R_mean = 3.7-5.1` used in `M0ExpansionFailure` relative to `R_mean` in `direct_residual`. Raising
  `lmax` from 24 to 40 reduces `dres` by ~3.5x (`3.03e-4 -> 8.73e-5`) and polar overshoot by ~2x.

### 2.9 Axis closure of the cartoon Z4c evolution (scalar quotient)

Not part of the transport scheme, but found with it: the radius-12 runs (section 2.3) develop an oscillation
on the symmetry axis in vacuum (z = 3-10 from t = 23.5, confined to the first four vertex layers, Hamiltonian
constraint up to 2.5e4 pointwise), which the metric refinement criterion then chases to level 11.

Cause (verified in flat space, 2026-12-04). The vertex-centred closure (`src/z4c/cartoon_derivatives.hpp`)
evaluated the scalar identity d_y d_y f = (1/rho) d_rho f in layers 1-4 from a three-node polynomial fit in
s = rho^2 (nodes i-1, i, i+1). With the telegraph lapse this has a growing mode confined to those layers.
Test: Minkowski plus position-hashed noise of 1e-8 in chi, Khat, Theta, alpha (`problem/noise_amplitude`,
opt-in, in `z4c_vc_minkowski` and `boltzmann_ring`), production gauge, `diss = 0.1`, SSPRK(10,4), rho in [0, 4],
z in [-2, 2] periodic, dx = 1/16 (`momentum-map-tests/jcons/axis/mink.in`, `scan.sh`). Growth rate of
sqrt(C-norm2) per unit time over t = 8-16:

| variant | rate |
|---|---|
| production closure, dt/dx = 0.25, 0.125, 0.0625 | +0.57 (same at all three) |
| `diss = 0.4` | -0.10 |
| telegraph lapse off | -0.10 |
| shift off; `damp_kappa1 = 0` | +0.58; +0.57 |
| fits in 0 layers / 1 / 2 / 4 / 8 layers | -0.09 / +0.93 / +0.43 / +0.57 / +0.56 |
| fit kept only in: scalar second | +0.56 |
| fit kept only in: vector first, tensor first, vector divergence, vector second, vector mixed, tensor second, tensor mixed (each alone) | -0.10 each |
| scalar quotient, all other fits kept (the fix) | -0.08 (C-norm2 5e-8 -> 3e-12 by t = 35) |

The rate does not depend on the time step, so it is an instability of the spatial discretisation; in the
production runs it is held near neutral only while dt/dx is about 0.5 (growth 1.0-1.1 per unit time there
against 1.75-2.8 at dt/dx = 0.2-0.25). The mode is smooth along z and carries Khat, Theta and the traceless
A (A_rhorho = A_phiphi = -A_zz/2 on the axis). A reduced linear model with only alpha, K and the telegraph
field (`jcons/axis/telegraph_model.py`) is stable with either closure, so the mode needs the full system; it
was not reduced further analytically.

Fix: the plain quotient `ActiveFirst(rho, f) / rho` in all layers. For an even scalar the centred difference
through the parity ghosts has an error odd in rho, so the quotient keeps the order. Measured on
f = exp(-rho^2/2) cos(1.3 rho), error at layers 1-4, dx = 1/32: quotient +4.40e-6, +4.37e-6, +4.33e-6, +4.28e-6
(4th order, continuous with the bulk); fit -1.1e-6, -5.5e-6, -1.3e-5, -2.3e-5. The fits of the vector and tensor
quotients are unchanged. This changes the metric evolution of every vertex cartoon run. Energy-mode
transport on a fixed metric is bit-identical to the base build (`bitid-base`, both histories). Cluster
verification on StellarAI (tree `source-axis`, tag `h10gax`, 2026-12-04): J/M^2 = 1.0 disperses cleanly to
t = 80 with axis constraint < 1 and max level 9; 0.5 and 0.8 horizons are unchanged with exterior constraint
norm < 0.4.

## 3. Cost

Removes the d = 4 flux pass (one of five) and the a[4] characteristic evaluations; the step bound loses the
|a4| term, so the step can only grow. Adds the recovery (step-1 quotient over cells + 3 radial / 1 z ghost
layers x bins, step-2 inversions and limiter over cells + 1 ghost layer x bins; about 40 ms at N = 48,
12 x 24 bins, serial, i.e. about 1.3 FV4 phase-space flux passes). It runs once per step without
back-reaction (the accepted state; the run-task stages keep the last v because their moments feed nothing),
on a prescribed or an evolving metric, and ten times per step with back-reaction on an evolving metric
(2.2). On an evolving metric K mode also skips the retabulation of an unchanged adaptive map that energy mode
does at every stage (the table does not depend on the metric). Arrays: v, the step-1 quotient P and the
per-band smooth weight (the last cached until map, metric or mesh change), plus the per-band weight ratio
table for the adaptive map; `source` and a[4] shrink to one element. Energy mode allocates nothing new and
does no new work. The limiter tally is reduced into a device View and copied to the host only by RingHistory.

Measured (serial, flat ring, adaptive map, per-step wall time from cycle 2 on, two reps each):

| configuration | energy | K | K / energy |
|---|---|---|---|
| N = 48, 12 x 24, prescribed metric | 4.228 / 4.226 s | 3.873 / 3.869 s | -8.5 % |
| N = 24, 6 x 12, prescribed metric | 0.328 / 0.328 s | 0.304 / 0.304 s | -7.3 % |
| N = 48, 12 x 24, evolving metric, no back-reaction (8 steps) | 4.563 / 4.558 s | 4.073 / 4.075 s | -10.7 % |
| N = 48, 12 x 24, evolving metric with back-reaction (8 steps) | 4.559 / 4.552 s | 4.451 / 4.448 s | -2.3 % |

Kernel profile of the back-reacting case (Kokkos-tools timer, 8 steps): the recovery runs 82 times (10 per
step plus Synchronize and the first stage after the driver's initial ADM conversion), 3.3 s of 33.8 s of
kernel time; the flux (9.7 s against 11.5 s) and angular characteristics (9.4 s against 10.8 s) savings and
the skipped map retabulations (68 against 96 calls, 4.4 s against 5.1 s) outweigh it. Before the lazy
recovery used the metric epoch and the map skip, that case ran 89 recoveries and took 4.61 / 4.59 s per step
(+1 %), so K mode was cost-neutral there; it is now slightly cheaper. Without back-reaction the recovery runs
10 times in 8 steps (0.4 s).

Weighted flux reconstruction (2.7): two more small tables and a table read in place of the integer weights
of the rho and latitude reconstructions. Serial flat ring, K state, per-step wall time from cycle 2 on, two
reps, plain / weighted: N = 48, 12 x 24: 3.810, 3.797 / 3.807, 3.781 s; N = 24, 6 x 12: 0.3060, 0.3051 /
0.3060, 0.3061 s. No measurable cost.

GPU round-off-preserving pass (commit `3e0bfcaf0`, 2026-12-05): four changes preserving energy-mode
bit-identity and K-mode behaviour to round-off: (1) `FluxesFourth` (`transport_fourth.cpp`) switches its
4D CUDA `MDRangePolicy` from default `Iterate::Left` to coalesced `Iterate::Right` with tile `{1,1,4,32}`
and runs `parallel_for` instead of `parallel_reduce` on intermediate RK stages (`1..nexp_stages-1`), where
flux diagnostics are overwritten before `RingHistory`; (2) `CartoonM0FastFlow::SampleNativeAdm`
(`cartoon_m0_fastflow.{hpp,cpp}`) reuses persistent device/host views (`WithoutInitializing`), zeros unused
rows in-kernel, accumulates in registers, hoists `MakeVertexCenteredDerivativeProvider` outside the
`(a,b,d)` loops, and calls `MPI_Allreduce` directly on the `LayoutRight` host mirror; (3) `FormEnergyState`
(`angular_momentum.cpp`) adds explicit CUDA tile `{1,1,4,32}`; (4) `Update` (`transport.cpp`) and
`GeometryAndStress` (`boltzmann.cpp`) restrict K-mode outflow flux reductions to 1-cell outflow boundary
strips (skipping ranks with no outflow blocks), add coalesced CUDA tiles on excision reductions, and use
`parallel_for` for `FV4 native vertex stress` on intermediate RK stages.

Measured on StellarAI (8x B200, `gpu-test`, 30 cycles restarted from `t = 55.0`, `torus12_h10gl.in`,
baseline `source-axis` job 78364 vs `source-perf` job 78377):

| benchmark (30 cyc from t = 55.0) | baseline total / steady-state | `source-perf` total / steady-state | speedup (total / steady) | zc/s (base -> perf) |
|---|---|---|---|---|
| `0.925` L15 (223 blocks) | 19.56 s / 0.521 s/cyc | 12.98 s / 0.302 s/cyc | 1.51x / 1.72x | 1.404e5 -> 2.115e5 |
| `0.9125` L10 (139 blocks) | 11.33 s / 0.336 s/cyc | 6.08 s / 0.174 s/cyc | 1.86x / 1.93x | 1.272e5 -> 2.370e5 |

Synchronised Kokkos-Tools kernel profile (`KP_SYNC=1`, 20 cycles on `0.925` L15): summed kernel time fell
from 15,342.7 ms (wall 19,000 ms) to 8,754.5 ms (wall 12,228 ms). Main reductions: `FV4 phase space flux`
5,739.1 -> 2,153.8 ms (`FOR` 1,542.5 ms + final-stage `RED` 611.3 ms; 2.66x), `MOTS native cubic samples`
+ copies ~3,400 -> ~1,045 ms (3.25x), `boltzmann integrated outflow fluxes` 222.0 -> <44 ms. Remaining top
kernels: `FV4 phase space flux` (2,153.8 ms, with final-stage `RED` at 5.46 ms/call vs `FOR` 1.53 ms/call),
AMR comm/prolongation (`RecvBuff + ProlCC + ProlCCSame + SendBuff`, 1,082.3 ms), `MOTS` (1,045 ms),
`RED: angular momentum energy` (806.0 ms, barely changed from 821 ms), `FOR: FV4 angular characteristics`
(710.6 ms), `FOR: boltzmann cell moments` (468.2 ms).

Verification of `3e0bfcaf0`: local energy mode is bit-for-bit identical to `runs/bitid-base`
(`flat.user.hst`, `flat.z4c.user.hst`); local K mode preserves `max |dJ/J0| = 1.23e-15`. On the 8-GPU
benchmarks (`base` vs `perf`): `0.9125` has 0 columns > 1e-14 in `torus.z4c.user.hst` and
`torus.cartoon_m0_horizon_0.txt` (`label/acc_diff = 0`) and max relative diff 4.17e-16 in `torus.user.hst`;
`0.925` has max relative diff 2.83e-16 in `torus.z4c.user.hst`, 1.85e-12 in `clip_mu` (`e_pos_n` differs by
1 of 5.3M cells) in `torus.user.hst`, and `label/acc_diff = 0` in `horizon_0.txt` (1e-5 to 3e-5 relative
diff on unconverged `iteration_limit` candidates).

## 4. Tests

1. Flat space, fixed metric, torus ring, single and multi-rank, single level and two levels (static
   refinement of the axis block or of an outer block, and deterministic AMR):
   |Q(t) - Q(0) + escaped| / Q(0) at round-off for 10^3 steps (in the repository:
   tst/unit/boltzmann/evolution.py `angular_momentum`, both streams on a two-level static mesh, asserts
   < 1e-13 with more than 10 % of Jz escaped); energy L1 against the exact straight-ray
   reference (flat_reference.py) converges at 4th order before the pole passage, comparable to the energy
   state.
2. Kerr beam on a fixed curved metric (non-zero redshift): Q exact, energy accurate.
3. Regression: conserved = energy reproduces the present results bit for bit.
4. Restart in K mode reproduces a continuous run bit for bit; a mismatched restart aborts.
5. Dynamic narrow-beam member (E_gamma = 1, J/M^2 = 1, w = 2.6, dpsi = 10 deg, dmu = mu0/4): photon J
   drift (energy state lost 2.8–3.2 %), constraints, minimum lapse, step count and time per step against
   the energy state at equal resolution.

### 4.1 Results

Local flat ring (fixed Minkowski metric, 12 x 24 adaptive bins, 4 ranks, t = 12; momentum-map-tests/jcons,
plot_validation.py, figures jcons_budget.png and jcons_convergence.png). Budgets photon + escaped:

| case, N = 48 | J budget, energy state | J budget, K state | E budget, K state (max) |
|---|---|---|---|
| prograde ring | 3.0e-3 | 3.6e-15 | 1.15 % |
| both streams | 1.8e-3 | 4.0e-15 | 0.22 % |
| dpsi = 20 deg beam | 3.0e-3 | 3.1e-15 | 1.26 % |
| two-level SMR (axis block) | 2.7e-3 | 8.0e-15 | 0.91 % |

The energy state keeps E to 1e-10 and the K state J to round-off; each loses the other at truncation
level. The energy state's J error is 1.35 / 0.40 / 0.30 % at N = 24 / 36 / 48. K's energy-budget error
accumulates where the ring passes the axis (t = 7-11); with the one-sided axis inversion it was 12.4 / 3.40 /
1.15 % (third order). Part of that was recovery, not transport (an earlier statement here said otherwise): the
one-sided quartic overshot in the axis cell, and the positivity clamp of its negative lobes added energy. With
the symmetric axis reconstruction (2.2) it is 8.33 / 2.52 / 1.11 % (orders 2.9, 2.8) and the clamp's maximum
over t <= 12 falls from 8.3 to 0.56 % of photon_E at N = 24 (1.99 -> 0.36 % at N = 36, 0.37 % at N = 48). The
rest is transport: numerical diffusion carries k = |mu| rho e into the axis cells, where each unit of k holds
energy ~ 1 / rho_c (the radial counterpart of the mu = 0 band in latitude). At t = 12, with the ring at the
axis, the axis cell's Eulerian energy density is 0.62 of the peak (one-sided 0.82; energy state 0.013) at
N = 24 and 0.051 (energy state 0.0019) at N = 48: still in excess, and converging. (The one-sided run with a
radial bound of the axis cell, removed since, gave 8.31 / 2.48 / 1.11 %, with that bound clip removing up to
6.7 % of photon_E.) 
With the weighted flux reconstruction of 2.7 (runs wf-*; the numbers above are the plain reconstruction with
the symmetric axis recovery, runs sym-*), same decks, t <= 12:

| N | E budget max, plain | weighted | axis-cell E / peak at t = 12, plain | weighted | energy state | max dJ / J, weighted |
|---|---|---|---|---|---|---|
| 24 | 8.33 % | 1.86 % | 0.62 | 0.084 | 0.0125 | 1.4e-15 |
| 36 | 2.52 % | 0.50 % | 0.110 | 0.011 | 0.0038 | 2.2e-15 |
| 48 | 1.11 % | 0.35 % | 0.051 | 0.0010 | 0.0019 | 2.9e-15 |

The K state's energy error is now 1.2-1.4 times the energy state's J error (1.35 / 0.40 / 0.30 %); with the
plain reconstruction it was 3.7-6.3 times. At N = 48 the axis cell holds less than the energy state's. The limiter tallies fall as well (N = 24: bound clip
0.52 -> 0.17 %, clamp 0.56 -> 0.42 % of photon_E). Other cases at N = 24, t <= 12, weighted: both streams
0.38 % (the retrograde hemisphere stays the 3/7 mirror image of the prograde one to 3e-7, the spread of the
initial data); two-level SMR of the axis block 0.90 %, J to 4.0e-15 (at t <= 6: 0.31 % against 0.20 % plain,
so not an improvement before the axis passage). Energy mode is bit for bit the base build (history and
binary dumps, 15 steps, 2 ranks), and tst/unit/boltzmann/evolution.py `angular_momentum` passes with the new
default (residual 5.2e-15 on 1 rank, 3.3e-15 on 4).

L1(rho E) against the exact straight-ray solution at t = 12 (plain reconstruction):
energy 0.160 / 0.113 / 0.100, K 0.254 / 0.160 / 0.118 (N = 24 / 36 / 48); with 12 x 24 bins held fixed both
are limited by the angular grid at this time (orders 0.4-1.1). Angular sweep at N = 24: nmu_half 6 / 12 / 24
gives K energy error 46 / 12 / 12 %, energy-state J error 8.7 / 1.4 / 1.2 %.

StellarAI (8 GPUs, gpu-test, Delta psi = 10 deg, J/M^2 = 1 member, adaptive 24 x 48 bins, tlim 40,
timestep_floor 1e-6):

| state, occupancy | J budget at t = 40 | photon_E / E0 | cycles | wall |
|---|---|---|---|---|
| energy, intensity | -2.76 % | 0.832 | 3745 | 560 s |
| energy, content | -2.76 % | 0.831 | 1865 | 279 s |
| K, v (first version) | +2.7e-14 | 0.849 | 7556 | 1112 s |
| K, intensity (u / <w>) | +2.0e-14 | 0.849 | 5678 | 813 s |
| K, content | +8.7e-15 | 0.849 | 2562 | 368 s |
| K, content, with the step-1 clip (5da918688) | +8.7e-15 | 0.849 | 2571 | 370 s |

| K, content, symmetric axis recovery (1bc92018f) | +8.9e-15 | 0.849 | 2554 | 368 s |

The cost per cycle is the same (0.14-0.15 s); the step count is the whole difference. occupancy = content
changes nothing but the step (photon_E, J and the constraints agree with the intensity runs to 3 digits).
Constraint norms at t = 40 (torus.z4c.user.hst): C-norm2 8.36 (K) against 7.68 (energy), H-norm2 2.17
against 2.34. The step-1 clip changes the GPU run only in the fourth digit (photon_E 0.8491, C-norm2 8.357);
its limiters stay below 0.3 % of photon_E (clamp max 0.28 %, bound clip max 0.08 %, corrected tally).
The symmetric axis recovery alone did not bring the K run closer to the energy run: minimum lapse 0.1018 at
t = 22.3 (one-sided 0.1015; energy 0.1036 at 21.8), lapse at t = 40 0.535 (0.535; 0.588), C-norm2 8.54 (8.36;
7.68), H-norm2 2.27 (2.17; 2.34); the clamp maximum fell from 0.28 to 0.15 % of photon_E. The Eulerian energy
density on the axis is 60-270 times the energy run's for t = 15-30 (one-sided: up to 3800 times), and the
photon energy in the slice at t = 30 is 1.043 against 0.978. That is the transport defect of 2.7.

With the weighted flux reconstruction (13e52b519, job 74873, same settings): J budget +6.9e-15, photon_E / E0
0.845, minimum lapse 0.1031 at t = 22.0, lapse at t = 40 0.560 (about half of the gap to the energy run's 0.588
closed), C-norm2 8.42 (maximum over the run 31.4 against 35.4 plain and 32.9 energy), H-norm2 2.37, 2032 cycles
in 293 s (plain 2554 / 368 s; energy 1865 / 279 s). Axis energy density over the energy run's: 4-19 times for
t = 10-40 (plain 11-274 times); slice energy at t = 30 1.025; <sqrt(g_phiphi)>_E at t = 40 3.95 (plain 3.81,
energy 4.03). Limiters: bound clip max 0.044 %, clamp max 0.12 % of photon_E.

J/M^2 = 0.5 member (mu0 = 0.0483, M_ADM 1.0542, same grid and settings, occupancy = content): both states form
an apparent horizon (first found at t = 17.4 energy / 17.8 K; at t = 24 horizon mass 0.999 / 0.997, spin
0.566 / 0.558) and both abort at t = 24.1 with the device assert `invalid Boltzmann spatial metric`, so the abort is not a property of the K
state. Up to t = 24 the energy state's J budget is +14.0 %, the K state's 4.7e-15; photon_E / E0 1.118 against
1.200; the K clamp reaches 3.9 % of photon_E; cycles 1089 against 1386. With the weighted flux reconstruction (job 74954): J budget 4.0e-15,
photon_E / E0 1.142, clamp maximum 2.7 %, 1208 cycles, horizon first found at t = 17.9, mass 0.996 and spin
0.559 at t = 23.9, C-norm2 at t = 24 0.093 (plain 0.168, energy 0.012); slice energy at t = 20 1.030 (plain
1.093, energy 1.034), axis energy density 1.2 times the energy run's at t = 20 (plain 1.6). The abort is inside
the horizon (the tetrad degenerates near the puncture) and is accepted.

Reading of the horizon numbers: the finder's `spin_z` is the horizon angular momentum J_h, so every "spin"
quoted in this section is J_h; the dimensionless spin is J_h / M_h^2 (M_h the Christodoulou mass). At the last
accepted find, for J/M^2 = 0.5 / 0.6 / 0.7 / 0.8 (M_ADM = 1.0542): a_h = 0.564 / 0.681 / 0.794 / 0.898 (at the
first find 0.594 / 0.720 / 0.850 / 0.929), M_h / M_ADM = 0.944 / 0.944 / 0.950 / 0.962, J_h / J_ADM = 1.006 /
1.012 / 1.024 / 1.039. J_h above J_ADM, with the photon J conserved to round-off, is an error of the
quasi-local measure (or of the surface) of up to 4 %, growing with spin. The same holds for the 0.9 candidate
(J_h / M_h^2 = 0.955-0.993). Plot: momentum-map-tests/jcons/centroid/plot_horizon_spin.py.

J/M^2 = 0.8 with nine levels (chi 0.002, photon flag capped at level 7, an extra level-7 box on the initial
ring rho = 7-13, z < 2.2; jobs 75857 / 75858 with refine_error 0.05 / 0.003, to t = 50, 3268 cycles, 592 s, 43-124
blocks, level 8 from t = 11.8): horizon first found at t = 24.8 (eight static levels: 28.9); at t = 49.8 M_h =
1.0027, J_h = 0.8926, a_h = 0.888 (0.890 at t = 40.1), M_h / M_ADM = 0.951, J_h / J_ADM = 1.004 (1.0001 at the
first find), finder residual 2e-5; C-norm2 0.003 at t = 50 (maximum 0.18; eight levels 0.24 at t = 40), J budget
1.2e-14. So the J_h excess of the eight-level runs is resolution error of the horizon measurement, as argued.
The two photon thresholds agree to 3 digits (a_h 0.8878 / 0.8875). The photon sensor on the level-7 ring reads
0.005-0.012 (0.06 / 0.11 on levels 5 / 6): the initial ring is resolved at dx = 0.0625 and not at 0.25. Which
of the two changes (ring resolution, ninth level) moves the horizon time by 4 was not separated.

J/M^2 = 0.9 with the same nine-level, refined-ring deck (job 76025 to t = 70, 755 s; continued from the t = 70
restart file to t = 100, job 76031, 345 s: first restart on StellarAI and with AMR, header 3.7 MB, histories
continuous). The finder makes two searches at every find, the zero-expansion surface (the apparent horizon,
`*_horizon_0.txt`) and from it a surface with r Theta = `cartoon_inner_target_0` = -0.006 (`*_inner_0.txt`,
never promoted). The horizon is accepted at every find from t = 63.5 (62 in a row), the inner surface from
t = 75.4 (43 of 51). Accepted horizon at t = 63.5 / 70 / 83 / 99.7: M_h 1.080 / 1.044 / 1.022 / 1.019, J_h
1.152 / 1.046 / 0.974 / 0.964, a_h 0.988 / 0.959 / 0.933 / 0.928 (0.926-0.928 from t = 87), narrowest
radius 0.15 / 0.20 / 0.28 / 0.31. At t = 100: M_h / M_ADM = 0.967, J_h / J_ADM = 0.964 with 0.0099 of J still
outside (J_ADM = 1.0002), so J_h is 2.7 % low there after being 15 % high at the first find: the early values
are not usable and the late spin is good to a few per cent. Minimum lapse 0.0011, C-norm2 0.21 at t = 100
(maximum 1.35), J budget 2.6e-14. So 0.9 collapses, later than the earlier runs could certify; in the two
earlier 0.9 runs (eight levels; nine levels without the ring box) both searches failed throughout.

Five more members with the same nine-level, refined-ring deck to t = 100 (jobs 76049-76053; data generated at
M_ADM = 1.05432-1.05435). J budget round-off (1.4e-14 to 3.0e-14) in all five.
- 0.88: clean to t = 100 (1179 s). Zero-expansion surface from t = 43.1 (a_h = 0.970, M_h = 1.003, mean radius
  0.25), inner surface from t = 48.2. Settled: a_h = 0.9333 at t = 99.6 (0.9335 at t = 84), M_h / M_ADM = 0.954,
  J_h / J_ADM = 0.965. C-norm2 0.017 at the end (maximum 0.25). Its late spin (0.933) is above that of 0.9
  (0.928): the two differ by less than the few-per-cent accuracy of either.
- 0.91: surface accepted from t = 54.8 (a_h = 0.748, M_h = 0.862), M_h = 0.999, J_h = 0.688 at t = 65.0, where the
  run stopped on the spatial-metric assertion. 0.92: accepted from t = 56.3 with M_h = 0.449, a_h = 0.490;
  M_h = 0.466, a_h = 0.627 at t = 61.9, same stop. In both, C-norm2 was already large before any horizon
  (1.45 and 12 at t = 44.8; 9 and 18 at the first find), with the maximum at r < 0.5 where the horizon later
  appears; at the end the maximum is inside the horizon (r = 0.45 against minimum radius 0.61; 0.19 against
  0.24). 0.9 shows the same pattern at a lower level (1.0 at t = 60, horizon at 63.5, 0.21 at t = 100). These
  two horizons are not confirmed: they form out of a strongly constraint-violating centre and are unlike their
  neighbours (M_h = 0.45 against 1.0).
- 0.94 and 0.96: no horizon. Minimum lapse 0.072 at t = 34.3 and 0.086 at t = 24.0, then back to 0.7 by
  t = 50: a bounce. C-norm2 reaches 17 (0.94, t = 37) and 16 (0.96, t = 33) during the bounce near r = 0.55 and
  1e4 later on the axis (z = 3-5), while the mesh grows to 526-637 blocks; 0.94 stopped at t = 82.8 on
  `max_nmb_per_rank`, 0.96 was cut at t = 68 by the job limit. The bounce is the observed outcome but the
  post-bounce state is not a solution of the constraints.
- 0.89 and 0.905 (jobs 76067, 76068; both reach t = 100, 1157 s and 1119 s). 0.89: clean; zero-expansion
  surface from t = 47.2 (a_h = 0.966, M_h = 1.016, mean radius 0.27), inner surface from t = 52.5; a_h =
  0.900-0.902 from t = 71 to 100, M_h / M_ADM = 0.951, J_h / J_ADM = 0.916; C-norm2 0.028 at the end (maximum
  0.45 at t = 40). 0.905: surface accepted at t = 55.1 (a_h = 0.889, M_h = 0.917), but M_h then falls (0.931
  at t = 59, 0.896 at t = 67, 0.705 at t = 97.8), every search from t = 67 to 97.8 is rejected, the inner
  surface is never accepted, and C-norm2 grows to 235 at t = 100 with its maximum at rho = 0.5, outside the
  surface (mean radius 0.18-0.23). Not a valid horizon.
Formation and late spins of the clean nine-level runs (first find / settled): 0.80: 0.917 / 0.888; 0.88: 0.970
/ 0.933; 0.89: 0.966 / 0.902; 0.90: 0.988 / 0.928. The settled values are not monotonic: scatter about 0.015.
First finds are timed to 0.7 (finder every 50 cycles; a search costs 0.06-0.13 s, 0.7-1.6 % of the wall time,
so every 10 cycles would cost 4-8 %), and that of 0.90 has M_h > M_ADM.
Threshold-search machinery (all opt-in keys; deck `jcons/amr/narrow_amr16.in`, 16 levels allowed, initial
refinement unchanged): `<z4c_amr>/horizon_mask_scale = 0.8` (chi and photon truncation criteria, and the
photon peak, ignore r < 0.8 R(theta) of the accepted surface); `deep_level = 8`, `deep_log_gradient = 0.2`,
`deep_chi_min = 0.0625` (above level 8 a block refines only if S = h |grad ln chi| > 0.2 over points with
chi >= 1/16 outside the mask, released below 0.08); `horizon_cells_max = 24` (no cells below minimum horizon
radius / 24); `<fastflow>/find_interval_0 = 10`, `cartoon_fast_interval_0 = 2`, `cartoon_fast_lapse_0 = 0.05`;
`<boltzmann>/history_centroid` (cen_R, cen_g, cen_E, cex_R, cex_g, cex_E = sums of E sqrt(g_phiphi),
E g_phiphi, E over proper volume, whole domain / outside the horizon).
- Why the gate: with an 11-level cap and no gate, chi_truncation took 0.88, 0.90 and 0.905 to the cap (level
  10) by t = 15-17, before any horizon; the photon estimate grows with refinement there (0.39 / 29 / 365 at
  levels 8 / 9 / 10). Calibration of S at level 8 on the nine-level runs: 0.12-0.155 for 0.88 and 0.90 (0.131
  steady after formation), 0.12-0.147 for 0.905, 0.17 (t = 55) and 0.25 (t = 60) for 0.92.
- Gated 16-level runs (jobs 76107-76110): 0.88, 0.90, 0.905 never leave level 8 (0.88: 7584 cycles, as the
  nine-level run); 0.92 reaches level 9 at t = 57.5. First finds bracketed to 0.025-0.03 in t (0.01 for 0.92):
  0.88 t = 42.99, 0.90 t = 63.50, 0.905 t = 54.95, 0.92 t = 56.18, with the same M_h, J_h as before. 0.905
  (C-norm2 235, M_h falling to 0.70) and 0.92 (metric assertion at t = 62.6, C-norm2 12) are NOT cured: their
  constraint growth starts before the horizon at rho = 0.5 where S is small, so the gate does not see it.
- Spin from the exact J budget. In axisymmetry gravitational waves carry no J, so the horizon holds
  J_in = photon_Jz - photon_Jext (state sums, exact). At formation nearly all J is inside (J_ext = 0.0015 of
  0.978 for 0.88; 0.014 of 1.000 for 0.90), and J_ext stays constant afterwards, so the decline of the
  finder's J_h after formation (0.975 -> 0.944 for 0.88; 1.152 -> 0.964 for 0.90) is measurement error.
  With M^2 = M_irr^2 + J_in^2 / (4 M_irr^2), a = J_in / M^2 (2 after first find / last): 0.80: 0.909 (first
  0.916) / 0.886; 0.88: 0.966 / 0.945; 0.89: 0.957 (first 0.964) / 0.933; 0.90: 0.948 (first 0.953) / 0.938.
  Only M_irr (the area) carries error. Formation spin peaks near 0.88-0.89 at about 0.97 and is lower at 0.90.
- Centroid: after formation the exterior holds 5e-4 (0.88) to 4e-3 (0.90) of energy, moving out at about 0.87,
  so the exterior-only centroid always disperses; the whole-domain one is dominated by the interior. Neither
  separates a balance point from the collapse threshold yet.
Reading (hypothesis): collapse is certified up to 0.90 with late spin 0.90-0.93; from 0.905 to 0.96 the centre
is under-resolved during the hover at small lapse, and the collapse/bounce boundary in that interval is not
determined by these runs.

Coarse scan in J/M^2 (K state, weighted flux, occupancy = content, same grid, job 75268). Horizon first found /
horizon mass, spin at the last find / end of run: 0.5: t = 17.9 / 0.996, 0.559 / metric assert at 24.0; 0.6:
18.7 / 0.996, 0.675 / assert at 25.5; 0.7: 20.7 / 1.002, 0.796 / assert at 29.0; 0.8: 28.9 / 1.014, 0.924 /
t = 40 reached, minimum lapse 0.0036; 0.9: no accepted horizon by t = 40 (finder at its iteration limit, trial
mass 1.02, spin 0.98), minimum lapse 0.031 at t = 37.5, off-axis C-norm2 6.0 and rising: undecided; 1.0: bounce.
Maximum |dJ / J| <= 1e-14 in all, no NaN.
0.9 rerun to t = 70 (job 75469): the lapse recovers to 0.050 at t = 44, then collapses (0.024 at 50, minimum
0.0057 at 58.3, 0.008 at 70); J budget 1.1e-14. The finder never accepts a surface: from t = 49 its trial
surface has residual 6e-4 to 1e-2, mass 0.97-1.03 and spin 0.82-1.00, rejected as `pointwise_expansion` or
`iteration_limit`. Off-axis C-norm2 grows from 5 at t = 48 to 49 at t = 70. So 0.9 collapses at this
resolution, to a near-extremal configuration the finder cannot certify, and its endpoint is not clean.
The candidate's coordinate radius is 0.27 mean / 0.20 minimum at t = 48 and 0.19 / 0.10 at t = 66 (dx = 0.0625;
the accepted 0.8 horizon has 0.39-0.43 / 0.29-0.32). With a ninth level (chi 0.002, job 75576, 4381 cycles,
755 s, level 8 from t = 12.0): still no accepted surface to t = 70. The constraints are clean (C-norm2 0.46 at
t = 70, maximum 1.5; off-axis 0.4-1.3 for t = 40-70), J budget 1.6e-14, minimum lapse 0.028 at t = 40, 0.043 at
44, 0.0083 at 70 and still falling. From t = 49 the fit converges (residual 4e-4 to 7e-4) to a smaller surface,
mean radius 0.18 -> 0.15, minimum 0.11 -> 0.09 (3 cells of 0.03125), mass 0.99 -> 1.06, J / M^2 0.955 -> 0.993,
rejected as `pointwise_expansion` (24), `iteration_limit` (22) or `ingoing_expansion` (9). The surface shrank with
the cell, so resolution alone does not make it certifiable: 0.9 collapses towards an object within 1-5 % of
extremal, where the inner target surface the finder fits (expansion -0.006 / r) is nearly degenerate. The asserts are after the horizon forms (accepted, see above).

Resolution at J/M^2 = 1 (t = 40; root cells 24 / 36 / 48 at 24 x 48 bins, and 36 cells at 36 x 72 bins):

| | J budget | min lapse (t) | lapse at 40 | C-norm2 at 40 (max) | photon_E / E0 | cycles / wall |
|---|---|---|---|---|---|---|
| K, 24 | 9.6e-15 | 0.1055 (21.3) | 0.527 | 11.2 (29.9) | 0.862 | 2903 / 257 s |
| K, 36 | 6.9e-15 | 0.1031 (22.0) | 0.560 | 8.4 (31.4) | 0.845 | 2032 / 293 s |
| K, 48 | 6.9e-15 | 0.1007 (23.0) | 0.559 | 5.7 (26.3) | 0.843 | 2090 / 446 s |
| K, 36, 36 x 72 bins | 1.1e-14 | 0.1028 (22.0) | 0.536 | 9.2 (36.5) | 0.853 | 3311 / 991 s |
| energy, 24 | -4.1 % | 0.1068 (21.0) | 0.590 | 7.7 (24.7) | 0.836 | 2420 / 218 s |
| energy, 36 | -2.8 % | 0.1036 (21.8) | 0.588 | 7.7 (32.9) | 0.831 | 1865 / 279 s |
| energy, 48 | -2.0 % | 0.1012 (23.0) | 0.577 | 5.3 (24.6) | 0.834 | 2045 / 474 s |
| energy, 36, 36 x 72 bins | -3.5 % | 0.1028 (22.0) | 0.562 | 8.5 (33.7) | 0.834 | 3037 / 971 s |

The energy state's J error falls only as about 1 / N in space and does not fall with more bins. The minimum
lapse agrees between the states to 0.5 % at 48 cells. The lapse at t = 40 is not converged: it moves by -0.025
with more bins in both states and by +-0.03 between meshes (below), so it does not rank the states.
The K limiters fall with resolution (clamp maximum 0.23 / 0.12 / 0.07 % of photon_E at 24 / 36 / 48).

Restart: the reader (`ParameterInput::LoadFromFile`) stopped when the parameter block exceeded 40 kB; with
the stored adaptive map it was 36 MB in these runs (the dump pads every value of a block to the longest, and
the map record sat with ten others in `boltzmann_restart`), so they could not be restarted (found on the 0.9
continuation). Fixed: the reader takes a block of any size (1 MB chunks, the marker searched in the new bytes
only), and the map record has its own block `boltzmann_restart_map` (older files are still read). Flat ring,
adaptive map, K state, 2 ranks: a run restarted at t = 1 gives the same energy density at t = 2 as the straight
run to the last bit (history sums to the last digit); header 55 kB instead of 396 kB.

Dynamic refinement (2.8; J/M^2 = 1, K state, weighted flux, t = 40, adaptive mesh started from the static
boxes, checks every 64 cycles; build 9aa17336f in a second tree):

| mesh | blocks (min-max) | cycles / wall | min lapse (t) | lapse at 40 | C-norm2 at 40 (max) | J budget |
|---|---|---|---|---|---|---|
| static, 8 levels | 46 | 2032 / 293 s | 0.1031 (22.0) | 0.5603 | 8.42 (31.4) | 6.9e-15 |
| chi 0.002 | 43-112 | 2032 / 360 s | 0.1030 (22.0) | 0.5594 | 8.46 (31.5) | 6.7e-15 |
| chi 0.002, 9 levels | 43-118 | 2317 / 437 s | 0.1015 (22.5) | 0.598 | 1.35 (11.4) | 7.8e-15 |
| chi 0.002 + photon 0.01 | 46-112 | 2032 / 366 s | 0.1029 (22.0) | 0.5573 | 8.50 (31.8) | 6.7e-15 |
| chi 0.008 | 40-64 | 1985 / 306 s | 0.1041 (21.8) | 0.5795 | 7.99 (30.1) | 6.7e-15 |
| chi 0.032 | 22-46 | 2127 / 268 s | 0.1049 (21.8) | 0.5888 | 7.86 (28.8) | 7.1e-15 |
| chi 0.032 + energy flag (1e-3 -> level 6, 3e-2 -> 7) | 22-46 | 2142 / 271 s | 0.1043 (22.0) | 0.5786 | 8.07 (29.9) | 7.1e-15 |
| chi 0.032 + photon 0.05, cap level 6 | 22-64 | 2142 / 284 s | 0.1043 (22.0) | 0.5786 | 8.07 (29.9) | 6.9e-15 |
| chi 0.032 + photon 0.05, cap level 7 | 25-91 | 2030 / 305 s | 0.1029 (22.0) | 0.5573 | 8.50 (31.8) | 7.1e-15 |
| chi 0.032 + energy flag with the level-7 floor box (radius 4.4) | 46 | 2032 / 296 s | 0.1031 (22.0) | 0.5603 | 8.42 (31.4) | 6.9e-15 |

* J stays at round-off through every regrid with back-reaction (first test of that).
* The step count is not set by the mesh: early by the finest level, which every run keeps or regains before the
  collapse, late by the photon step bound (dt 0.034 -> 0.0015). The cost per cycle is 0.14 s at 46 blocks and
  0.18 s at about 90, so the block count is a minor part of the cost at this size. No dynamic mesh is cheaper
  than the static boxes at the static run's accuracy; the loosest is 9 % cheaper and moves the minimum lapse by
  1.7 %.
* chi 0.002 never releases level 7 and doubles the blocks from t = 10. A ninth level is excited at t = 12.0
  and kept to the end (71 % of the run): constraints six times lower, 49 % more wall time.
* The photon energy density is not smooth on any level: the sensor reads 0.06 / 0.11 on levels 5 / 6 for the
  initial ring and 1-300 on level 7 through the collapse (it grows on refinement instead of falling by 16).
  The truncation flag therefore needs its level cap. With the cap at level 7 on top of the loose metric
  threshold it reproduces the chi 0.002 run at 15 % less wall time; with the cap at 6 it equals the energy
  flag until the radiation re-expands (t > 36), where it alone refines.
* Axis: runs that release level 7 at the centre before the ring arrives have 370-420 times the static run's
  axis energy density at t = 10 (4e-5 against 1e-7; 0.3 % of the peak) and 1.2-1.7 times at t = 15-25; runs
  that keep level 7 agree with it to 5 % (13 % at one time). With nine levels it is 0.01 of the static value
  for t = 15-25. The axis blocks were on one level in all of these, so this is the resolution of the axis
  cells, not a level boundary across the axis; the latter case did not occur and is untested.
* J/M^2 = 0.5 with chi 0.002: horizon found, mass 0.996 and spin 0.559 at t = 23.9 (static: the same), J budget
  4.9e-15, 43-112 blocks, stops on the known assert at t = 24.0.
