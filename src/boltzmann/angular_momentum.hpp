// Angular-momentum state of the axisymmetric Boltzmann transport
// (boltzmann/conserved = angular_momentum; docs/design/boltzmann_angular_momentum_state.md).
//
// The transported state is the phase-cell mean u = <w e> of the energy state e with the
// weight w = |mu| |xi| = |p_phi| / eps, which is positive in both hemispheres. Its signed
// sum is the photon angular momentum and changes only through outer outflow faces.
//
// Every consumer that reads energy uses v = <e>, recovered from u in two steps. The
// weight vanishes linearly at the axis (|xi| ~ rho) and at mu = 0, so both linear zeros
// are divided out exactly and the fourth-order product rule acts only on the smooth,
// positive factor w_hat = w / (rho xi_h), with xi_h the latitude coordinate counted
// from mu = 0:
//
//   step 1  P  = <rho xi_h e> = (u - sum_d delta_d W_hat delta_d (u / W_hat) / 48) / W_hat,
//   step 2  v  = exact weighted inversions of P for the weight t = rho along the radial
//                index and t = xi_h along the bands, each a quartic fitted to five cell
//                means of t q (WeightedInverse), then bounded in latitude by the low-order
//                energies of the band and its neighbours (BoundedEnergy), and in the axis
//                cell also radially (RecoverEnergy, axis_cell).
//
// The functions here are the pointwise pieces of that conversion; they hold no Kokkos
// views so the host unit test (tst/unit/boltzmann/angular_momentum_converter.cpp) runs
// them without a device.
#ifndef BOLTZMANN_ANGULAR_MOMENTUM_HPP_
#define BOLTZMANN_ANGULAR_MOMENTUM_HPP_
#include <cmath>

#include "athena.hpp"

namespace boltzmann {
namespace angular_momentum {

// sign(mu) of a band, from its index only: bands below nmu_half are retrograde when the
// grid starts at mu = -1. A band never straddles mu = 0.
KOKKOS_INLINE_FUNCTION Real BandSign(int band, int hemisphere, Real mu_min) {
  return (mu_min < 0 && band < hemisphere) ? -1 : 1;
}

// Band position counted from mu = 0 inside its hemisphere (xi_h / dxi - 1/2), and back.
KOKKOS_INLINE_FUNCTION int FromEquator(int band, int hemisphere, Real mu_min) {
  const int k = band % hemisphere;
  return (mu_min < 0 && band < hemisphere) ? hemisphere - 1 - k : k;
}
KOKKOS_INLINE_FUNCTION int BandFromEquator(int band, int kh, int hemisphere, Real mu_min) {
  const int base = band - band % hemisphere;
  return (mu_min < 0 && band < hemisphere) ? base + hemisphere - 1 - kh : base + kh;
}

// First cell of the five-cell weighted stencil of band position kh (from mu = 0).
KOKKOS_INLINE_FUNCTION int BandStencilStart(int kh, int hemisphere) {
  const int first = kh - 2 < 0 ? 0 : kh - 2;
  return first > hemisphere - 5 ? hemisphere - 5 : first;
}

// Point values at a cell centre and its four (rho, z) neighbours to the cell mean.
KOKKOS_INLINE_FUNCTION Real PointToMean(Real centre, Real rho_lo, Real rho_hi, Real z_lo,
                                        Real z_hi) {
  return centre + (rho_lo + rho_hi + z_lo + z_hi - 4 * centre) / 24;
}

// Undivided differences A(+1) - A(-1), centred or second-order one-sided at an end of the
// data (here = the end cell, next = one cell inward, far = two cells inward).
KOKKOS_INLINE_FUNCTION Real Centred(Real minus, Real plus) { return plus - minus; }
KOKKOS_INLINE_FUNCTION Real LowerEnd(Real here, Real next, Real far) {
  return -3 * here + 4 * next - far;
}
KOKKOS_INLINE_FUNCTION Real UpperEnd(Real here, Real next, Real far) {
  return 3 * here - 4 * next + far;
}

// Step 1: the fourth-order cell mean of u / w_hat, i.e. P = <rho xi_h e>, from the cell
// mean u of w_hat (rho xi_h e) and the cell mean W of w_hat. dw and dp are the undivided
// differences of W and of P0 = u / W in rho, z and xi.
// P is the mean of a non-negative quantity, so it is kept >= 0. That never acts on
// resolved positive data (the correction is O(h^2) relative). It does act at the mu = 0
// band under a sharp adaptive latitude map: there the one-sided xi differences of W and
// P0 multiply to a correction that can be ~1e3 u, and the latitude quartic would turn
// the negative P into a negative energy lobe for the positivity clamp to remove.
KOKKOS_INLINE_FUNCTION Real SmoothQuotient(Real u, Real W, const Real dw[3], const Real dp[3]) {
  const Real p = (u - (dw[0] * dp[0] + dw[1] * dp[1] + dw[2] * dp[2]) / 48) / W;
  return p > 0 ? p : 0;
}

// Mean of t^p over [a, a + 1].
KOKKOS_INLINE_FUNCTION Real UnitMoment(Real a, int p) {
  Real lo = 1, hi = 1;
  for (int k = 0; k <= p; ++k) {
    lo *= a;
    hi *= a + 1;
  }
  return (hi - lo) / (p + 1);
}

// Weights c of the exact weighted inversion on unit cells [s, s + 1] of a coordinate t
// that vanishes at s = 0. Given P_s = <t q>_s on the five cells s = first .. first + 4,
// the quartic q with those means has the mean <q>_cell = sum_r c[r] P_{first + r} / h on
// cells of width h. Returns false if the 5 x 5 system is singular (first < 0).
KOKKOS_INLINE_FUNCTION bool WeightedInverse(int cell, int first, Real c[5]) {
  // q = sum_l b_l tau^l with tau = t - (cell + 1/2); t = tau + cell + 1/2.
  // Rows: <t tau^l>_s for each stencil cell s; the target row is <tau^l>_cell.
  const Real centre = cell + 0.5;
  Real m[5][6];
  for (int l = 0; l < 5; ++l) {
    for (int r = 0; r < 5; ++r) {
      const Real a = first + r - centre;
      m[l][r] = UnitMoment(a, l + 1) + centre * UnitMoment(a, l);
    }
    m[l][5] = UnitMoment(-0.5, l);
  }
  // Solve M c = target (M[l][r] = A[r][l], the transposed fit matrix).
  for (int col = 0; col < 5; ++col) {
    int pivot = col;
    for (int row = col + 1; row < 5; ++row)
      if (fabs(m[row][col]) > fabs(m[pivot][col])) pivot = row;
    if (!(fabs(m[pivot][col]) > 0)) return false;
    for (int k = 0; k < 6; ++k) {
      const Real swap = m[col][k];
      m[col][k] = m[pivot][k];
      m[pivot][k] = swap;
    }
    for (int row = 0; row < 5; ++row) {
      if (row == col) continue;
      const Real factor = m[row][col] / m[col][col];
      for (int k = col; k < 6; ++k) m[row][k] -= factor * m[col][k];
    }
  }
  for (int r = 0; r < 5; ++r) c[r] = m[r][5] / m[r][r];
  return true;
}

// First cell of the radial five-cell stencil: centred, one-sided at the axis (global
// index zero) and inside the data range [lo, hi] (local indices).
KOKKOS_INLINE_FUNCTION int RadialStencilStart(int local, int global, int lo, int hi) {
  int first = local - 2;
  if (global - 2 < 0) first = local - global;  // the axis cell is local - global
  if (first < lo) first = lo;
  if (first > hi - 4) first = hi - 4;
  return first;
}

// Undivided difference A(+1) - A(-1) along one direction, centred or second-order
// one-sided at an end of the data. f(o) is the value o cells away.
template <class F>
KOKKOS_INLINE_FUNCTION Real EndAwareDifference(const F& f, bool lower_end, bool upper_end) {
  if (lower_end) return LowerEnd(f(0), f(1), f(2));
  if (upper_end) return UpperEnd(f(0), f(-1), f(-2));
  return Centred(f(-1), f(1));
}

// Low-order energy of band position p from R_p = <xi_h e> in units of dxi (the radially
// inverted step-1 quotient): R_p / xi_c, second order. At the mu = 0 band xi_c = dxi / 2
// makes that first order, so the linear weighted fit through bands 0 and 1 is used:
// (19 R_0 - R_1) / 8. Divide by dxi for the energy.
KOKKOS_INLINE_FUNCTION Real LowOrderBand(int p, Real r_p, Real r_1) {
  return p == 0 ? (19 * r_p - r_1) / 8 : r_p / (p + 0.5);
}

// Bounded limiter in latitude. low[s] is the low-order energy at band position kf + s
// (the five-band stencil, kf = BandStencilStart). The high-order energy is clipped to
// [min, max] of low over the band and its neighbours in the hemisphere, widened by half
// the smallest same-signed curvature of low around the band (zero where the curvatures
// change sign, as at an under-resolved peak, so smooth extrema keep fourth order), and
// then to v >= 0. bounded returns the value after the bound clip and before the
// positivity clamp, so callers can tell the two apart (high -> bounded -> v).
KOKKOS_INLINE_FUNCTION Real BoundedEnergy(Real high, const Real low[5], int kh, int kf,
                                          int hemisphere, Real& bounded) {
  const int c = kh - kf;
  Real lo = low[c], hi = low[c];
  if (kh > 0) {
    lo = fmin(lo, low[c - 1]);
    hi = fmax(hi, low[c - 1]);
  }
  if (kh < hemisphere - 1) {
    lo = fmin(lo, low[c + 1]);
    hi = fmax(hi, low[c + 1]);
  }
  // Curvature centres around the band, at least two (inside the stencil).
  int first = kh - 1 < 1 ? 1 : kh - 1, last = kh + 1 > hemisphere - 2 ? hemisphere - 2 : kh + 1;
  if (last == first) {
    if (kh < 2) {
      last = 2;
    } else {
      first = hemisphere - 3;
    }
  }
  Real smallest = 0;
  int sign = 0;
  for (int p = first; p <= last; ++p) {
    const int s = p - kf;
    const Real d2 = low[s - 1] - 2 * low[s] + low[s + 1];
    const int ds = d2 > 0 ? 1 : (d2 < 0 ? -1 : 0);
    if (p == first) {
      sign = ds;
      smallest = fabs(d2);
    } else {
      if (ds != sign) sign = 0;
      smallest = fmin(smallest, fabs(d2));
    }
  }
  const Real allowance = sign != 0 ? 0.5 * smallest : 0;
  bounded = fmin(fmax(high, lo - allowance), hi + allowance);
  return fmax(bounded, 0.);
}

// Radial cells next to the axis whose energy is also bounded radially (RecoverEnergy):
// the axis cell only. Bounding cell 1 as well clipped resolved profiles that peak 1-2
// cells off the axis (cell-1 error up 15-300x, L1 up to 4x; the low-order cell-1 value
// sits below the mean at a peak) and helped only one under-resolved case.
constexpr int kAxisBoundCells = 1;

// Low-order radial inversion of axis-counted cell t (rho in [t, t + 1] cell widths) from
// P_t = <rho q>_t, in units of dx1 (divide by dx1 for <q>_t). Cell t >= 1:
// P_t <rho>_t / <rho^2>_t, exact for q proportional to rho, which is how the energy state
// (it carries rho sqrt(gamma)) vanishes at the axis, second order otherwise. The axis cell
// t = 0 also allows a rho^2 part (a net rotation, Case::rotate in the unit test): the fit
// q = a rho + c rho^2 through P_0 and P_1 gives <q>_0 = (79 P_0 - P_1) / 48, the radial
// counterpart of LowOrderBand at mu = 0.
KOKKOS_INLINE_FUNCTION Real AxisLowOrder(int t, Real p_t, Real p_1) {
  if (t == 0) return (79 * p_t - p_1) / 48;
  const Real a = t, b = t + 1;
  return p_t * 1.5 * (b * b - a * a) / (b * b * b - a * a * a);
}

// Energy of one phase cell from the step-1 quotients. quotient(p, i) is P at band
// position p (from mu = 0) and local radial index i, for the cell's z row and sector.
// cr are the radial inversion weights of the stencil starting at `first`, cb the band
// weights of band position kh, dx1 and dxi the cell widths. high returns the unlimited
// fourth-order value and bounded the value after the bound clips, before the positivity
// clamp.
//
// The bounds: in latitude, BoundedEnergy against the low-order band energies of the
// radially inverted quotient. In the axis cell (axis_cell = the cell's radial index from
// the axis, < kAxisBoundCells, with the radial stencil starting at the axis cell, i.e.
// `first` is the axis cell) the radial inversion is one-sided and can ring when radiation
// passes a few cells off the axis; the latitude bounds inherit that ringing. There the
// value is also clipped radially: v0_t, t = 0..3, is the latitude-limited energy of the
// radially low-order inversion AxisLowOrder of cell t; the bounds are
// [min, max] of v0 over the cell and its radial neighbours (the odd continuation across
// the axis, below), widened by half the smallest same-signed second difference of v0
// around the cell, as in latitude. Pass axis_cell < 0 elsewhere.
template <class Quotient>
KOKKOS_INLINE_FUNCTION Real RecoverEnergy(const Quotient& quotient, const Real cr[5], int first,
                                          const Real cb[5], int kh, int hemisphere, Real dx1,
                                          Real dxi, Real& high, Real& bounded,
                                          int axis_cell = -1) {
  const int kf = BandStencilStart(kh, hemisphere);
  Real r[5], low[5];
  high = 0;
  for (int s = 0; s < 5; ++s) {
    Real q = 0;
    for (int t = 0; t < 5; ++t) q += cr[t] * quotient(kf + s, first + t);
    r[s] = q / dx1;
    high += cb[s] * r[s];
  }
  high /= dxi;
  for (int s = 0; s < 5; ++s)
    low[s] = LowOrderBand(kf + s, r[s], kf + s == 0 ? r[1] : 0) / dxi;
  const Real v = BoundedEnergy(high, low, kh, kf, hemisphere, bounded);
  if (axis_cell < 0 || axis_cell >= kAxisBoundCells) return v;
  // Radially low-order, latitude-limited energies of the axis cells 0..3.
  Real v0[4];
  for (int t = 0; t < 4; ++t) {
    Real rt[5], lt[5], ht = 0, unused;
    for (int s = 0; s < 5; ++s) {
      rt[s] = AxisLowOrder(t, quotient(kf + s, first + t), quotient(kf + s, first + 1)) / dx1;
      ht += cb[s] * rt[s];
    }
    for (int s = 0; s < 5; ++s)
      lt[s] = LowOrderBand(kf + s, rt[s], kf + s == 0 ? rt[1] : 0) / dxi;
    v0[t] = BoundedEnergy(ht / dxi, lt, kh, kf, hemisphere, unused);
  }
  // Odd continuation across the axis: the energy state vanishes linearly there, so a
  // linear profile has no curvature and the axis cell's lower bound is <= 0 (the
  // positivity clamp); the upper bound catches the overshoot.
  auto at = [&](int t) { return t < 0 ? -v0[-1 - t] : v0[t]; };
  const int c = axis_cell;
  const Real lo = fmin(fmin(at(c - 1), at(c)), at(c + 1));
  const Real hi = fmax(fmax(at(c - 1), at(c)), at(c + 1));
  Real smallest = 0;
  int sign = 0;
  for (int p = (c - 1 < 0 ? 0 : c - 1); p <= c + 1; ++p) {
    const Real d2 = at(p - 1) - 2 * at(p) + at(p + 1);
    const int ds = d2 > 0 ? 1 : (d2 < 0 ? -1 : 0);
    if (p == (c - 1 < 0 ? 0 : c - 1)) {
      sign = ds;
      smallest = fabs(d2);
    } else {
      if (ds != sign) sign = 0;
      smallest = fmin(smallest, fabs(d2));
    }
  }
  // Where v0 is monotone through the cell, the cell mean of a monotone profile lies
  // between its neighbours' means; near the axis those differ by O(1) relative (e ~ rho),
  // far more than the O(h^2) error of v0, so no allowance is needed there. The curvature
  // allowance keeps a smooth extremum inside the cell at full order.
  const Real left = at(c - 1), mid = at(c), right = at(c + 1);
  const bool monotone = (left <= mid && mid <= right) || (left >= mid && mid >= right);
  const Real allowance = !monotone && sign != 0 ? 0.5 * smallest : 0;
  bounded = fmin(fmax(bounded, lo - allowance), hi + allowance);
  return fmax(bounded, 0.);
}

// Per-conversion tally of the limiter (interior phase cells), reduced on the device into
// one View: for the bound clip (high -> bounded) and the positivity clamp (bounded -> v)
// separately, the cells each changed and the photon energy each added (signed).
struct LimiterTally {
  Real clip_cells = 0, clip_energy = 0, pos_cells = 0, pos_energy = 0;
  KOKKOS_INLINE_FUNCTION LimiterTally& operator+=(const LimiterTally& o) {
    clip_cells += o.clip_cells;
    clip_energy += o.clip_energy;
    pos_cells += o.pos_cells;
    pos_energy += o.pos_energy;
    return *this;
  }
};
}  // namespace angular_momentum
}  // namespace boltzmann

#ifndef BOLTZMANN_ANGULAR_MOMENTUM_HOST_ONLY
namespace Kokkos {
template <>
struct reduction_identity<boltzmann::angular_momentum::LimiterTally> {
  KOKKOS_FORCEINLINE_FUNCTION static boltzmann::angular_momentum::LimiterTally sum() {
    return {};
  }
};
}  // namespace Kokkos
#endif
#endif  // BOLTZMANN_ANGULAR_MOMENTUM_HPP_
