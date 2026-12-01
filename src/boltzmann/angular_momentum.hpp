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
//                energies of the band and its neighbours (BoundedEnergy). Next to the
//                axis the radial stencil is centred across it on the step-1 quotients of
//                the axis ghost columns (RadialStencilStart, axis_ghosts).
//
// The transport reconstructs the face value of u along rho and the latitude the same
// way, as t q with q the quartic fitted to the weighted means (WeightedFace; design note
// 2.7), so that its tails vanish with the weight.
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

// Solves for the weights c of a linear functional of the quartic q fitted to five weighted
// cell means: P_s = <t q>_s on the unit cells [s, s + 1], s = first .. first + 4, of a
// coordinate t that vanishes at s = 0. q = sum_l b_l tau^l with tau = t - centre, and
// target[l] is the functional applied to tau^l; then functional(q) = sum_r c[r] P_{first+r}.
// first may be negative (a stencil across the axis, t signed in the ghost cells); with 0 a
// stencil node the system is regular. Returns false if it is singular.
KOKKOS_INLINE_FUNCTION bool WeightedFit(Real centre, int first, const Real target[5],
                                        Real c[5]) {
  // Rows: <t tau^l>_s for each stencil cell s, with t = tau + centre.
  Real m[5][6];
  for (int l = 0; l < 5; ++l) {
    for (int r = 0; r < 5; ++r) {
      const Real a = first + r - centre;
      m[l][r] = UnitMoment(a, l + 1) + centre * UnitMoment(a, l);
    }
    m[l][5] = target[l];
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

// Weights c of the exact weighted inversion: the quartic q with the means P_s = <t q>_s on
// the five cells s = first .. first + 4 has the mean <q>_cell = sum_r c[r] P_{first + r} / h
// on cells of width h.
KOKKOS_INLINE_FUNCTION bool WeightedInverse(int cell, int first, Real c[5]) {
  Real target[5];
  for (int l = 0; l < 5; ++l) target[l] = UnitMoment(-0.5, l);  // <tau^l>_cell
  return WeightedFit(cell + 0.5, first, target, c);
}

// Weights c of the weighted face value: the same quartic q has the node value
// t q = sum_r c[r] P_{first + r} at t = face (in cell widths; the common face of cells
// face - 1 and face). This is the face value of the transported state k = t q itself,
// reconstructed as a quintic that vanishes at t = 0 (the weighted flux reconstruction).
KOKKOS_INLINE_FUNCTION bool WeightedFace(int face, int first, Real c[5]) {
  const Real target[5] = {static_cast<Real>(face), 0, 0, 0, 0};  // t tau^l at tau = 0
  return WeightedFit(face, first, target, c);
}

// First cell of the radial five-cell stencil: centred and inside the data range [lo, hi]
// (local indices). Without axis ghosts the stencil is one-sided at the axis (it starts at
// global index zero). With axis_ghosts the step-1 quotients of the axis ghost columns are
// data: the cells next to the axis keep the centred stencil across it (signed cell
// positions, global index first < 0; see WeightedInverse and the symmetric axis
// reconstruction in the design note, 2.2).
KOKKOS_INLINE_FUNCTION int RadialStencilStart(int local, int global, int lo, int hi,
                                              bool axis_ghosts = false) {
  int first = local - 2;
  if (!axis_ghosts && global - 2 < 0) first = local - global;  // the axis cell is local - global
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

// Energy of one phase cell from the step-1 quotients. quotient(p, i) is P at band
// position p (from mu = 0) and local radial index i, for the cell's z row and sector.
// cr are the radial inversion weights of the stencil starting at `first`, cb the band
// weights of band position kh, dx1 and dxi the cell widths. high returns the unlimited
// fourth-order value and bounded the value after the bound clip (BoundedEnergy).
template <class Quotient>
KOKKOS_INLINE_FUNCTION Real RecoverEnergy(const Quotient& quotient, const Real cr[5], int first,
                                          const Real cb[5], int kh, int hemisphere, Real dx1,
                                          Real dxi, Real& high, Real& bounded) {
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
  return BoundedEnergy(high, low, kh, kf, hemisphere, bounded);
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
