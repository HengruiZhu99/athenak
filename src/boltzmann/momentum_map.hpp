// A smooth, slowly moving map of the latitude grid, mu = M(xi; rho, z, t).
//
// The bands are uniform in xi. The base coordinate g has equal-mu bands away
// from the momentum pole and colatitude-like bands inside a cap of scale x0,
//
//   1 - |mu| = B(1 - g),   B(x) = x^2 sqrt((1 + x0^2) / (x^2 + x0^2)),
//
// which is even in x, so sqrt(1 - mu^2) is smooth through the pole, without
// the thin polar bands (and their psi step limit) of a colatitude grid. The
// map is given by its inverse,
//
//   |xi| = F(g) = (1 - w) g + w (P(g) - P(0)) / (P(1) - P(0)),
//   P'(g) = tanh((g - c + D) / s) - tanh((g - c - D) / s),   s = kappa D,
//
// so a fraction w of the bands of a hemisphere lies in the plateau |g - c| < D
// and the rest stays uniform in g. The fraction w tapers to zero as c
// approaches the pole g = 1. A wide plateau, D >~ 1, gives the base
// grid. The centre c and half-width D are C^4 fields of
// position, quintic B-splines of energy-weighted moments on a coarse control
// lattice, and move in time along a C^4 ramp between two control states.
//
// Transport evolves the mean of f dmu/dxi over each (xi, psi) cell. The map
// motion enters only the latitude face speed,
//   dxi/dt = (dmu/dt - dM/dt - v . grad M) / (dM/dxi),
// so one flux form carries both the photons and the grid, and the donor caps
// keep every stage positive and conservative as before. Because dM/dxi
// vanishes like sin(theta) at the momentum pole, a smooth distribution on the
// sphere stays smooth in xi there.
//
// The sectors follow the radiation in the same way, psi = S(eta; rho, z, t),
// uniform in eta. With zeta = exp(i eta) the map is the circle automorphism
//
//   exp(i psi) = (zeta + a) / (1 + conj(a) zeta),   |a| < 1,
//   dpsi/deta = (1 - |a|^2) / |1 + conj(a) zeta|^2,
//
// which is periodic, analytic and has a closed inverse. Half of the sectors
// lie within 2 atan((1 - |a|) / (1 + |a|)) of the direction arg(a), and a = 0
// is the uniform grid. The complex parameter is set by the energy-weighted
// mean direction m = <exp(i psi)> on the control lattice,
//
//   a = m T / (1 + k sqrt(1 - |m|^2 + e^2)),
//
// so a beam of circular width sigma gets half of the sectors within about
// k sigma of its centre, a broad or two-sided distribution returns the uniform
// grid, and a stays smooth where m vanishes. The factor T falls to zero as the
// latitude plateau approaches the momentum pole, where psi is degenerate. The
// state is the mean of f (dmu/dxi)(dpsi/deta) and the sector face speed is
//   deta/dt = (dpsi/dt - dS/dt - v . grad S) / (dS/deta).
#ifndef BOLTZMANN_MOMENTUM_MAP_HPP_
#define BOLTZMANN_MOMENTUM_MAP_HPP_
#include <cmath>

#include "athena.hpp"

namespace boltzmann {
struct MapShape {
  Real concentration, edge, coverage, floor, pole, taper;
};
// Sector map: widths of k sigma about the beam, the floor e on the measured
// width (radians), and the latitude distance from the pole over which the
// concentration is released. A zero coverage keeps the sectors uniform.
struct SectorShape {
  Real coverage, floor, taper;
};

// |mu| and d|mu|/dg on the base grid, and its inverse.
KOKKOS_INLINE_FUNCTION Real BaseLatitude(Real g, Real pole, Real& slope) {
  const Real x = 1 - g, k = 1 + pole * pole, r2 = x * x + pole * pole, root = sqrt(k / r2);
  slope = root * x * (r2 + pole * pole) / r2;
  return 1 - x * x * root;
}
KOKKOS_INLINE_FUNCTION Real MapLatitude(Real mu, Real pole) {
  const Real y = 1 - fmin(fabs(mu), 1.), k = 1 + pole * pole, y2 = y * y;
  return 1 - sqrt((y2 + sqrt(y2 * y2 + 4 * k * y2 * pole * pole)) / (2 * k));
}

// Control nodes sit at rho = (i + 1/2) dr and z = z0 + (j + 1/2) dz, with five
// ghost nodes on every side. A control view holds
// (epoch * kControlFields + field, j, i) for the fields
// (energy, energy * g, energy * g^2, energy * cos psi, energy * sin psi).
struct ControlLattice {
  int nr, nz;
  Real dr, z0, dz;
  bool reflect;  // the map is even about z0
};
constexpr int kControlGhost = 5;
constexpr int kControlFields = 5;

// Slots of the per-(cell, band) map table.
namespace map_slot {
enum : int {
  centre = 0,   // mu at the band centre
  edge,         // mu at the lower xi edge
  edge_jac,     // dM/dxi there
  edge_dt,      // dM/dt at fixed xi
  edge_dr,      // dM/drho
  edge_dz,      // dM/dz
  jacobian,     // band mean of dM/dxi
  node,         // mu at the four Gauss nodes
  node_jac = node + 4,
  weight = node_jac + 4,   // normalized dmu weights of the nodes
  basis = weight + 4,      // cubic through four band means, at the nodes
  offset = basis + 16,     // first band of that stencil, relative
  mean_s = offset + 1,     // xi means of sqrt(1 - mu^2), mu sqrt(1 - mu^2), mu, mu^2
  mean_sm,
  mean_m,
  mean_m2,
  count
};
}  // namespace map_slot

// Slots of the per-(cell, sector) table of the sector map.
namespace sector_slot {
enum : int {
  centre = 0,  // psi at the sector centre, continuous in space (eta + shift)
  edge,        // psi at the lower eta edge
  edge_jac,    // dS/deta there
  edge_dt,     // dS/dt at fixed eta
  edge_dr,     // dS/drho
  edge_dz,     // dS/dz
  mean_c,      // eta means of cos psi, sin psi, cos^2 psi, cos psi sin psi
  mean_s,
  mean_c2,
  mean_cs,
  count
};
}  // namespace sector_slot

// C^4 ramp from 0 to 1 and its derivative.
KOKKOS_INLINE_FUNCTION Real Ramp(Real t, Real& rate) {
  if (t <= 0) {
    rate = 0;
    return 0;
  }
  if (t >= 1) {
    rate = 0;
    return 1;
  }
  const Real t2 = t * t, u = 1 - t;
  rate = 630 * t2 * t2 * u * u * u * u;
  return t2 * t2 * t * (126 + t * (-420 + t * (540 + t * (-315 + 70 * t))));
}

// Uniform quintic B-spline weights of the six nodes around offset u in [0,1).
KOKKOS_INLINE_FUNCTION void SplineWeights(Real u, Real w[6], Real d[6]) {
  const Real u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u, v = 1 - u;
  w[0] = v * v * v * v * v / 120;
  w[1] = (26 - 50 * u + 20 * u2 + 20 * u3 - 20 * u4 + 5 * u5) / 120;
  w[2] = (66 - 60 * u2 + 30 * u4 - 10 * u5) / 120;
  w[3] = (26 + 50 * u + 20 * u2 - 20 * u3 - 20 * u4 + 10 * u5) / 120;
  w[4] = (1 + 5 * u + 10 * u2 + 10 * u3 + 5 * u4 - 5 * u5) / 120;
  w[5] = u5 / 120;
  d[0] = -v * v * v * v / 24;
  d[1] = (-50 + 40 * u + 60 * u2 - 80 * u3 + 25 * u4) / 120;
  d[2] = (-120 * u + 120 * u3 - 50 * u4) / 120;
  d[3] = (50 + 40 * u - 60 * u2 - 80 * u3 + 50 * u4) / 120;
  d[4] = (5 + 20 * u + 30 * u2 + 20 * u3 - 25 * u4) / 120;
  d[5] = u4 / 24;
}

// The control fields and their (rho, z) derivatives at one epoch. The fields
// continue across the axis and, on a reflecting mesh, across z0 with their own
// parity, so ghost cells of any width fold back inside. Positions more than
// 2.5 control cells outside the other edges take the value there.
template <class Control>
KOKKOS_INLINE_FUNCTION void ControlSample(const Control& control, const ControlLattice& lat,
                                          int epoch, Real x, Real y, Real f[kControlFields],
                                          Real fr[kControlFields], Real fz[kControlFields]) {
  const Real g = kControlGhost;
  const bool across = x < 0, below = lat.reflect && y < lat.z0;
  const Real rho = fabs(x), z = below ? 2 * lat.z0 - y : y;
  const Real tr = fmin(fmax(rho / lat.dr - 0.5, 2 - g), lat.nr + g - 3) + g;
  const Real tz = fmin(fmax((z - lat.z0) / lat.dz - 0.5, 2 - g), lat.nz + g - 3) + g;
  const int ir = static_cast<int>(fmin(floor(tr), lat.nr + 2 * g - 4));
  const int iz = static_cast<int>(fmin(floor(tz), lat.nz + 2 * g - 4));
  Real wr[6], dr[6], wz[6], dz[6];
  SplineWeights(tr - ir, wr, dr);
  SplineWeights(tz - iz, wz, dz);
  for (int k = 0; k < kControlFields; ++k) f[k] = fr[k] = fz[k] = 0;
  for (int b = 0; b < 6; ++b)
    for (int a = 0; a < 6; ++a)
      for (int k = 0; k < kControlFields; ++k) {
        const Real value = control(epoch * kControlFields + k, iz - 2 + b, ir - 2 + a);
        f[k] += wz[b] * wr[a] * value;
        fr[k] += wz[b] * dr[a] * value / lat.dr;
        fz[k] += dz[b] * wr[a] * value / lat.dz;
      }
  // Rotation by pi about the axis reverses the radial direction (cos psi) and
  // reflection in z0 the vertical one (sin psi). A derivative normal to the
  // fold changes sign once more.
  for (int k = 0; k < kControlFields; ++k) {
    const Real pr = across && k == 3 ? -1 : 1, pz = below && k == 4 ? -1 : 1;
    f[k] *= pr * pz;
    fr[k] *= pr * pz * (across ? -1 : 1);
    fz[k] *= pr * pz * (below ? -1 : 1);
  }
}

// Plateau centre and half-width with their (rho, z) gradients at one control
// epoch: p[0] = c, p[1] = D, grad[k][0] = dp[k]/drho, grad[k][1] = dp[k]/dz.
template <class Control>
KOKKOS_INLINE_FUNCTION void MapParameters(const Control& control, const ControlLattice& lat,
                                          const MapShape& shape, int epoch, Real x, Real y,
                                          Real p[2], Real grad[2][2]) {
  Real f[kControlFields], fr[kControlFields], fz[kControlFields];
  ControlSample(control, lat, epoch, x, y, f, fr, fz);
  // The control weights are nonnegative, so the variance is too, up to
  // rounding. No branch depends on its sign: neighbouring blocks evaluate the
  // same point with different rounding and must agree on the map.
  const Real mean = f[1] / f[0], second = f[2] / f[0];
  const Real variance = second - mean * mean;
  const Real c2 = shape.coverage * shape.coverage, floor2 = shape.floor * shape.floor;
  p[0] = mean;
  p[1] = sqrt(fmax(floor2 + c2 * variance, 0.25 * floor2));
  for (int d = 0; d < 2; ++d) {
    const Real g0 = d ? fz[0] : fr[0], g1 = d ? fz[1] : fr[1], g2 = d ? fz[2] : fr[2];
    grad[0][d] = (g1 - mean * g0) / f[0];
    const Real dvar = (g2 - second * g0) / f[0] - 2 * mean * grad[0][d];
    grad[1][d] = c2 * dvar / (2 * p[1]);
  }
}

// Sector-map parameter a = (a[0], a[1]) and its (rho, z) gradients at one
// control epoch, grad[k][0] = da[k]/drho, grad[k][1] = da[k]/dz.
template <class Control>
KOKKOS_INLINE_FUNCTION void SectorParameters(const Control& control, const ControlLattice& lat,
                                             const SectorShape& shape, int epoch, Real x,
                                             Real y, Real a[2], Real grad[2][2]) {
  for (int k = 0; k < 2; ++k) a[k] = grad[k][0] = grad[k][1] = 0;
  if (!(shape.coverage > 0)) return;
  Real f[kControlFields], fr[kControlFields], fz[kControlFields];
  ControlSample(control, lat, epoch, x, y, f, fr, fz);
  const Real m[2] = {f[3] / f[0], f[4] / f[0]}, centre = f[1] / f[0];
  const Real width = sqrt(fmax(0., 1 - m[0] * m[0] - m[1] * m[1]) + shape.floor * shape.floor);
  Real rate = 0;
  const Real taper = shape.taper > 0 ? Ramp((1 - centre) / shape.taper, rate) : 1;
  const Real denom = 1 + shape.coverage * width, gain = taper / denom;
  for (int k = 0; k < 2; ++k) a[k] = m[k] * gain;
  for (int d = 0; d < 2; ++d) {
    const Real g0 = d ? fz[0] : fr[0];
    const Real dm[2] = {((d ? fz[3] : fr[3]) - m[0] * g0) / f[0],
                        ((d ? fz[4] : fr[4]) - m[1] * g0) / f[0]};
    const Real dcentre = ((d ? fz[1] : fr[1]) - centre * g0) / f[0];
    const Real dwidth = -(m[0] * dm[0] + m[1] * dm[1]) / width;
    const Real dtaper = shape.taper > 0 ? -rate * dcentre / shape.taper : 0;
    const Real dgain = dtaper / denom - taper * shape.coverage * dwidth / (denom * denom);
    for (int k = 0; k < 2; ++k) grad[k][d] = dm[k] * gain + m[k] * dgain;
  }
}

struct MapPoint {
  Real mu, jac, dc, dd;  // M, dM/dxi, dM/dc and dM/dD at fixed xi
};

struct MapNorm {
  Real c, d, s, w, w_c, pole, p0, span, p0_c, p0_d, span_c, span_d;

  // tanh(x) and log(cosh(x)) from one exponential.
  KOKKOS_INLINE_FUNCTION static void Hyperbolic(Real x, Real& tangent, Real& logcosh) {
    const Real a = fabs(x), e = exp(-2 * a), t = (1 - e) / (1 + e);
    tangent = x < 0 ? -t : t;
    logcosh = a + log1p(e) - 0.6931471805599453;
  }
  // P and its derivatives in g, c and D.
  KOKKOS_INLINE_FUNCTION void Profile(Real g, Real& p, Real& pg, Real& pc, Real& pd) const {
    const Real xa = (g - c + d) / s, xb = (g - c - d) / s, kappa = s / d;
    Real ta, tb, la, lb;
    Hyperbolic(xa, ta, la);
    Hyperbolic(xb, tb, lb);
    const Real lift = la - lb;
    p = s * lift;
    pg = ta - tb;
    pc = -pg;
    pd = kappa * lift + ta + tb - kappa * (xa * ta - xb * tb);
  }
  KOKKOS_INLINE_FUNCTION MapNorm(Real centre, Real half, const MapShape& shape)
      : c(centre), d(half), s(shape.edge * half), w(shape.concentration), w_c(0),
        pole(shape.pole) {
    // Bands concentrated on the momentum pole are thin in colatitude and set
    // the psi step. The concentrated share falls smoothly to zero as the
    // plateau centre comes within the taper distance of the pole, where the
    // base grid, with its pole cap, takes over.
    if (shape.taper > 0) {
      Real rate;
      w *= Ramp((1 - centre) / shape.taper, rate);
      w_c = -shape.concentration * rate / shape.taper;
    }
    Real p1, pg, p1_c, p1_d;
    Profile(0, p0, pg, p0_c, p0_d);
    Profile(1, p1, pg, p1_c, p1_d);
    span = p1 - p0;
    span_c = p1_c - p0_c;
    span_d = p1_d - p0_d;
  }
  // The map at xi in [-1,1]; the two hemispheres mirror each other. A guess
  // of |mu| from a nearby map, when given, starts the solve next to its root.
  KOKKOS_INLINE_FUNCTION MapPoint operator()(Real xi, Real guess = -1) const {
    const Real x = fmin(fabs(xi), 1.), sign = xi < 0 ? -1 : 1;
    // Newton on the increasing function F inside a bracket, bisecting
    // whenever a step leaves it or fails to halve the previous step. The last
    // profile is kept once the step is below rounding.
    Real lo = 0, hi = 1, p = 0, pg = 0, pc = 0, pd = 0, slope = 1, last = 1;
    Real g = guess >= 0 ? MapLatitude(guess, pole) : x;
    if (x <= 0) g = 0;
    if (x >= 1) g = 1;
    for (int it = 0; it < 200; ++it) {
      Profile(g, p, pg, pc, pd);
      slope = (1 - w) + w * pg / span;
      if (x <= 0 || x >= 1) break;
      const Real value = (1 - w) * g + w * (p - p0) / span - x;
      if (value > 0) hi = g; else lo = g;
      Real step = -value / slope;
      if (fabs(value) <= 3e-16 || fabs(step) <= 4e-16) break;
      if (!(g + step > lo && g + step < hi) || fabs(step) > 0.5 * last)
        step = 0.5 * (lo + hi) - g;
      last = fabs(step);
      g += step;
      if (hi - lo <= 4e-16) {
        Profile(g, p, pg, pc, pd);
        slope = (1 - w) + w * pg / span;
        break;
      }
    }
    // dF/dc and dF/dD at fixed g; the taper moves the share w with c.
    const Real shift = w_c * ((p - p0) / span - g);
    const Real fc = w * ((pc - p0_c) * span - (p - p0) * span_c) / (span * span) + shift;
    const Real fd = w * ((pd - p0_d) * span - (p - p0) * span_d) / (span * span);
    Real dmu;
    const Real latitude = BaseLatitude(g, pole, dmu);
    MapPoint out;
    out.mu = sign * latitude;
    out.jac = dmu / slope;
    out.dc = -sign * dmu * fc / slope;
    out.dd = -sign * dmu * fd / slope;
    return out;
  }
};

// The sector map at one position: psi, dS/deta and the derivatives of psi in
// the two components of a, at fixed eta.
struct SectorPoint {
  Real psi, jac, da[2];
};
struct SectorMap {
  Real a[2];
  KOKKOS_INLINE_FUNCTION SectorPoint operator()(Real eta) const {
    const Real c = cos(eta), sn = sin(eta);
    // q = conj(a) zeta; psi - eta = -2 arg(1 + q) lies inside (-pi, pi).
    const Real qr = a[0] * c + a[1] * sn, qi = a[0] * sn - a[1] * c;
    const Real norm = (1 + qr) * (1 + qr) + qi * qi;
    SectorPoint out;
    out.psi = eta - 2 * atan2(qi, 1 + qr);
    out.jac = (1 - a[0] * a[0] - a[1] * a[1]) / norm;
    // zeta / (1 + q) = (ur + i ui).
    const Real ur = (c * (1 + qr) + sn * qi) / norm, ui = (sn * (1 + qr) - c * qi) / norm;
    out.da[0] = -2 * ui;
    out.da[1] = 2 * ur;
    return out;
  }
};

}  // namespace boltzmann
#endif  // BOLTZMANN_MOMENTUM_MAP_HPP_
