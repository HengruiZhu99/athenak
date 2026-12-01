// Finite-volume face averages in (rho,z,mu,psi). Each ordinate stores a
// phase-cell average. Directions 0..3 label faces, 4 labels the volume source.
#ifndef BOLTZMANN_FOURTH_ORDER_HPP_
#define BOLTZMANN_FOURTH_ORDER_HPP_
#include "athena.hpp"
#include "boltzmann/momentum_map.hpp"

namespace boltzmann {
// SetNeighbors stores the coarser neighbor in the fine block's transverse
// child slot. Both slots occur on meridional faces of a 2:1 mesh.
template <class NeighborView>
KOKKOS_INLINE_FUNCTION bool HasCoarserFace(const NeighborView& neighbors, int m,
                                          int side, int level) {
  for (int child = 0; child < 2; ++child) {
    const auto& nb = neighbors(m, 4 * side + child);
    if (nb.gid >= 0 && nb.lev < level) return true;
  }
  return false;
}

struct PhaseCell {
  int i, j, band, sector;
  KOKKOS_INLINE_FUNCTION PhaseCell Shift(int d, int step, int sectors) const {
    PhaseCell p = *this;
    if (d == 0) p.i += step;
    if (d == 1) p.j += step;
    if (d == 2) p.band += step;
    if (d == 3) {
      // Reconstruction moves at most four bins on a resolved periodic grid.
      // Keep a general wrap for coarse grids and shifts spanning several turns.
      const int shifted = sector + step;
      if (shifted < -sectors || shifted >= 2 * sectors) {
        p.sector = shifted % sectors;
        if (p.sector < 0) p.sector += sectors;
      } else {
        p.sector = shifted < 0 ? shifted + sectors
                              : shifted >= sectors ? shifted - sectors : shifted;
      }
    }
    return p;
  }
  KOKKOS_INLINE_FUNCTION Real Read(const DvceArray5D<Real>& a, int m,
                                   int sectors) const {
    return a(m, band * sectors + sector, 0, j, i);
  }
};

struct PhaseFace {
  int d, m, hemisphere, sectors;
  DvceArray5D<Real> state, speed;
  // Theta latitude rule: mu-face weights (band, upwind side, stencil). Empty
  // for the uniform quartic in mu.
  DvceArray3D<Real> latitude;
  // Adaptive latitude map: the per-cell table with each band's mean dmu/dxi.
  // Empty on a grid whose bands have equal measure.
  DvceArray5D<Real> jacobian;
  // Angular-momentum state, weighted flux reconstruction: radial face weights by global
  // face index (origin + local i), upwind side and stencil cell. Empty otherwise.
  DvceArray3D<Real> radial;
  int origin = 0;

  KOKKOS_INLINE_FUNCTION Real Mean(PhaseCell p) const {
    const Real right = p.Read(state, m, sectors);
    return d == 4 ? right
                  : 0.5 * (right +
                           p.Shift(d, -1, sectors).Read(state, m, sectors));
  }

  KOKKOS_INLINE_FUNCTION Real Reconstruct(PhaseCell p, Real velocity) const {
    if (d == 4) return p.Read(state, m, sectors);
    int start = velocity >= 0 ? -3 : -2;
    if (d == 0 && radial.extent(0) > 0) {
      Real result = 0;
      for (int k5 = 0; k5 < 5; ++k5)
        result += radial(p.i + origin, start + 3, k5) *
                  p.Shift(d, start + k5, sectors).Read(state, m, sectors);
      return result;
    }
    if (d == 2) {
      int k = p.band % hemisphere;
      const int side = start == -3 ? 0 : 1;
      start = Kokkos::max(-k, Kokkos::min(start, hemisphere - k - 5));
      if (latitude.extent(0) > 0) {
        Real result = 0;
        for (int k5 = 0; k5 < 5; ++k5)
          result += latitude(p.band, side, k5) *
                    p.Shift(d, start + k5, sectors).Read(state, m, sectors);
        return result;
      }
    }
    // Integral-constrained quartic evaluated at the common face. Latitude
    // stencils slide into the same hemisphere at its two zero-flux boundaries.
    constexpr int w[4][5] = {{-3, 17, -43, 77, 12},
                             {2, -13, 47, 27, -3},
                             {-3, 27, 47, -13, 2},
                             {12, 77, -43, 17, -3}};
    Real result = 0;
    for (int k = 0; k < 5; ++k)
      result += w[start + 4][k] *
                p.Shift(d, start + k, sectors).Read(state, m, sectors);
    return result / 60;
  }

  template <bool latitude_integrated = false>
  KOKKOS_INLINE_FUNCTION Real Product(PhaseCell p) const {
    Real a = p.Read(speed, m, sectors);
    Real laplace = 0, covariance = 0;
    for (int t = 0; t < 4; ++t) {
      if (t == d || (latitude_integrated && t == 2)) continue;
      int k = p.band % hemisphere;
      if (t == 2 && (k == 0 || k == hemisphere - 1)) {
        const int sign = k == 0 ? 1 : -1;
        auto p1 = p.Shift(t, sign, sectors), p2 = p.Shift(t, 2 * sign, sectors);
        Real a1 = p1.Read(speed, m, sectors), a2 = p2.Read(speed, m, sectors);
        laplace += 2 * a - 5 * a1 + 4 * a2 -
                   p.Shift(t, 3 * sign, sectors).Read(speed, m, sectors);
        covariance +=
            (-3 * a + 4 * a1 - a2) * (-3 * Mean(p) + 4 * Mean(p1) - Mean(p2));
      } else {
        auto left = p.Shift(t, -1, sectors), right = p.Shift(t, 1, sectors);
        Real lo = left.Read(speed, m, sectors),
             hi = right.Read(speed, m, sectors);
        laplace += hi - 2 * a + lo;
        covariance += (hi - lo) * (Mean(right) - Mean(left));
      }
    }
    Real average = a + laplace / 24;
    return average * Reconstruct(p, average) + covariance / 48;
  }
  KOKKOS_INLINE_FUNCTION Real
  PolarFlux(PhaseCell p, int offset,
            const Kokkos::Array<DvceArray5D<Real>, 3>& coeff) const {
    Real result = Product<true>(p);
    const Real v = p.Read(speed, m, sectors), center = Reconstruct(p, v);
    // The cubic acts on the mean of f over dmu, the stored mean divided by the
    // band measure. A uniform f then leaves only the mean-rate term.
    const bool mapped = jacobian.extent(0) > 0;
    const int bands = mapped ? jacobian.extent_int(1) / map_slot::count : 0;
    auto measure = [&](int band) {
      return jacobian(m, map_slot::jacobian * bands + band, 0, p.j, p.i);
    };
    int c = 0;
    for (int k = 0; k < 4; ++k)
      if (offset + k != 0) {
        const Real ratio = mapped ? measure(p.band) / measure(p.band + offset + k) : 1;
        result += p.Read(coeff[c++], m, sectors) *
                  (ratio * Reconstruct(p.Shift(2, offset + k, sectors), v) - center);
      }
    return result;
  }
};
}  // namespace boltzmann
#endif
