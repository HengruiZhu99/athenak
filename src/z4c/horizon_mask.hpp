#ifndef Z4C_HORIZON_MASK_HPP_
#define Z4C_HORIZON_MASK_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file horizon_mask.hpp
//! \brief Device test "is (rho, z) inside the accepted Cartoon m=0 surface(s)", built from
//! the restart-authoritative finder state, for diagnostics and refinement criteria that
//! must not depend on the interior of the apparent horizon.

#include <algorithm>
#include <cmath>

#include "athena.hpp"
#include "z4c/z4c_restart.hpp"

namespace z4c {

struct HorizonMask {
  static constexpr int kSamples = 129;
  int nsurface = 0;       // 0: no accepted surface, nothing is inside
  Real scale = 1.0;       // inside means r < scale * R(theta)
  DvceArray2D<Real> radius;  // R at theta_k = k pi / (kSamples - 1) about (0, center)
  DvceArray1D<Real> center;

  KOKKOS_INLINE_FUNCTION
  bool Inside(const Real rho, const Real z) const {
    const Real pi = 3.14159265358979323846;
    for (int s = 0; s < nsurface; ++s) {
      const Real dz = z - center(s);
      const Real position = Kokkos::atan2(rho, dz) / pi * (kSamples - 1);
      const int n = Kokkos::min(kSamples - 2,
                                Kokkos::max(0, static_cast<int>(position)));
      const Real r = scale * (radius(s, n) +
                              (position - n) * (radius(s, n + 1) - radius(s, n)));
      if (rho * rho + dz * dz < r * r) return true;
    }
    return false;
  }
};

//! Sample R(theta) = sum_l c_l sqrt((2l+1)/(4 pi)) P_l(cos theta) of each accepted
//! surface. A non-positive scale, no accepted surface or a non-positive radius gives the
//! empty mask.
inline HorizonMask BuildHorizonMask(const Z4cM0FastFlowRestartState &state,
                                    const Real scale) {
  HorizonMask mask;
  mask.scale = scale;
  const int surfaces = (state.converged && scale > 0.0) ? state.center_count : 0;
  const int modes =
      surfaces > 0 ? static_cast<int>(state.coefficients.size()) / surfaces : 0;
  Kokkos::realloc(mask.radius, std::max(surfaces, 1), HorizonMask::kSamples);
  Kokkos::realloc(mask.center, std::max(surfaces, 1));
  if (surfaces <= 0 || modes <= 0) return mask;
  auto radius = Kokkos::create_mirror_view(mask.radius);
  auto center = Kokkos::create_mirror_view(mask.center);
  const Real pi = 3.14159265358979323846;
  for (int s = 0; s < surfaces; ++s) {
    center(s) = s == 0 ? state.center_z0 : state.center_z1;
    for (int n = 0; n < HorizonMask::kSamples; ++n) {
      const Real x = std::cos(pi * n / (HorizonMask::kSamples - 1));
      Real previous = 0.0, legendre = 1.0, value = 0.0;
      for (int l = 0; l < modes; ++l) {
        value += state.coefficients[s * modes + l] *
                 std::sqrt((2 * l + 1) / (4 * pi)) * legendre;
        const Real next = ((2 * l + 1) * x * legendre - l * previous) / (l + 1);
        previous = legendre;
        legendre = next;
      }
      if (!std::isfinite(value) || value <= 0.0) return mask;
      radius(s, n) = value;
    }
  }
  Kokkos::deep_copy(mask.radius, radius);
  Kokkos::deep_copy(mask.center, center);
  mask.nsurface = surfaces;
  return mask;
}

//! Sphere of the given radius about the origin (tests of masked code without a horizon).
inline HorizonMask BuildSphereMask(const Real radius) {
  HorizonMask mask;
  Kokkos::realloc(mask.radius, 1, HorizonMask::kSamples);
  Kokkos::realloc(mask.center, 1);
  if (!(radius > 0.0)) return mask;
  Kokkos::deep_copy(mask.radius, radius);
  Kokkos::deep_copy(mask.center, 0.0);
  mask.nsurface = 1;
  return mask;
}

}  // namespace z4c
#endif  // Z4C_HORIZON_MASK_HPP_
