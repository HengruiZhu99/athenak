// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
#ifndef Z4C_HYPERBOLOIDAL_FIELDS_HPP_
#define Z4C_HYPERBOLOIDAL_FIELDS_HPP_

#include <array>
#include <string_view>
#include "athena.hpp"

namespace z4c_hyperboloidal {
// Point values in the shared Cartesian tensor frame on every mesh chart.
// These are not the 25-variable standard Z4c layout. With L=units::length, slot 13 is
// P+3/L, where P=K-2*Theta; slot 18 is alpha-(1+r^2)/(2L) and slots 22:24 are
// beta^i+x^i/L. The names below are identifiers (AMR criteria, outputs, checkpoints)
// and keep their L=1 spelling.
struct Fields {
  static constexpr int count=31, independent_count=26;
  static constexpr int chi=0, metric=1, curvature=7, trace=13, theta=14;
  static constexpr int lambda=15, lapse=18, B=19, shift=22, D=25, source=28;
  static constexpr std::array<std::string_view,count> names={
    "chi","gxx-1","gxy","gxz","gyy-1","gyz","gzz-1",
    "Axx","Axy","Axz","Ayy","Ayz","Azz","P+3","Theta",
    "Lambda_x","Lambda_y","Lambda_z","alpha-(1+r2)/2",
    "B_x","B_y","B_z","beta_x+x","beta_y+y","beta_z+z",
    "D_x","D_y","D_z","J_x","J_y","J_z"};
  KOKKOS_INLINE_FUNCTION static bool NeedsBulkHessian(int f) {
    return f < curvature || f == lapse || (f >= shift && f < D);
  }

  // Capacity of dense slope and jet storage for either choice of evolved components.
  static constexpr int max_independent=28;

  // Default layout (zz components solved algebraically). The evolution code uses
  // IndependentFields below, which also covers evolve_all_components; these remain for
  // tests and tools of the default layout.
  KOKKOS_INLINE_FUNCTION static int IndependentSlot(int f) { return f-(f>6)-(f>12); }
  KOKKOS_INLINE_FUNCTION static bool Independent(int f) {
    return f>=0 && f<28 && f!=6 && f!=12;
  }
};

// Which stored fields are evolved and exchanged as slopes. By default the zz components
// of the conformal metric (slot 6) and of the trace-free curvature (slot 12) are solved
// from det(gamma)=1 and gamma^ij A_ij=0. With all=true (evolve_all_components) they are
// evolved like the other ten and the two constraints are enforced by projection.
// Dense storage omits the fields that are not evolved; the three sources never are.
struct IndependentFields {
  bool all=false;
  KOKKOS_INLINE_FUNCTION int Count() const { return all ? 28 : 26; }
  KOKKOS_INLINE_FUNCTION bool Has(int f) const {
    return f>=0 && f<28 && (all || (f!=6 && f!=12));
  }
  KOKKOS_INLINE_FUNCTION int Slot(int f) const { return all ? f : f-(f>6)-(f>12); }
  KOKKOS_INLINE_FUNCTION int Field(int slot) const {
    if (all) return slot;
    int f=slot;
    if (f>=6) ++f;
    if (f>=12) ++f;
    return f;
  }
};

enum class PointStatus : int {
  success=0, invalid_input=1, invalid_geometry=2, invalid_assembly=3,
  invalid_gauge=4, invalid_auxiliary=5, cfl_exceeded=6, nonfinite_rhs=7
};
}  // namespace z4c_hyperboloidal
#endif
