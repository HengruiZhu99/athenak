// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
#ifndef TST_Z4C_HYPERBOLOIDAL_FIELD_UNITS_HPP_
#define TST_Z4C_HYPERBOLOIDAL_FIELD_UNITS_HPP_
// Length weights of the stored fields (docs/z4c_hyperboloidal/units.md), for tests that
// must state the same physical configuration and the same dimensionless tolerances in
// every unit convention. With units::length == 1 every factor below is exactly 1.
#include <cmath>
#include "z4c_hyperboloidal/units.hpp"
namespace z4c_hyperboloidal {
namespace test_units {
// Slots 13 (P+3/L), 14 (Theta), 18 (alpha offset) and 22:24 (beta offset): -1.
// Slots 19:21 (B_i): +1. chi, metric, A_ij, Lambda^i, D^i: 0.
constexpr int Weight(int field) {
  return field == 13 || field == 14 || field == 18 || (field >= 22 && field < 25) ? -1
       : field >= 19 && field < 22 ? 1 : 0;
}
// units::length^w
inline double Power(int w) {
  double out = 1;
  for (int i = 0; i < (w < 0 ? -w : w); ++i) out *= units::length;
  return w < 0 ? 1 / out : out;
}
// A stored field value of legacy size q is q*Field(f) in the current units.
inline double Field(int field) { return Power(Weight(field)); }
// Multiplying a time derivative of field f by RateToLegacy(f) removes its units
// (the rate has weight Weight(f)-1), giving the number the legacy convention reports.
inline double RateToLegacy(int field) { return Power(1 - Weight(field)); }
}  // namespace test_units
}  // namespace z4c_hyperboloidal
#endif
