// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
#ifndef Z4C_HYPERBOLOIDAL_UNITS_HPP_
#define Z4C_HYPERBOLOIDAL_UNITS_HPP_

// Unit convention of the hyperboloidal solver.
//
// The compact coordinates x^i are dimensionless and scri is at |x|=1. Every other quantity
// is measured in units of the reference mass M0 (units::mass). The reference slice approaches
// a hyperboloid of curvature radius units::length = 3 M0, so that
//   K -> -3/length = -1/M0,   Omega -> (1-r^2)/(2 length),
//   alpha -> (1+r^2)/(2 length),   beta^i -> -x^i/length   towards scri.
// Length weights w (a quantity scales as length^w): time +1; Omega, the rescaled lapse, the
// shift, K, Theta -1; B_i +1; chi, the conformal metric, A_ij, Lambda^i, D^i 0.
//
// The default is M0 = 1. Defining Z4C_HYPERBOLOIDAL_LEGACY_UNITS selects the earlier
// convention M0 = 1/3, for which length = 1 exactly and every factor below is the identity.
// Checkpoints and initial-data files of the two conventions are not interchangeable.
namespace z4c_hyperboloidal {
namespace units {
#ifdef Z4C_HYPERBOLOIDAL_LEGACY_UNITS
inline constexpr double mass = 1. / 3.;
inline constexpr const char *name = "M0=1/3";
#else
inline constexpr double mass = 1.;
inline constexpr const char *name = "M0=1";
#endif
inline constexpr double length = 3 * mass;
inline constexpr double length2 = length * length;
#ifdef Z4C_HYPERBOLOIDAL_LEGACY_UNITS
static_assert(length == 1., "legacy units require an exact unit curvature radius");
#endif
}  // namespace units
}  // namespace z4c_hyperboloidal
#endif
