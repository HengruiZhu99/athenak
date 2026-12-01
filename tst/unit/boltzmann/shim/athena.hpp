// Host stand-in for athena.hpp: lets header-only Boltzmann helpers that need only
// Real and KOKKOS_INLINE_FUNCTION compile without Kokkos (see
// angular_momentum_converter.cpp).
#ifndef ATHENA_HPP_
#define ATHENA_HPP_
#include <cmath>
using Real = double;
using std::fabs;
using std::fmax;
using std::fmin;
#define KOKKOS_INLINE_FUNCTION inline
// angular_momentum.hpp: skip the Kokkos reduction identity of its device tally.
#define BOLTZMANN_ANGULAR_MOMENTUM_HOST_ONLY
#endif  // ATHENA_HPP_
