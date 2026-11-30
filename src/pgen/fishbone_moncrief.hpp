//========================================================================================
// AthenaXXX astrophysical plasma code
// Licensed under the 3-clause BSD License (the "LICENSE").
//========================================================================================
// Equatorial Fishbone-Moncrief gas in Kerr spacetime, G=M=c=1 (FM 1976, Eq. 3.6).
#ifndef PGEN_FISHBONE_MONCRIEF_HPP_
#define PGEN_FISHBONE_MONCRIEF_HPP_

#include "athena.hpp"

namespace fishbone_moncrief {

// The constant rotation-law parameter is u^t u_phi. At the pressure maximum
// the circular orbit is geodesic, which fixes its value and sign.
KOKKOS_INLINE_FUNCTION
Real AngularMomentumAtPeak(Real a, Real r, bool prograde) {
  const Real sign = prograde ? 1.0 : -1.0;
  const Real num = sign*(SQR(r*r) + SQR(a*r) - 2.0*SQR(a)*r)
                   - a*(r*r - a*a)*sqrt(r);
  const Real denom = SQR(r) - 3.0*r + sign*2.0*a*sqrt(r);
  return num/(r*sqrt(r)*denom);
}

struct CircularOrbit {
  Real ut, omega;
};

// In BL coordinates, normalize the circular four-velocity and impose
// u^t u_phi = ell, using alpha^2, g_phiphi and the frame-dragging frequency.
KOKKOS_INLINE_FUNCTION
CircularOrbit Orbit(Real a, Real r, Real sin_theta, Real ell) {
  const Real sin2 = SQR(sin_theta);
  const Real delta = SQR(r) - 2.0*r + SQR(a);
  const Real sigma = SQR(r) + SQR(a)*(1.0 - sin2);
  const Real aa = SQR(SQR(r) + SQR(a)) - delta*SQR(a)*sin2;
  const Real alpha2 = sigma*delta/aa;
  const Real gpp = aa*sin2/sigma;
  const Real ut2 = (1.0 + sqrt(1.0 + 4.0*SQR(ell)*alpha2/gpp))/(2.0*alpha2);
  return {sqrt(ut2), 2.0*a*r/aa + ell/(gpp*ut2)};
}

// The enthalpy integral is ln(u^t) - ell*Omega, relative to the inner edge.
KOKKOS_INLINE_FUNCTION
Real Potential(Real a, Real r, Real sin_theta, Real ell) {
  if (!(sin_theta > 0.0 && r > 1.0 + sqrt(fmax(0.0, 1.0 - SQR(a))))) return -HUGE_VAL;
  const auto orbit = Orbit(a, r, sin_theta, ell);
  return log(orbit.ut) - ell*orbit.omega;
}

}  // namespace fishbone_moncrief
#endif  // PGEN_FISHBONE_MONCRIEF_HPP_
