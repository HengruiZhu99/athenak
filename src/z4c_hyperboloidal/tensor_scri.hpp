// Ported from scri-ko01 src/z4c/hyperboloidal/tensor_scri.hpp; mathematical
// expressions retained. Native integration has no legacy driver dependency.
// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
#ifndef Z4C_HYPERBOLOIDAL_NATIVE_TENSOR_SCRI_HPP_
#define Z4C_HYPERBOLOIDAL_NATIVE_TENSOR_SCRI_HPP_

#include "z4c_hyperboloidal/conformal_rhs.hpp"
#include "z4c_hyperboloidal/units.hpp"

namespace z4c_hyperboloidal {

// Weak regularity traces in the selected alpha=1/L, K=-3/L, chi*g^{nn}=1
// scri normalization (L=units::length). No field is projected. With g=I and radial
// fields, C_A,rr = A_rr + 2 chi_r/3 and C_Lambda = Lambda, as in the 1D scheme.
// The general expression retains all metric connection and angular derivatives.
// Both traces are dimensionless: C_A = A_ij - L [chi DbarDbar Omega]^TF, because
// Omega and its derivatives carry length weight -1 and A_ij weight 0.
template<typename T>
KOKKOS_INLINE_FUNCTION
Z4cRHS<T> ScriRegularityTraces(const Z4cJet<T>&u,const OmegaJet<T>&o,
    const SpatialGeometry<T> *metric_geometry=nullptr,
    const SpatialGeometry<T> *penrose_geometry=nullptr) {
  Z4cRHS<T> result{};
  const auto geometry=metric_geometry ? *metric_geometry : Geometry(u.metric);
  ScalarJet<T> omega{};omega.value=o.omega;
  for(int i=0;i<3;++i){omega.d[i]=o.gradient[i];
    for(int j=0;j<3;++j)omega.dd[i][j]=o.hessian[i][j];}
  // Use the same Penrose connection as this branch's native ConformalRHS.
  const auto penrose=penrose_geometry ? *penrose_geometry : Geometry(PenroseMetric(u.metric,u.chi));
  T chi_hessian[3][3]{};
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
    chi_hessian[i][j]=omega.dd[i][j];
    for(int k=0;k<3;++k)chi_hessian[i][j]-=penrose.connection[k][i][j]*omega.d[k];
    chi_hessian[i][j]*=u.chi.value;
  }
  T tr=0;
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)
    tr+=geometry.inverse[i][j]*chi_hessian[i][j];
  for(int i=0;i<3;++i){result.lambda[i]=u.lambda.value[i]-geometry.contracted[i];
    for(int j=0;j<3;++j)result.a[i][j]=u.a.k[i][j]
      -T(units::length)*chi_hessian[i][j]+u.metric.g[i][j]*T(units::length)*tr/3;}
  return result;
}


// First-order directional AD. Only algebra is needed by the combined pole
// numerators, so no finite differences, third metric jets or Omega division enter.
template <typename T> struct ScriDual {
  T value{}, derivative{};
  KOKKOS_INLINE_FUNCTION ScriDual() = default;
  KOKKOS_INLINE_FUNCTION ScriDual(T v) : value(v) {}
  KOKKOS_INLINE_FUNCTION ScriDual(T v, T d) : value(v), derivative(d) {}
  KOKKOS_INLINE_FUNCTION ScriDual &operator+=(const ScriDual &b) {
    value += b.value; derivative += b.derivative; return *this;
  }
  KOKKOS_INLINE_FUNCTION ScriDual &operator-=(const ScriDual &b) {
    value -= b.value; derivative -= b.derivative; return *this;
  }
};
template <typename T> KOKKOS_INLINE_FUNCTION
ScriDual<T> operator+(ScriDual<T> a, const ScriDual<T> &b) {return a += b;}
template <typename T> KOKKOS_INLINE_FUNCTION
ScriDual<T> operator-(ScriDual<T> a, const ScriDual<T> &b) {return a -= b;}
template <typename T> KOKKOS_INLINE_FUNCTION
ScriDual<T> operator-(const ScriDual<T> &a) {return {-a.value, -a.derivative};}
template <typename T> KOKKOS_INLINE_FUNCTION
ScriDual<T> operator*(const ScriDual<T> &a, const ScriDual<T> &b) {
  return {a.value*b.value, a.derivative*b.value+a.value*b.derivative};
}
template <typename T> KOKKOS_INLINE_FUNCTION
ScriDual<T> operator/(const ScriDual<T> &a, const ScriDual<T> &b) {
  const T ratio=a.value/b.value;
  return {ratio,(a.derivative-ratio*b.derivative)/b.value};
}

template <typename T> struct TensorPole {
  Z4cRHS<T> geometry{};
  T lapse{};
};

// For stationary coordinate Omega, algebraically identical to the COMPLETE
// combined pole terms in ConformalRHS and UnfactoredReferenceGauge. Independent
// nonstationary normal data must not be passed as if this were that closure.
// Keeping this small first-jet evaluator allows AD
// through poles without differentiating unused Ricci/regular terms. Native value
// and independent finite-difference derivative tests guard against divergence.
// Length weights: reference_alpha, reference_beta, kappa1 and restoring (a rate) -1;
// kappa2 and slicing 0. Pole numerators: chi, A, Lambda -2; trace, theta, lapse -3.
template <typename T>
KOKKOS_INLINE_FUNCTION
TensorPole<T> TensorPoleSources(const Z4cJet<T> &u, const OmegaJet<T> &o,
    T reference_alpha, const T reference_beta[3], T kappa1, T kappa2,
    T slicing, T restoring, bool appendix_c = true, bool multiplicative = false) {
  TensorPole<T> out{};
  const auto &g = u.metric.g;
  const T det = g[0][0]*(g[1][1]*g[2][2]-g[1][2]*g[2][1])
      -g[0][1]*(g[1][0]*g[2][2]-g[1][2]*g[2][0])
      +g[0][2]*(g[1][0]*g[2][1]-g[1][1]*g[2][0]);
  T inverse[3][3]{}, gamma[3][3][3]{}, bar_gamma[3][3][3]{};
  for (int i = 0; i < 3; ++i)
  for (int j = 0; j < 3; ++j) {
    const int p = (i+1)%3, q = (i+2)%3, r = (j+1)%3, s = (j+2)%3;
    inverse[j][i] = (g[p][r]*g[q][s]-g[p][s]*g[q][r])/det;
  }
  const T alpha = u.alpha.value, chi = u.chi.value;
  T lapse_normal{};
  for(int i=0;i<3;++i)lapse_normal-=u.beta.value[i]*o.gradient[i];
  T gradient2{}, contracted[3]{}, zup[3]{}, z[3]{}, aup[3][3]{},dlogchi[3]{};
  for(int i=0;i<3;++i)dlogchi[i]=u.chi.d[i]/chi;
  for (int k = 0; k < 3; ++k)
  for (int i = 0; i < 3; ++i)
  for (int j = 0; j < 3; ++j) {
    for (int a = 0; a < 3; ++a) {
      const T dg = u.metric.dg[i][a][j]+u.metric.dg[j][a][i]-u.metric.dg[a][i][j];
      gamma[k][i][j] += T(.5)*inverse[k][a]*dg;
    }
    bar_gamma[k][i][j]=gamma[k][i][j]-T(.5)
      *((k==i?dlogchi[j]:T(0))+(k==j?dlogchi[i]:T(0)));
    for(int a=0;a<3;++a)
      bar_gamma[k][i][j]+=T(.5)*g[i][j]*inverse[k][a]*dlogchi[a];
    contracted[k] += inverse[i][j]*gamma[k][i][j];
  }
  for (int i = 0; i < 3; ++i) zup[i] = (u.lambda.value[i]-contracted[i])/T(2);
  for (int i = 0; i < 3; ++i)
  for (int j = 0; j < 3; ++j) {
    z[i] += g[i][j]*zup[j];
    gradient2 += chi*inverse[i][j]*o.gradient[i]*o.gradient[j];
    for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) aup[i][j] += inverse[i][a]*inverse[j][b]*u.a.k[a][b];
  }
  const T K = u.trace.value+T(2)*u.theta.value;
  auto &s = out.geometry;
  s.chi = T(2./3.)*chi*(alpha*K-T(3)*lapse_normal);
  s.trace = alpha*(K*K/T(3)-T(3)*gradient2+kappa1*(T(1)-kappa2)*u.theta.value);
  s.theta = alpha*(K*K/T(3)-T(3)*gradient2
      -kappa1*(T(2)+kappa2)*u.theta.value);
  if(!appendix_c)s.theta-=T(3)*lapse_normal*u.theta.value;
  T tensor[3][3]{}, trace{};
  for (int i = 0; i < 3; ++i)
  for (int j = 0; j < 3; ++j) {
    T hessian = o.hessian[i][j];
    for (int k = 0; k < 3; ++k) hessian -= bar_gamma[k][i][j]*o.gradient[k];
    tensor[i][j] = T(2)*alpha*chi*(hessian+z[i]*o.gradient[j]+z[j]*o.gradient[i]);
    trace += inverse[i][j]*tensor[i][j];
  }
  for (int i = 0; i < 3; ++i) {
    s.lambda[i] = -alpha*(T(4./3.)*K+T(2)*kappa1)*zup[i];
    for (int j = 0; j < 3; ++j) {
      s.a[i][j] = tensor[i][j]-g[i][j]*trace/T(3)+u.a.k[i][j]*(alpha*K-lapse_normal);
      s.lambda[i] -= T(2./3.)*alpha*inverse[i][j]*(T(2)*u.trace.d[j]+u.theta.d[j]);
      s.lambda[i] -= T(4)*alpha*aup[i][j]*o.gradient[j];
    }
  }
  const T delta_alpha = alpha-reference_alpha;
  out.lapse = -(alpha*alpha+T(4)*T(units::length)*slicing*o.omega*o.omega*alpha)
      *(u.trace.value+T(3)/T(units::length))
      -restoring*(multiplicative ? T(2)*alpha : alpha+reference_alpha)*delta_alpha;
  for (int i = 0; i < 3; ++i)
    out.lapse -= (alpha*u.beta.value[i]-reference_alpha*reference_beta[i])*o.gradient[i];
  return out;
}

// Stationary unit-sphere CMC compactification: Omega=(1-r^2)/(2L),
// alpha_ref=(1+r^2)/(2L), beta_ref=-x/L, L=units::length. Its third Omega
// derivatives vanish.
// Other compactifications must supply their third Omega derivatives explicitly;
// this adapter must not be silently used for them.
// restoring is the lapse restoring rate (length weight -1), i.e. the dimensionless
// outer_lapse_damping divided by L; slicing is dimensionless.
template <typename T>
KOKKOS_INLINE_FUNCTION
TensorPole<ScriDual<T>> TensorPoleNormalJet(const Z4cJet<T> &u,
    const OmegaJet<T> &o, const T x[3], const T direction[3], T kappa1, T kappa2,
    T slicing, T restoring, bool appendix_c = true, bool multiplicative = false) {
  using D = ScriDual<T>;
  Z4cJet<D> v{}; OmegaJet<D> omega{};
  auto scalar = [&](const ScalarJet<T> &a, ScalarJet<D> &b) {
    T derivative{};
    for (int d = 0; d < 3; ++d) derivative += direction[d]*a.d[d];
    b.value = D(a.value, derivative);
    for (int i = 0; i < 3; ++i) {
      derivative = T(0);
      for (int d = 0; d < 3; ++d) derivative += direction[d]*a.dd[d][i];
      b.d[i] = D(a.d[i], derivative);
    }
  };
  scalar(u.alpha, v.alpha); scalar(u.chi, v.chi);
  scalar(u.trace, v.trace); scalar(u.theta, v.theta);
  T alpha_ref = T(.5), dref{}, domega{};
  D beta_ref[3];
  for (int i = 0; i < 3; ++i) {
    alpha_ref += x[i]*x[i]/T(2); dref += x[i]*direction[i];
    domega += o.gradient[i]*direction[i];
    beta_ref[i] = D(-x[i]/T(units::length), -direction[i]/T(units::length));
    T dbeta{}, dlambda{};
    for (int d = 0; d < 3; ++d) {
      dbeta += direction[d]*u.beta.d[d][i]; dlambda += direction[d]*u.lambda.d[d][i];
    }
    v.beta.value[i] = D(u.beta.value[i], dbeta);
    v.lambda.value[i] = D(u.lambda.value[i], dlambda);
    T gradient_derivative{};
    for (int d = 0; d < 3; ++d) gradient_derivative += direction[d]*o.hessian[d][i];
    omega.gradient[i] = D(o.gradient[i], gradient_derivative);
    for (int j = 0; j < 3; ++j) {
      T dg{}, da{};
      for (int d = 0; d < 3; ++d) {dg += direction[d]*u.metric.dg[d][i][j]; da += direction[d]*u.a.dk[d][i][j];}
      v.metric.g[i][j] = D(u.metric.g[i][j], dg); v.a.k[i][j] = D(u.a.k[i][j], da);
      omega.hessian[i][j] = D(o.hessian[i][j]);
      for (int a = 0; a < 3; ++a) {
        T ddg{};
        for (int d = 0; d < 3; ++d) ddg += direction[d]*u.metric.ddg[d][a][i][j];
        v.metric.dg[a][i][j] = D(u.metric.dg[a][i][j], ddg);
      }
    }
  }
  omega.omega = D(o.omega, domega);
  return TensorPoleSources(v, omega,
      D(alpha_ref/T(units::length), dref/T(units::length)), beta_ref,
      D(kappa1), D(kappa2), D(slicing), D(restoring), appendix_c, multiplicative);
}

// Only the stationary normal lapse term in the scri poles depends on the shift.
struct SurfacePoleCache {
  TensorPole<ScriDual<Real>> pole;
  ScriDual<Real> lapse_normal;
};
KOKKOS_INLINE_FUNCTION ScriDual<Real> SurfaceLapseNormal(const Z4cJet<Real>& u,
    const OmegaJet<Real>& o, const Real n[3]) {
  ScriDual<Real> normal{};
  for (int a = 0; a < 3; ++a) {
    Real dbeta = 0, dgradient = 0;
    for (int k = 0; k < 3; ++k) {
      dbeta += n[k] * u.beta.d[k][a];
      dgradient += n[k] * o.hessian[k][a];
    }
    normal -= ScriDual<Real>(u.beta.value[a], dbeta) *
              ScriDual<Real>(o.gradient[a], dgradient);
  }
  return normal;
}
KOKKOS_INLINE_FUNCTION TensorPole<ScriDual<Real>> ShiftedSurfacePole(
    const SurfacePoleCache& cached, const Z4cJet<Real>& u,
    const OmegaJet<Real>& o, const Real n[3]) {
  const auto change = SurfaceLapseNormal(u,o,n) - cached.lapse_normal;
  auto pole = cached.pole;
  Real dchi = 0, dalpha = 0;
  for (int k = 0; k < 3; ++k) {
    dchi += n[k] * u.chi.d[k];
    dalpha += n[k] * u.alpha.d[k];
  }
  pole.geometry.chi -= ScriDual<Real>(2) * ScriDual<Real>(u.chi.value,dchi) * change;
  pole.lapse += ScriDual<Real>(u.alpha.value,dalpha) * change;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Real da = 0;
      for (int k = 0; k < 3; ++k) da += n[k] * u.a.dk[k][i][j];
      pole.geometry.a[i][j] -= ScriDual<Real>(u.a.k[i][j],da) * change;
    }
  }
  return pole;
}

// omega_normal is the normal derivative of Omega at scri, -1/units::length for the
// stationary compactification; pole/Omega -> (d pole/dn)/omega_normal.
template <typename T>
KOKKOS_INLINE_FUNCTION
Z4cRHS<T> TensorScriLimit(const Z4cRHS<T> &regular,
                         const TensorPole<ScriDual<T>> &pole, T omega_normal) {
  auto out = regular;
  out.chi += pole.geometry.chi.derivative/omega_normal;
  out.trace += pole.geometry.trace.derivative/omega_normal;
  out.theta += pole.geometry.theta.derivative/omega_normal;
  for (int i = 0; i < 3; ++i) {
    out.lambda[i] += pole.geometry.lambda[i].derivative/omega_normal;
    for (int j = 0; j < 3; ++j) out.a[i][j] += pole.geometry.a[i][j].derivative/omega_normal;
  }
  return out;
}
}  // namespace z4c_hyperboloidal
#endif  // Z4C_HYPERBOLOIDAL_NATIVE_TENSOR_SCRI_HPP_
