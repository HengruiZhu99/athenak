//========================================================================================
//! \file cartoon_m0_fastflow.hpp
//! \brief Axisymmetric m=0 adapter for the existing FastFlow horizon finder.
//========================================================================================
#ifndef Z4C_CARTOON_M0_FASTFLOW_HPP_
#define Z4C_CARTOON_M0_FASTFLOW_HPP_

#include <array>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "z4c/z4c_restart.hpp"

class MeshBlockPack;
class ParameterInput;

namespace z4c {

struct M0AdmSample {
  bool valid = false;
  Real spacing = 0.0;  // Larger physical meridional grid spacing, zero for analytic data.
  std::array<Real, 6> metric{};
  std::array<Real, 6> curvature{};
  std::array<Real, 18> metric_derivative{};
};

struct M0SurfacePoint {
  bool valid = false;
  Real expansion = 0.0;
  Real gradient_norm = 0.0;
  Real ingoing_expansion = 0.0;
  Real flow_residual = 0.0;
  Real area_factor = 0.0;  // dA/(dtheta dphi)
  Real spin_integrand_z = 0.0;
};

struct M0CandidateSummary {
  bool converged = false;
  std::string branch;
  std::string failure = "not_run";
  Real center_z = 0.0;
  Real axis_extremum_z = 0.0;
  Real center_lapse = 0.0;
  Real area = 0.0;
  Real irreducible_mass = 0.0;
  Real mass = 0.0;
  Real spin_z = 0.0;
  Real mean_radius = 0.0;
  Real minimum_radius = 0.0;
  Real direct_residual = 0.0;
  Real flow_residual = 0.0;
  Real fresh_initial_radius = 0.0;
  std::vector<Real> coefficients;
};

//! One accepted surface sampled at theta_k = k pi / (n - 1) about (rho, z) = (0, center_z).
struct M0SampledSurface {
  Real center_z = 0.0;
  std::vector<Real> radius;
};

struct M0AxisSample {
  bool valid = false;
  Real z = 0.0;
  Real lapse = 0.0;
};

//! Reflect physical-Cartesian tensors and their derivatives across z=0.
void ReflectM0AdmSample(M0AdmSample &sample);

//! Rotate physical-Cartesian covariant tensors from phi=0 to arbitrary phi.
M0AdmSample RotateM0AdmSample(const M0AdmSample &sample, Real phi);

//! Direct, flow-independent outgoing expansion evaluation for F=r-h(theta).
M0SurfacePoint EvaluateM0SurfacePoint(Real theta, Real radius,
                                      Real radius_theta,
                                      Real radius_theta_theta,
                                      const M0AdmSample &sample);
using M0Locations = std::vector<std::array<Real, 2>>;
using M0Sampler = std::function<std::vector<M0AdmSample>(const M0Locations &)>;

//! Local meridional correction in the same normalized Y_l0 basis as FastFlow.
//! target is the dimensionless r*Theta+. Nonzero targets never update AH state.
M0CandidateSummary RefineM0Surface(const std::vector<Real> &seed, Real center_z,
    int ntheta, int iterations, Real target, Real direct_tolerance, Real flow_tolerance,
    Real mass_tolerance, const M0Sampler &sample, bool equatorial = false);
Real M0HorizonMass(Real area, Real spin_z);
bool SelectM0AxisLapseMinimum(const std::vector<M0AxisSample> &samples,
                              int sign, Real *center_z, Real *lapse);

//! Candidate-specific fresh-sphere radii.  The origin sphere encloses the
//! lapse minima with the requested margin, while equal-radius mirror spheres
//! remain strictly disjoint when 0 < pair_fraction < 1.
Real M0OriginInitialRadius(Real configured_radius, Real lapse_radius_factor,
                           Real plus_center_z, Real minus_center_z);
Real M0DisjointPairInitialRadius(Real configured_radius, Real pair_fraction,
                                 Real plus_center_z, Real minus_center_z);

//! Deterministic accepted-candidate selection. Returns -1 on failure.
int SelectM0Single(const std::vector<M0CandidateSummary> &candidates);
bool SelectM0MirrorPair(const std::vector<M0CandidateSummary> &candidates,
                        Real relative_tolerance, int *plus, int *minus);
bool ValidateM0RestartState(const Z4cM0FastFlowRestartState &state, int lmax,
                            std::string *reason);
std::vector<M0CandidateSummary> RestoreM0Candidates(
    const Z4cM0FastFlowRestartState &state, int lmax,
    const std::vector<Real> &weights, const std::vector<Real> &y0);
Real MinimumM0SelectedRadius(const std::vector<M0CandidateSummary> &candidates,
                             const std::vector<int> &selected);
Real M0SelectedCenterZ(const std::vector<M0CandidateSummary> &candidates,
                       const std::vector<int> &selected);

//! Cartoon-only implementation composed by FastFlow; it is not a second public finder.
struct NativeAdmScratch;

class CartoonM0FastFlow {
 public:
  CartoonM0FastFlow(MeshBlockPack *pack, ParameterInput *pin, int horizon);
  ~CartoonM0FastFlow();
  bool ShouldSearch(int cycle, Real time) const;
  void Find(int cycle, Real time);
  void Write(int cycle, Real time);

  // nvcc requires a member function enclosing an extended KOKKOS_LAMBDA to be
  // publicly accessible.  Keep only the two kernel-launching samplers public;
  // they remain implementation details of the composed Cartoon finder.
  std::vector<M0AdmSample> SampleStoredAdm(const M0Locations &locations) const;
  std::vector<M0AdmSample> SampleAdm(const M0Locations &locations) const;
  std::vector<M0AxisSample> SampleAxisLapse(const std::vector<Real> &z) const;

  bool Found() const { return found_; }
  int LastSearchCycle() const { return last_search_cycle_; }
  Real InitialRadius() const { return initial_radius_; }
  Real MinimumRadius() const;
  Real SelectedCenterZ() const;
  //! Radii of the currently accepted surfaces (empty when none is accepted), for
  //! diagnostics that separate the interior from the exterior.
  std::vector<M0SampledSurface> SampleSelectedSurfaces(int nsample) const;
  //! Restart-authoritative first accepted-surface time.
  Real TimeFirstFound() const { return time_first_found_; }
  int Lmax() const { return lmax_; }
  int Ntheta() const { return ntheta_; }
  int Iterations() const { return iterations_; }
  int FindInterval() const { return find_interval_; }
  Real StartTime() const { return start_time_; }
  Real StopTime() const { return stop_time_; }

 private:
  M0CandidateSummary SearchCandidate(const std::string &branch, Real center_z,
                                     Real fresh_initial_radius,
                                     const std::vector<Real> &warm_start);
  void Restore();
  void Capture();

  MeshBlockPack *pack_;
  ParameterInput *pin_;
  bool equatorial_;
  int horizon_;
  int lmax_;
  int ntheta_;
  int iterations_;
  int find_interval_;
  // Before the first accepted surface, search every fast_interval_ cycles once the
  // origin lapse seen by the last search is below fast_lapse_ (0: disabled).
  int fast_interval_ = 0;
  Real fast_lapse_ = 0.0;
  // Extra spherical origin trials of radius initial_radius / 4^k, k = 1..small_seeds_, tried
  // after the standard ones while the origin lapse is below fast_lapse_ (0: none). For
  // horizons much smaller than initial_radius, which the standard trials may not reach.
  int small_seeds_ = 0;
  bool expansion_report_ = false;
  int expansion_report_count_ = 0;
  bool expansion_profile_low_dres_printed_ = false;
  Real last_origin_lapse_ = 1.0;
  Real start_time_;
  Real stop_time_;
  Real initial_radius_;
  Real flow_scale_;
  Real hrms_tolerance_;
  Real mass_tolerance_;
  Real direct_tolerance_;
  Real pair_tolerance_;
  bool adaptive_initial_radius_;
  Real origin_lapse_radius_factor_;
  Real pair_disjoint_fraction_;
  Real center_seed_;
  Real axis_search_bound_;
  int axis_search_samples_;
  std::string mode_;
  std::vector<Real> theta_;
  std::vector<Real> weights_;
  std::vector<Real> y0_;
  std::vector<Real> dy0_;
  std::vector<Real> ddy0_;
  std::vector<M0CandidateSummary> candidates_;
  std::vector<int> selected_;
  bool found_ = false;
  int last_search_cycle_ = -1;
  Real last_search_time_ = 0.0;
  Real time_first_found_ = -1.0;
  FILE *output_ = nullptr;
  mutable std::unique_ptr<NativeAdmScratch> native_scratch_;
};

}  // namespace z4c

#endif  // Z4C_CARTOON_M0_FASTFLOW_HPP_
