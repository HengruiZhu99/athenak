#ifndef BOLTZMANN_BOLTZMANN_HPP_
#define BOLTZMANN_BOLTZMANN_HPP_
#include <vector>

#include "z4c/horizon_mask.hpp"
#include "boltzmann/angular_momentum.hpp"
#include "boltzmann/geometry.hpp"
#include "boltzmann/momentum_map.hpp"
#include "boltzmann/polar_quadrature.hpp"
#include "boltzmann/source_projection.hpp"
#include "bvals/bvals.hpp"
#include "tasklist/task_list.hpp"

struct HistoryData;
namespace boltzmann {
KOKKOS_INLINE_FUNCTION int EquatorialPartner(int bin, int sectors) {
  return (bin / sectors + 1) * sectors - 1 - bin % sectors;
}

struct FaceGeometry {
  Real minus_shift, triad[3], killing_norm;
  KOKKOS_INLINE_FUNCTION Real Speed(const Real n[3]) const {
    return minus_shift + triad[0] * n[0] + triad[1] * n[1] + triad[2] * n[2];
  }
};
void RingHistory(HistoryData*, Mesh*);
class Boltzmann {
 public:
  Boltzmann(MeshBlockPack* pack, ParameterInput* pin);
  ~Boltzmann();
  void QueueTasks();
  void InitializeRing(ParameterInput* pin);
  void Synchronize(Driver* driver);
  TaskStatus GeometryAndStress(Driver*, int);
  TaskStatus AcceptedStress(Driver*, int);
  TaskStatus Fluxes(Driver*, int);
  TaskStatus FluxesFourth(Driver*, int);
  TaskStatus Update(Driver*, int);
  TaskStatus InitRecv(Driver*, int);
  TaskStatus SendFlux(Driver*, int);
  TaskStatus RecvFlux(Driver*, int);
  TaskStatus SendState(Driver*, int);
  TaskStatus RecvState(Driver*, int);
  TaskStatus Clear(Driver*, int);

  MeshBlockPack* pack;
  const int npsi, nmu_half;
  const int transport_order, source_order;
  int nmu, nang;
  Real mu_min, dmu, dpsi, dtnew;
  bool backreaction, fixed_metric;
  DvceArray5D<Real> u, coarse, moments;
  // boltzmann/conserved = angular_momentum: u is the phase-cell mean of
  // k = |mu| |xi| e (angular_momentum.hpp), whose signed sum is the photon angular
  // momentum. Every energy consumer reads energy_state, recovered from u on the interior
  // and one ghost layer. The recovery is lazy: EnsureEnergyState() forms it only when u,
  // its ghosts, the map or the metric changed since the last one (energy_fresh). The
  // problem generator instead pins the exact energy projection until the first ghost
  // exchange (PinEnergyState), because MeshRefinement does not exist yet there.
  bool conserve_j = false;
  DvceArray5D<Real> energy_state;
  // Limiter tally of the last recovery (interior phase cells changed, energy added).
  Kokkos::View<angular_momentum::LimiterTally, DevMemSpace> limiter_tally;
  // The array that holds the energy state: u, or energy_state with conserve_j.
  const DvceArray5D<Real>& Energy() const { return conserve_j ? energy_state : u; }
  void EnsureEnergyState();
  // Form the smooth weight factor if it is stale (also while the energy is pinned).
  void EnsureSmoothWeight();
  // The quantity the occupancy threshold of the step bound compares, on the interior and
  // one ghost layer (FluxesFourth; see FormOccupancy in angular_momentum.cpp): in the
  // angular-momentum state the low-order energy u / <w> (or rho u / <w>), in the energy
  // state rho u (occupancy = content only). Returns the array it filled.
  const DvceArray5D<Real>& FormOccupancy();
  // Mark the energy stale (u or its ghosts changed); with weight, also the smooth
  // weight factor (map, metric or mesh changed).
  void InvalidateEnergyState(bool weight = false);
  // energy_state holds the exact projection of the initial data; keep it until the
  // state's ghosts are first exchanged.
  void PinEnergyState();
  // Per-ordinate angle averages of (1, n_a, n_a n_b), in Tmunu order.
  DvceArray2D<Real> weights;
  Real escaped = 0, escaped_j = 0, work = 0;
  // Bins below this fraction of the peak ordinate do not constrain the step.
  // Zero keeps every phase cell in the bound.
  Real timestep_floor = 0;
  // What the floor compares (boltzmann/occupancy). "intensity" (default): the energy-state
  // ordinate e = rho sqrt(gamma) I, the energy per coordinate (rho, z, Omega) cell, which
  // already carries one factor rho (the name is historical). "content": rho e, one more
  // factor rho, which discounts the cells next to the axis, where only numerical diffusion
  // tails can sit for a ring of finite J.
  bool occupancy_content = false;
  bool weighted_reconstruction = false;
  DvceArray5D<Real> occupancy_scratch;  // energy mode with occupancy = content
  // Diagnostic: vertex source energy projected by the realizable fallback.
  bool source_fallback = true;
  // Angular moments: 2 = bin-mean product, 4 = adds the in-bin covariance.
  int moment_order = 2;
  DvceArray3D<Real> weight_slopes;
  Real fallback_energy = 0, vertex_energy = 0;
  Real flux_clipped[5]{}, flux_attempted[5]{}, flux_pole[5]{}, flux_axis[5]{};
  // Diagnostic multiplier on the FV4 donor cap; one is the positive bound.
  Real cap_scale = 1;
  // FV4 latitude rule: false integrates and reconstructs in mu; true works in
  // theta for every latitude product, mu-face value and moment, which stays
  // fourth order where radiation crosses the momentum pole (n along e_phi).
  bool theta_latitude = false;
  // Diagnostic: which theta pieces are active (1 spatial fluxes, 2 redshift
  // source, 4 mu faces, 8 moments); all of them by default.
  int latitude_parts = 0;
  // Step bound over every bin, and the phase cell (rho,z,mu,psi) that sets it
  // on the owning rank.
  Real dt_all_bins = 0, limiter[4] = {};
  // Occupied cell setting the step: (rho, z, mu, psi), its rates through the
  // rho, z, latitude and psi faces and the source, and the map centre and width.
  bool step_diagnostic = false;
  Real step_limiter[11] = {};
  // Largest |a| of the sector map over the cells of this rank.
  Real sector_peak = 0;
  void Ghosts(bool coarse_only = false);
  void ReflectEquatorialFlux();
  // latitude = adaptive: the bands follow the radiation through a smooth map
  // of the latitude grid (momentum_map.hpp). The table holds map_slot::count
  // entries per (cell, band) at the time of the last BuildMap.
  bool adaptive = false;
  MapShape map_shape{};
  // longitude = adaptive: the sectors follow the mean in-plane direction of
  // the radiation as well. Zero coverage keeps them uniform.
  SectorShape sector_shape{};
  ControlLattice lattice{};
  // Steps over which the map ramps to a newly measured state; the next
  // measurement follows the end of the ramp. Zero freezes the initial map.
  int adapt_interval = 0;
  Real ramp_start = 0, ramp_time = 0, map_clock = 0, map_prior = 1e-6, map_lag = 0.5;
  DvceArray3D<Real> control;
  HostArray3D<Real> control_host;
  DvceArray5D<Real> map_table;
  // sector_slot::count entries per (cell, sector) at the same time.
  DvceArray5D<Real> sector_table;
  // Tabulate the map at one time on every cell, ghosts included.
  void BuildMap(Real time);
  // Measure the latitude distribution on the control lattice and ramp to it
  // over `duration` from `time`. A zero duration adopts it at once.
  void AdaptMap(Real time, Real duration);
  // Host: mu at the nmu + 1 band edges of the last tabulated time.
  void MapEdges(Real rho, Real z, std::vector<double>& mu) const;
  // Host: psi at the npsi + 1 sector edges, increasing over one turn.
  void SectorEdges(Real rho, Real z, std::vector<double>& psi) const;
  void StoreMap(ParameterInput* pin) const;
  // Radiation-tracking mesh refinement for <amr_criterion> method = user. A block whose
  // peak energy density exceeds refine_energy is refined to refine_level, and to the
  // finest mesh level above refine_energy_deep; it is released below a quarter of the
  // threshold. Blocks inside the box rho < refine_floor_radius, |z| < half of it keep
  // refine_floor_level, and one level less per doubling of the box.
  Real refine_energy = 0, refine_energy_deep = 0, refine_floor_radius = 0;
  int refine_level = 0, refine_floor_level = 0, refine_deepest = 0;
  // False when <z4c_amr> also flags blocks: then only it may release a block, and a
  // block holding radiation or inside the floor is kept regardless.
  bool refine_alone = true;
  // Truncation criterion (refine_error > 0, off by default): the fourth-order derivative
  // error of the photon energy density in rho and z (z4c::ChiDerivativeTruncationError),
  // in units of the global peak density and of the length refine_error_length. A block is
  // refined up to refine_error_level while its largest error exceeds refine_error, and
  // released below refine_error_release times it. Stencils whose samples all lie below
  // refine_error_floor of the peak are skipped. With refine_axis_uniform the axis blocks
  // holding more than refine_axis_floor of the peak share one level.
  Real refine_error = 0, refine_error_length = 1, refine_error_release = 0;
  Real refine_error_floor = 0.01, refine_axis_floor = 0.01;
  int refine_error_level = 0;
  bool refine_axis_uniform = true, refine_report = false;
  // <z4c_amr>/horizon_mask_scale: the photon truncation criterion ignores cells with
  // r < scale * R(theta) of the accepted horizon (0: none). history_centroid appends the
  // energy-weighted g_phiphi sums to the photon history.
  Real refine_horizon_scale = 0;
  bool history_centroid = false;
  // <boltzmann>/excise_horizon_scale: photon excision. Cells with r < scale * R(theta)
  // of the accepted horizon hold no photons and see flat space (so no frame is built
  // from the metric near the puncture). The mask is fixed during a step; what the
  // excised cells would have received accumulates in excised_j (angular-momentum
  // state: photon_Jz + escaped_Jz + excised_Jz is constant to rounding).
  // excise_test_radius (> 0) replaces the horizon by a sphere about the origin (tests).
  // A rejected search after an accepted one keeps the last accepted surface
  // (kept_surface: centre count, z0, z1, coefficients; updated at step boundaries and
  // carried through restarts), so the region near the puncture stays excised.
  Real excise_scale = 0, excise_test_radius = 0, excised_j = 0, excised_old = 0;
  z4c::HorizonMask excision;
  std::vector<double> kept_surface;
  z4c::HorizonMask ExcisionMask() const {
    if (excise_test_radius > 0)
      return z4c::BuildSphereMask(excise_scale * excise_test_radius);
    const auto &now = pack->z4c_restart_state.fastflow;
    if (now.converged || kept_surface.size() < 4)
      return z4c::BuildHorizonMask(now, excise_scale);
    z4c::Z4cM0FastFlowRestartState last;
    last.converged = true;
    last.center_count = static_cast<int>(kept_surface[0]);
    last.center_z0 = kept_surface[1];
    last.center_z1 = kept_surface[2];
    last.coefficients.assign(kept_surface.begin() + 3, kept_surface.end());
    return z4c::BuildHorizonMask(last, excise_scale);
  }
  void FlagRefinement() const;
  void FlagEnergy() const;
  void FlagTruncation() const;
  void LoadMap(ParameterInput* pin);
  // Recover energy_state from u, and form the smooth weight factor (angular-momentum
  // state only). Public because they hold extended device lambdas, which nvcc rejects
  // inside private member functions.
  void FormEnergyState();
  void FormSmoothWeight();

 private:
  // Four face characteristic fields and the cell redshift coefficient.
  Kokkos::Array<DvceArray5D<Real>, 5> speeds;
  DvceArray1D<PolarQuadrature> polar_rules;
  Kokkos::Array<DvceArray5D<Real>, 3> polar_flux_weights;
  // Theta latitude rule: in-band latitude coefficients of the two spatial
  // fluxes and the redshift source, quartic mu-face weights per band and
  // upwind side, and the latitude weights of each bin's stress moments.
  Kokkos::Array<DvceArray5D<Real>, 3> latitude_x1, latitude_x2, latitude_source;
  DvceArray3D<Real> latitude_faces, latitude_moments;
  DvceArray5D<Real> inverse_budget, source_moments;
  DvceArray2D<SourceStencil> radial_source_weights;
  bool speed_cache_valid = false, source_free = false;
  // Blend of the two control epochs at the last tabulated time and its rate.
  Real map_blend = 1, map_rate = 0;
  bool map_valid = false;
  bool map_warm = false;  // the table holds a nearby map on this mesh
  DvceArray4D<Real> map_fields;
  MeshBoundaryValuesCC* boundary;
  DvceArray5D<Real> accumulator, angular_mu, angular_psi, source;
  // Angular-momentum state: step-1 quotient <rho xi_h e>, the cell means of the smooth
  // weight factor per band, and the weighted-inversion coefficients by global radial
  // index and stencil offset (radial_inverse(index, offset, r)) and by band position
  // from mu = 0 (band_inverse(kh, r)).
  DvceArray5D<Real> weighted_scratch, smooth_weight;
  bool energy_fresh = false, energy_pinned = false, weight_fresh = false;
  bool accepting_stress = false;  // GeometryAndStress called from AcceptedStress
  // Z4c::adm_epoch of the metric the smooth weight was formed with (evolving metric).
  long long metric_epoch = -1;
  // Mark the energy and the weight stale if the evolving metric changed since.
  void RefreshMetricEpoch();
  // Adaptive map only: xi mean of |mu| / |xi| per band (filled by BuildMap).
  DvceArray5D<Real> weight_ratio;
  DvceArray3D<Real> radial_inverse;
  // Weighted flux reconstruction (boltzmann/flux_reconstruction = weighted): face weights
  // by global radial face index and upwind side; the latitude ones are in latitude_faces.
  DvceArray3D<Real> radial_face_weights;
  DvceArray2D<Real> band_inverse;
  DvceFaceFld5D<Real> flux;
  DvceArray3D<Geometry> geometry;
  DvceArray4D<FaceGeometry> face_geometry;
  Real budget_old[3]{};
};
}  // namespace boltzmann
#endif  // BOLTZMANN_BOLTZMANN_HPP_
