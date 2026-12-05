//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#ifndef Z4C_Z4C_AMR_HPP_
#define Z4C_Z4C_AMR_HPP_

#include <algorithm>
#include <string>
#include <vector>

#include "athena.hpp"
#include "z4c/z4c_grid.hpp"

class ParameterInput;
class MeshBlockPack;

namespace z4c {
class Z4c;

//! \brief Squared distance from a point to an axis-aligned MeshBlock box.
//!
//! A corner-only minimum is wrong whenever the closest point lies on a face, an
//! edge, or in the interior.  This helper is host-only because the Z4c radius
//! refinement policy is evaluated while refining the mesh tree.
inline Real SquaredDistanceToAABB(const Real x, const Real y, const Real z,
                                  const Real x1min, const Real x1max,
                                  const Real x2min, const Real x2max,
                                  const Real x3min, const Real x3max) {
  const Real cx = std::max(x1min, std::min(x, x1max));
  const Real cy = std::max(x2min, std::min(y, x2max));
  const Real cz = std::max(x3min, std::min(z, x3max));
  const Real dx = x - cx;
  const Real dy = y - cy;
  const Real dz = z - cz;
  return dx * dx + dy * dy + dz * dz;
}

//! \brief Recalibrate the dimensionless dchi trigger between root resolutions.
//!
//! The centered dchi sensor is 2*h*|grad chi| on an isotropic root mesh.  A
//! threshold calibrated at reference_nx1 therefore scales inversely with the
//! current root resolution when the physical radial domain is held fixed.
inline Real ResolutionScaledDchiThreshold(const Real reference_threshold,
                                          const int reference_nx1,
                                          const int current_nx1) {
  return reference_threshold * static_cast<Real>(reference_nx1) /
         static_cast<Real>(current_nx1);
}

//! \class Z4c_AMR
//  \brief managing AMR for Z4c simulations
class Z4c_AMR {
  enum RefinementMethod { Trivial, Tracker, Chi, dChi, ChiTE };

 public:
  explicit Z4c_AMR(ParameterInput *pin);
  ~Z4c_AMR() noexcept = default;

  void Refine(MeshBlockPack *pmbp);             // call the AMR method
  //! Last pass over the flags of every criterion: once a Cartoon horizon is accepted,
  //! cells need not be finer than its minimum radius / horizon_cells_max.
  void LimitByHorizonSize(MeshBlockPack *pmbp);
  //! Lapse-scale pass (after every other criterion, before LimitByHorizonSize): see
  //! lapse_log_gradient below. Does nothing when the key is absent.
  void RefineLapseScale(MeshBlockPack *pmbp);
  void RefineTracker(MeshBlockPack *pmbp);      // Refine based on trackers
  void RefineChiMin(MeshBlockPack *pmbp);       // Refine based on min{chi}
  void RefineDchiMax(MeshBlockPack *pmbp);      // Refine based on max{dchi}
  template <typename Centering>
  void RefineChiMinImpl(MeshBlockPack *pmbp);
  template <typename Centering>
  void RefineDchiMaxImpl(MeshBlockPack *pmbp);
  void RefineRadii(MeshBlockPack *pmbp);        // Refine based on the radii
  void WriteDchiShadow(MeshBlockPack *pmbp);    // Diagnostic-only Nyquist sensor

  RefinementMethod method;

  // Optinally set the minimum refinement level inside different radial shells
  std::vector<Real> radius;
  std::vector<int> reflevel;

  Real chi_error_start_time = 0.0;
  // chi_truncation ignores points with r < horizon_mask_scale * R(theta) of the accepted
  // Cartoon surface(s); 0 (key absent) keeps every point.
  Real horizon_mask_scale = 0.0;
  // With an accepted surface of minimum radius r: no block refines to cells below
  // r / horizon_cells_max, and blocks with cells below half of that are released.
  // 0 (key absent): no limit.
  Real horizon_cells_max = 0.0;
  // With an accepted surface of minimum radius r and maximum radius R about (0, z_c): every
  // block within horizon_cells_reach R of (0, z_c) refines while its cells exceed
  // r / horizon_cells_min, and is not released while its parent's would. The last accepted
  // surface is kept when later searches are rejected (a horizon does not disappear; the
  // record is not restarted). Overrides the masks and gates above. 0 (key absent): off.
  // Needs horizon_cells_max >= 2 horizon_cells_min when both are set.
  Real horizon_cells_min = 0.0;
  Real horizon_cells_reach = 1.5;
  int kept_surfaces = 0;
  Real kept_center[2] = {0.0, 0.0}, kept_smallest[2] = {0.0, 0.0}, kept_largest[2] = {0.0, 0.0};
  // Deep-level gate of chi_truncation (key deep_level absent: none). With
  // S = h |grad ln chi| maximised over the block's points with chi >= deep_chi_min outside
  // the horizon mask: a block at level >= deep_level refines only if S > deep_log_gradient,
  // and a block above deep_level is released when S < 0.4 deep_log_gradient. S halves on
  // refinement, so the levels above deep_level follow the size of the smallest structure
  // (about 1 / deep_log_gradient cells per scale length of chi) and stay unused when
  // that structure is already resolved at deep_level.
  // Lapse-scale criterion (key lapse_log_gradient absent: off). With
  // S = h |grad alpha| / max(alpha, lapse_gradient_floor) maximised over the block's points
  // outside the horizon mask: a block refines while S > lapse_log_gradient (up to
  // max_ref_lev) and is not released while S > 0.4 lapse_log_gradient, whatever the chi and
  // photon criteria say. The chi gate above skips the chi < deep_chi_min core, so without
  // this nothing follows a lapse well that narrows there before a horizon is accepted.
  Real lapse_log_gradient = 0.0;
  Real lapse_gradient_floor = 0.01;
  int deep_level = -1;
  Real deep_log_gradient = 0.2;
  Real deep_chi_min = 0.0625;
  Real chi_error_bootstrap_threshold = 0.0;
  Real chi_error_bootstrap_derefine = 0.25;
  Real chi_error_length = 1.0;  // fixed physical normalization length
  Real chi_thresh;     // chi threshold for chi refinement method
  Real dchi_thresh;    // dchi threshold for dchi refinement method
  Real dchi_reference_thresh = 0.0;  // unscaled value supplied by the input deck
  int dchi_reference_nx1 = 0;        // zero keeps the legacy unscaled behavior
  int dchi_current_nx1 = 0;
  Real dchi_derefine_factor = 0.25;  // derefine below this fraction of dchi threshold
  bool dchi_shadow_nyquist = false;  // default-off; never changes refinement flags
  bool capture_replay_dchi = false;  // diagnostic-only native criterion values in replay
  std::vector<Real> last_dchi_max;   // local MeshBlock maxima from the latest dchi check
  std::vector<int> last_dchi_ordinal;  // first active cell attaining each local maximum
  int max_ref_lev;   // maximum level of refinement for chi and dchi
};

} // namespace z4c
#endif // Z4C_Z4C_AMR_HPP_
