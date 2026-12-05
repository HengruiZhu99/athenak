//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "z4c/z4c_amr.hpp"
#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "mesh/nghbr_index.hpp"
#include "parameter_input.hpp"
#include "z4c/compact_object_tracker.hpp"
#include "z4c/amr_shadow_sensor.hpp"
#include "z4c/chi_truncation_sensor.hpp"
#include "z4c/horizon_mask.hpp"
#include "z4c/z4c_symmetry.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_vertex_topology.hpp"

#define SQ(X) ((X)*(X))

namespace z4c {

// set some parameters
Z4c_AMR::Z4c_AMR(ParameterInput *pin) {
  std::string ref_method = pin->GetOrAddString("z4c_amr", "method", "trivial");
  if (ref_method == "trivial") {
    method = Trivial;
  } else if (ref_method == "tracker") {
    method = Tracker;
    if (!pin->DoesParameterExist("z4c", "co_0_type")) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line "
                << __LINE__ << std::endl
                << "<z4c_amr>/method=tracker requires at least one "
                   "<z4c>/co_0_type compact-object tracker"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
  } else if (ref_method == "chi") {
    method = Chi;
    chi_thresh = pin->GetOrAddReal("z4c_amr", "chi_min", 0.2);
  } else if (ref_method == "dchi" || ref_method == "dchi_max") {
    method = dChi;
    dchi_reference_thresh =
        pin->GetOrAddReal("z4c_amr", "dchi_max", 0.01);
    dchi_thresh = dchi_reference_thresh;
    if (pin->DoesParameterExist("z4c_amr", "dchi_reference_nx1")) {
      dchi_reference_nx1 =
          pin->GetInteger("z4c_amr", "dchi_reference_nx1");
      dchi_current_nx1 = pin->GetInteger("mesh", "nx1");
      if (dchi_reference_nx1 <= 0 || dchi_current_nx1 <= 0 ||
          !(dchi_reference_thresh > 0.0) ||
          !std::isfinite(dchi_reference_thresh)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line "
                  << __LINE__ << std::endl
                  << "resolution-scaled dchi requires finite positive "
                     "<z4c_amr>/dchi_max, <z4c_amr>/dchi_reference_nx1, and "
                     "<mesh>/nx1, but received dchi_max="
                  << dchi_reference_thresh
                  << " dchi_reference_nx1=" << dchi_reference_nx1
                  << " nx1=" << dchi_current_nx1 << std::endl;
        std::exit(EXIT_FAILURE);
      }
      dchi_thresh = ResolutionScaledDchiThreshold(
          dchi_reference_thresh, dchi_reference_nx1, dchi_current_nx1);
      if (global_variable::my_rank == 0) {
        std::cout << std::setprecision(17)
                  << "Z4C_DCHI_RESOLUTION_SCALE reference_nx1="
                  << dchi_reference_nx1
                  << " current_nx1=" << dchi_current_nx1
                  << " reference_dchi_max=" << dchi_reference_thresh
                  << " effective_dchi_max=" << dchi_thresh << std::endl;
      }
    }
    dchi_derefine_factor =
        pin->GetOrAddReal("z4c_amr", "dchi_derefine_factor", 0.25);
    if (!(dchi_derefine_factor > 0.0 && dchi_derefine_factor < 1.0)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line "
                << __LINE__ << std::endl
                << "<z4c_amr>/dchi_derefine_factor must be strictly between 0 and 1, but is "
                << dchi_derefine_factor << std::endl;
      std::exit(EXIT_FAILURE);
    }
    dchi_shadow_nyquist =
        pin->GetOrAddBoolean("z4c_amr", "dchi_shadow_nyquist", false);
    capture_replay_dchi =
        pin->DoesParameterExist("mesh_refinement", "amr_history_mode") &&
        pin->GetString("mesh_refinement", "amr_history_mode") == "replay";
  } else if (ref_method == "chi_truncation") {
    method = ChiTE;
    const Real threshold = pin->GetReal("z4c_amr", "chi_error_max");
    chi_error_length = pin->GetOrAddReal("z4c_amr", "chi_error_length", 1.0);
    const int current = pin->GetInteger("mesh", "nx1");
    const int reference = pin->GetOrAddInteger("z4c_amr", "chi_error_reference_nx1", current);
    dchi_derefine_factor = pin->GetOrAddReal("z4c_amr", "chi_error_derefine_factor", 0.25);
    const int order = pin->GetOrAddInteger("z4c", "spatial_order", 4);
    if (!(threshold > 0) || !std::isfinite(threshold) ||
        !(chi_error_length > 0) || !std::isfinite(chi_error_length) ||
        reference <= 0 || current <= 0 || order != 4 ||
        pin->GetInteger("mesh", "nghost") < 3 ||
        !(dchi_derefine_factor > 0 && dchi_derefine_factor < 1)) {
      std::cerr << "chi_truncation requires finite positive tolerance/length, "
                   "positive reference resolution, spatial_order=4, at least 3 ghosts, "
                   "and 0 < chi_error_derefine_factor < 1" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    const Real parent_factor = pin->GetOrAddReal(
        "z4c_amr", "chi_error_parent_derefine_factor", 0.25);
    if (!(parent_factor > 0 && parent_factor < 1)) {
      std::cerr << "chi_error_parent_derefine_factor must be between 0 and 1"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    dchi_derefine_factor = ChiErrorDerefineFactor(dchi_derefine_factor, parent_factor);
    std::cout << "CHI_ERROR_HYSTERESIS effective_child_factor="
              << dchi_derefine_factor << " parent_factor=" << parent_factor << std::endl;
    chi_error_start_time = pin->GetOrAddReal("z4c_amr", "chi_error_start_time", 0.0);
    // Read only when present, so that decks without the key keep their parameter dump.
    if (pin->DoesParameterExist("z4c_amr", "deep_level")) {
      deep_level = pin->GetInteger("z4c_amr", "deep_level");
      deep_log_gradient = pin->GetOrAddReal("z4c_amr", "deep_log_gradient", 0.2);
      deep_chi_min = pin->GetOrAddReal("z4c_amr", "deep_chi_min", 0.0625);
      if (!(deep_log_gradient > 0.0) || !std::isfinite(deep_log_gradient) ||
          !(deep_chi_min >= 0.0) || !std::isfinite(deep_chi_min)) {
        std::cerr << "<z4c_amr>/deep_log_gradient must be positive and deep_chi_min "
                     "non-negative" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    if (pin->DoesParameterExist("z4c_amr", "horizon_cells_max")) {
      horizon_cells_max = pin->GetReal("z4c_amr", "horizon_cells_max");
      if (!std::isfinite(horizon_cells_max) || horizon_cells_max < 0.0) {
        std::cerr << "<z4c_amr>/horizon_cells_max must be >= 0" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    if (pin->DoesParameterExist("z4c_amr", "horizon_cells_min")) {
      horizon_cells_min = pin->GetReal("z4c_amr", "horizon_cells_min");
      horizon_cells_reach = pin->GetOrAddReal("z4c_amr", "horizon_cells_reach", 1.5);
      if (!std::isfinite(horizon_cells_min) || horizon_cells_min < 0.0 ||
          !std::isfinite(horizon_cells_reach) || horizon_cells_reach < 1.0 ||
          (horizon_cells_max > 0.0 && horizon_cells_max < 2.0 * horizon_cells_min)) {
        std::cerr << "<z4c_amr>/horizon_cells_min must be >= 0 and at most half of "
                  << "horizon_cells_max, horizon_cells_reach >= 1" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    if (pin->DoesParameterExist("z4c_amr", "horizon_mask_scale")) {
      horizon_mask_scale = pin->GetReal("z4c_amr", "horizon_mask_scale");
      if (!std::isfinite(horizon_mask_scale) || horizon_mask_scale < 0.0 ||
          horizon_mask_scale > 1.0) {
        std::cerr << "<z4c_amr>/horizon_mask_scale must lie in [0, 1]" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    const Real bootstrap = pin->GetOrAddReal("z4c_amr", "dchi_max", 0.01);
    const int bootstrap_reference = pin->GetOrAddInteger("z4c_amr", "dchi_reference_nx1", current);
    chi_error_bootstrap_derefine = pin->GetOrAddReal("z4c_amr", "dchi_derefine_factor", 0.25);
    if (!std::isfinite(chi_error_start_time) || chi_error_start_time < 0 ||
        !std::isfinite(bootstrap) || !(bootstrap > 0) || bootstrap_reference <= 0 ||
        !(chi_error_bootstrap_derefine > 0 && chi_error_bootstrap_derefine < 1)) {
      std::cerr << "Invalid chi truncation bootstrap configuration" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    chi_error_bootstrap_threshold = ResolutionScaledDchiThreshold(bootstrap, bootstrap_reference, current);
    dchi_thresh = ResolutionScaledChiErrorThreshold(threshold, reference, current);
    if (!(dchi_thresh > 0) || !std::isfinite(dchi_thresh)) {
      std::cerr << "Invalid scaled chi truncation threshold" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (global_variable::my_rank == 0) {
      std::cout << std::setprecision(17) << "Z4C_CHI_TRUNCATION_SCALE reference_nx1="
                << reference << " current_nx1=" << current
                << " reference_threshold=" << threshold
                << " effective_threshold=" << dchi_thresh
                << " normalization_length=" << chi_error_length
                << " start_time=" << chi_error_start_time
                << " bootstrap_dchi_threshold=" << chi_error_bootstrap_threshold << std::endl;
    }
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line "
              << __LINE__ << std::endl;
    std::cout << "Unknown refinement strategy: " << ref_method << std::endl;
    std::exit(EXIT_FAILURE);
  }

  for (int nr = 0; nr < 16; ++nr) {
    std::string name = "radius_" + std::to_string(nr) + "_rad";
    if (pin->DoesParameterExist("z4c_amr", name)) {
      radius.push_back(pin->GetReal("z4c_amr", name));
      reflevel.push_back(pin->GetOrAddInteger(
          "z4c_amr", "radius_" + std::to_string(nr) + "_reflevel", -1));
    } else {
      break;
    }
  }
  // num_levels includes root level 0, so the largest physical refinement level is
  // num_levels - 1.  AthenaK's mesh tree enforces the same hard upper bound.
  int num_levels = pin->GetOrAddInteger("mesh_refinement", "num_levels", 1);
  max_ref_lev =
      pin->GetOrAddInteger("z4c_amr", "max_ref_lev", num_levels - 1);
  if (pin->DoesParameterExist("z4c_amr", "lapse_log_gradient")) {
    lapse_log_gradient = pin->GetReal("z4c_amr", "lapse_log_gradient");
    lapse_gradient_floor = pin->GetOrAddReal("z4c_amr", "lapse_gradient_floor", 0.01);
    if (!std::isfinite(lapse_log_gradient) || lapse_log_gradient < 0.0 ||
        !std::isfinite(lapse_gradient_floor) || !(lapse_gradient_floor > 0.0)) {
      std::cerr << "<z4c_amr>/lapse_log_gradient must be >= 0 and lapse_gradient_floor "
                << "positive" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  if ((method == Chi || method == dChi || method == ChiTE) &&
      (max_ref_lev < 0 || max_ref_lev >= num_levels)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line "
              << __LINE__ << std::endl
              << "<z4c_amr>/max_ref_lev must be between 0 and "
              << num_levels - 1 << " for <mesh_refinement>/num_levels="
              << num_levels << ", but is " << max_ref_lev << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

// 1: refines, -1: de-refines, 0: does nothing
void Z4c_AMR::Refine(MeshBlockPack *pmy_pack) {
  if (method == Tracker) {
    RefineTracker(pmy_pack);
  } else if (method == Chi) {
    RefineChiMin(pmy_pack);
  } else if (method == dChi || method == ChiTE) {
    RefineDchiMax(pmy_pack);
  }
  RefineRadii(pmy_pack);
}

void Z4c_AMR::RefineLapseScale(MeshBlockPack *pmbp) {
  if (!(lapse_log_gradient > 0.0)) return;
  Mesh *pmesh = pmbp->pmesh;
  const int nmb = pmbp->nmb_thispack;
  const int mbs = pmesh->gids_eachrank[global_variable::my_rank];
  auto &refine_flag = pmesh->pmr->refine_flag;
  const auto bounds = pmbp->pz4c->layout;
  const int is = bounds.is, nx1 = bounds.ie - bounds.is + 1;
  const int js = bounds.js, nx2 = bounds.je - bounds.js + 1;
  const int ks = bounds.ks, nx3 = bounds.ke - bounds.ks + 1;
  auto &u0 = pmbp->pz4c->u0;
  const int I_Z4C_ALPHA = pmbp->pz4c->I_Z4C_ALPHA;
  const auto sizes = pmbp->pmb->mb_size.d_view;
  const bool masked = horizon_mask_scale > 0.0 &&
      pmbp->z4c_symmetry.mode == Z4cSymmetryMode::cartoon_so2;
  const HorizonMask horizon = BuildHorizonMask(
      pmbp->z4c_restart_state.fastflow, masked ? horizon_mask_scale : 0.0);
  const Real cell_offset = pmbp->pz4c->vertex_topology_plan != nullptr ? 0.0 : 0.5;
  const Real lowest = lapse_gradient_floor;
  DvceArray1D<Real> block_scale("Z4c lapse scale", nmb);
  Kokkos::parallel_for(
      "Z4c_AMR::LapseScale", Kokkos::RangePolicy<DevExeSpace>(0, nmb),
      KOKKOS_LAMBDA(const int m) {
        Real largest = 0.0;
        for (int k = ks; k < ks + nx3; ++k) {
          for (int j = js; j < js + nx2; ++j) {
            for (int i = is; i < is + nx1; ++i) {
              if (horizon.nsurface > 0 &&
                  horizon.Inside(
                      sizes(m).x1min + (i - is + cell_offset) * sizes(m).dx1,
                      sizes(m).x2min + (j - js + cell_offset) * sizes(m).dx2)) continue;
              const Real d1 = u0(m, I_Z4C_ALPHA, k, j, i + 1) - u0(m, I_Z4C_ALPHA, k, j, i - 1);
              const Real d2 = u0(m, I_Z4C_ALPHA, k, j + 1, i) - u0(m, I_Z4C_ALPHA, k, j - 1, i);
              const Real d3 = nx3 > 1 ?
                  u0(m, I_Z4C_ALPHA, k + 1, j, i) - u0(m, I_Z4C_ALPHA, k - 1, j, i) : 0.0;
              largest = fmax(largest, sqrt(d1 * d1 + d2 * d2 + d3 * d3) /
                  (2.0 * fmax(u0(m, I_Z4C_ALPHA, k, j, i), lowest)));
            }
          }
        }
        block_scale(m) = largest;
      });
  const auto scale = Kokkos::create_mirror_view_and_copy(HostMemSpace(), block_scale);
  refine_flag.template sync<HostMemSpace>();
  Real largest = 0.0;
  int count[2] = {0, 0};  // blocks asked to refine, blocks kept
  for (int m = 0; m < nmb; ++m) {
    const int level = pmesh->lloc_eachmb[m + mbs].level - pmesh->root_level;
    int &flag = refine_flag.h_view(m + mbs);
    largest = std::max(largest, scale(m));
    if (scale(m) > lapse_log_gradient) {
      flag = level < max_ref_lev ? 1 : std::max(flag, 0);
      ++count[0];
    } else if (scale(m) > 0.4 * lapse_log_gradient && level <= max_ref_lev) {
      flag = std::max(flag, 0);
      ++count[1];
    }
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, count, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::cout << "LAPSE_REFINE time=" << std::scientific << std::setprecision(6)
              << pmesh->time << " scale=" << largest << " threshold=" << lapse_log_gradient
              << " refine=" << count[0] << " keep=" << count[1] << std::endl;
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

void Z4c_AMR::LimitByHorizonSize(MeshBlockPack *pmbp) {
  if (!(horizon_cells_max > 0.0 || horizon_cells_min > 0.0) ||
      pmbp->z4c_symmetry.mode != Z4cSymmetryMode::cartoon_so2) return;
  const HorizonMask horizon =
      BuildHorizonMask(pmbp->z4c_restart_state.fastflow, 1.0);
  Real smallest = std::numeric_limits<Real>::max();
  if (horizon.nsurface > 0) {
    const auto radius =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), horizon.radius);
    const auto center =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), horizon.center);
    kept_surfaces = std::min(horizon.nsurface, 2);
    for (int s = 0; s < kept_surfaces; ++s) {
      kept_center[s] = center(s);
      kept_smallest[s] = std::numeric_limits<Real>::max();
      kept_largest[s] = 0.0;
      for (int n = 0; n < HorizonMask::kSamples; ++n) {
        kept_smallest[s] = std::min(kept_smallest[s], radius(s, n));
        kept_largest[s] = std::max(kept_largest[s], radius(s, n));
      }
      smallest = std::min(smallest, kept_smallest[s]);
    }
  }
  const bool cap = horizon_cells_max > 0.0 && horizon.nsurface > 0;
  const bool floor = horizon_cells_min > 0.0 && kept_surfaces > 0;
  if (!cap && !floor) return;
  const Real finest = cap ? smallest / horizon_cells_max : 0.0;  // smallest useful cell
  Mesh *pmesh = pmbp->pmesh;
  auto &refine_flag = pmesh->pmr->refine_flag;
  const int mbs = pmesh->gids_eachrank[global_variable::my_rank];
  const auto &size = pmbp->pmb->mb_size.h_view;
  refine_flag.template sync<HostMemSpace>();
  for (int m = 0; m < pmbp->nmb_thispack; ++m) {
    const Real h = std::min(size(m).dx1, size(m).dx2);
    int &flag = refine_flag.h_view(m + mbs);
    if (cap) {
      if (h < 0.5 * finest) {
        flag = -1;
      } else if (flag == 1 && 0.5 * h < finest) {
        flag = 0;
      }
    }
    if (!floor) continue;
    for (int s = 0; s < kept_surfaces; ++s) {
      // Distance from (0, z_c) to the block (the half-plane rho >= 0 holds the block).
      const Real drho = std::max(size(m).x1min, 0.0);
      const Real dz = std::max({size(m).x2min - kept_center[s],
                                kept_center[s] - size(m).x2max, 0.0});
      if (std::hypot(drho, dz) > horizon_cells_reach * kept_largest[s]) continue;
      const Real coarsest = kept_smallest[s] / horizon_cells_min;
      const int level = pmesh->lloc_eachmb[m + mbs].level - pmesh->root_level;
      if (h > coarsest) {
        flag = level < max_ref_lev ? 1 : std::max(flag, 0);
      } else if (2.0 * h > coarsest) {
        flag = std::max(flag, 0);
      }
    }
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

// refine region within a certain distance from each compact object
// using exact minimum distance via AABB clamping, which correctly handles
// all cases: tracker nearest to a face, edge, or corner of the block.
void Z4c_AMR::RefineTracker(MeshBlockPack *pmbp) {
  Mesh *pmesh       = pmbp->pmesh;
  auto &refine_flag = pmesh->pmr->refine_flag;
  auto &size        = pmbp->pmb->mb_size;
  int nmb           = pmbp->nmb_thispack;
  int mbs           = pmesh->gids_eachrank[global_variable::my_rank];

  std::vector<int> flag;
  flag.reserve(pmbp->pz4c->ptracker.size());

  for (int m = 0; m < nmb; ++m) {
    // current refinement level
    int level = pmesh->lloc_eachmb[m + mbs].level - pmesh->root_level;

    // extract MeshBlock bounds
    Real &x1min = size.h_view(m).x1min;
    Real &x1max = size.h_view(m).x1max;
    Real &x2min = size.h_view(m).x2min;
    Real &x2max = size.h_view(m).x2max;
    Real &x3min = size.h_view(m).x3min;
    Real &x3max = size.h_view(m).x3max;

    flag.clear();
    for (auto &pt : pmbp->pz4c->ptracker) {
      // clamp tracker position to box bounds: closest point on the box
      Real cx = fmax(x1min, fmin(pt->GetPos(0), x1max));
      Real cy = fmax(x2min, fmin(pt->GetPos(1), x2max));
      Real cz = fmax(x3min, fmin(pt->GetPos(2), x3max));

      Real dmin2 = SQ(pt->GetPos(0) - cx) \
                   + SQ(pt->GetPos(1) - cy) \
                   + SQ(pt->GetPos(2) - cz);

      // safety net for radius = 0: dmin2 = 0 inside the block but 0 < SQ(0) is false
      bool iscontained =
        (pt->GetPos(0) >= x1min && pt->GetPos(0) <= x1max) &&
        (pt->GetPos(1) >= x2min && pt->GetPos(1) <= x2max) &&
        (pt->GetPos(2) >= x3min && pt->GetPos(2) <= x3max);

      if (dmin2 < SQ(pt->GetRadius()) || iscontained) {
        if (pt->GetReflevel() < 0 || level < pt->GetReflevel()) {
          flag.push_back(1);
        } else if (level == pt->GetReflevel()) {
          flag.push_back(0);
        } else {
          flag.push_back(-1);
        }
      } else {
        flag.push_back(-1);
      }
    }
    refine_flag.h_view(m + mbs) = *std::max_element(flag.begin(), flag.end());
  }

  // sync host and device
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

// refine based on min{chi}
void Z4c_AMR::RefineChiMin(MeshBlockPack *pmbp) {
  if (pmbp->pz4c->layout.centering == Z4cGridCentering::vertex) {
    RefineChiMinImpl<VertexCenteredZ4c>(pmbp);
  } else {
    RefineChiMinImpl<CellCenteredZ4c>(pmbp);
  }
}

template <typename Centering>
void Z4c_AMR::RefineChiMinImpl(MeshBlockPack *pmbp) {
  Mesh *pmesh       = pmbp->pmesh;
  int nmb           = pmbp->nmb_thispack;
  int mbs           = pmesh->gids_eachrank[global_variable::my_rank];
  auto &refine_flag = pmesh->pmr->refine_flag;
  const auto bounds = pmbp->pz4c->layout;
  const int is = bounds.is, nx1 = bounds.ie - bounds.is + 1;
  const int js = bounds.js, nx2 = bounds.je - bounds.js + 1;
  const int ks = bounds.ks, nx3 = bounds.ke - bounds.ks + 1;
  const int nkji = nx3 * nx2 * nx1;
  const int nji  = nx2 * nx1;
  auto &u0       = pmbp->pz4c->u0;
  int I_Z4C_CHI  = pmbp->pz4c->I_Z4C_CHI;
  // note: we need this to prevent capture by this in the lambda expr.
  auto chi_thresh = this->chi_thresh;
  auto root_lev = pmesh->root_level;
  auto max_ref_lev = this->max_ref_lev;

  par_for_outer(
    "Z4c_AMR::ChiMin", DevExeSpace(), 0, 0, 0, (nmb - 1),
    KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
      Real team_dmin;
      Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(tmember, nkji),
        [=](const int idx, Real &dmin) {
          int k = (idx) / nji;
          int j = (idx - k * nji) / nx1;
          int i = (idx - k * nji - j * nx1) + is;
          j += js;
          k += ks;
          dmin = fmin(u0(m, I_Z4C_CHI, k, j, i), dmin);
        },
        Kokkos::Min<Real>(team_dmin));

      if (team_dmin < chi_thresh) {
        refine_flag.d_view(m + mbs) = 1;
      }
      if (team_dmin > 1.25 * chi_thresh) {
        refine_flag.d_view(m + mbs) = -1;
      }
    });

  // sync host and device
  refine_flag.template modify<DevExeSpace>();
  refine_flag.template sync<HostMemSpace>();

  // enforce maximum refinement level
  for (int m = 0; m < nmb; ++m) {
    // current refinement level
    int level = pmesh->lloc_eachmb[m + mbs].level - pmesh->root_level;

    if (level > max_ref_lev) {
      // derefine mbs above the maximum set refinement level
      refine_flag.h_view(m + mbs) = -1;
    } else if (level == max_ref_lev && refine_flag.h_view(m + mbs) == 1) {
      // avoid over refining
      refine_flag.h_view(m + mbs) = 0;
    }
  }

  // sync host and device
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

// refine based on max{dchi}
void Z4c_AMR::RefineDchiMax(MeshBlockPack *pmbp) {
  if (pmbp->pz4c->layout.centering == Z4cGridCentering::vertex) {
    RefineDchiMaxImpl<VertexCenteredZ4c>(pmbp);
  } else {
    RefineDchiMaxImpl<CellCenteredZ4c>(pmbp);
  }
}

template <typename Centering>
void Z4c_AMR::RefineDchiMaxImpl(MeshBlockPack *pmbp) {
  Mesh *pmesh       = pmbp->pmesh;
  int nmb           = pmbp->nmb_thispack;
  int mbs           = pmesh->gids_eachrank[global_variable::my_rank];
  auto &refine_flag = pmesh->pmr->refine_flag;
  const auto bounds = pmbp->pz4c->layout;
  const int is = bounds.is, nx1 = bounds.ie - bounds.is + 1;
  const int js = bounds.js, nx2 = bounds.je - bounds.js + 1;
  const int ks = bounds.ks, nx3 = bounds.ke - bounds.ks + 1;
  const int nkji = nx3 * nx2 * nx1;
  const int nji  = nx2 * nx1;
  auto &u0       = pmbp->pz4c->u0;
  int I_Z4C_CHI  = pmbp->pz4c->I_Z4C_CHI;
  // note: we need this to prevent capture by this in the lambda expr.
  const bool bootstrapping = method == ChiTE && pmesh->time < chi_error_start_time;
  auto dchi_thresh = bootstrapping ? chi_error_bootstrap_threshold : this->dchi_thresh;
  auto dchi_derefine_factor = bootstrapping ? chi_error_bootstrap_derefine : this->dchi_derefine_factor;
  auto root_lev = pmesh->root_level;
  auto max_ref_lev = this->max_ref_lev;
  decltype(pmbp->pz4c->vertex_topology_plan->records.d_view) vertex_records;
  if constexpr (std::is_same_v<Centering, VertexCenteredZ4c>) {
    if (pmbp->pz4c->vertex_topology_plan == nullptr) {
      Kokkos::abort("VC dchi refinement requires the vertex topology plan");
    }
    vertex_records = pmbp->pz4c->vertex_topology_plan->records.d_view;
  }
  DvceArray1D<Real> block_dchi;
  DvceArray1D<int> block_dchi_ordinal;
  if (capture_replay_dchi) {
    Kokkos::realloc(block_dchi, nmb);
    Kokkos::realloc(block_dchi_ordinal, nmb);
    Kokkos::deep_copy(block_dchi, 0.0);
    Kokkos::deep_copy(block_dchi_ordinal, std::numeric_limits<int>::max());
  }
  const auto capture_dchi = capture_replay_dchi;
  const bool truncation = method == ChiTE && !bootstrapping;
  const Real error_length = chi_error_length;
  const auto sizes = pmbp->pmb->mb_size.d_view;
  // Points inside the accepted horizon do not drive refinement (Cartoon only).
  const bool masked = truncation && horizon_mask_scale > 0.0 &&
      pmbp->z4c_symmetry.mode == Z4cSymmetryMode::cartoon_so2;
  const HorizonMask horizon = BuildHorizonMask(
      pmbp->z4c_restart_state.fastflow, masked ? horizon_mask_scale : 0.0);
  const Real cell_offset =
      std::is_same_v<Centering, VertexCenteredZ4c> ? 0.0 : 0.5;


  if (dchi_shadow_nyquist) WriteDchiShadow(pmbp);

  par_for_outer(
    "Z4c_AMR::DchiMax", DevExeSpace(), 0, 0, 0, (nmb - 1),
    KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
      Real team_dmax;
      Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(tmember, nkji),
        [=](const int idx, Real &dmax) {
          int k = (idx) / nji;
          int j = (idx - k * nji) / nx1;
          int i = (idx - k * nji - j * nx1) + is;
          j += js;
          k += ks;
          // Per-block maxima must include both copies of shared vertices.
          // Global diagnostic ownership is unsuitable here: choosing one block
          // removes opposite faces from reflected blocks' sample sets.
          if (truncation) {
            if (horizon.nsurface > 0 &&
                horizon.Inside(
                    sizes(m).x1min + (i - is + cell_offset) * sizes(m).dx1,
                    sizes(m).x2min + (j - js + cell_offset) * sizes(m).dx2)) return;
            Real error = 0;
            for (int dir = 0; dir < 3; ++dir) {
              if ((dir == 0 && nx1 <= 1) || (dir == 1 && nx2 <= 1) ||
                  (dir == 2 && nx3 <= 1)) continue;
              // Use only active samples: inter-level and physical ghosts do not
              // have a guaranteed high enough order for D5/D6. Shift the seven-
              // point stencil at block edges, evaluating D5 at the target point.
              const int point = dir == 0 ? i : (dir == 1 ? j : k);
              const int lower = dir == 0 ? is : (dir == 1 ? js : ks);
              const int count = dir == 0 ? nx1 : (dir == 1 ? nx2 : nx3);
              if (count < 7) Kokkos::abort("chi_truncation requires 7 active points per direction");
              const int start = point-3 < lower ? lower :
                                (point+3 >= lower+count ? lower+count-7 : point-3);
              Real samples[7];
              for (int q = 0; q < 7; ++q) {
                const int shift = start+q-point;
                const Real value = u0(m, I_Z4C_CHI, k + (dir == 2 ? shift : 0),
                                     j + (dir == 1 ? shift : 0), i + (dir == 0 ? shift : 0));
                if (!Kokkos::isfinite(value)) {
                  Kokkos::abort("Nonfinite chi in truncation-error refinement stencil");
                }
                samples[q] = value;
              }
              const Real h = dir == 0 ? sizes(m).dx1 :
                             (dir == 1 ? sizes(m).dx2 : sizes(m).dx3);
              error = fmax(error, ChiDerivativeTruncationError(
                  samples, h, error_length, point-start-3));
            }
            if (!Kokkos::isfinite(error)) Kokkos::abort("Nonfinite chi truncation estimate");
            dmax = fmax(error, dmax);
            return;
          }
          // This is 2*dx*|grad(chi)| on an isotropic mesh, not |grad(chi)|.
          // Since chi is dimensionless, the indicator is dimensionless and follows a
          // self-similar feature without introducing a preferred physical length.
          Real d2 = SQR(u0(m,I_Z4C_CHI,k,j,i+1) - u0(m,I_Z4C_CHI,k,j,i-1));
          d2 += SQR(u0(m,I_Z4C_CHI,k,j+1,i) - u0(m,I_Z4C_CHI,k,j-1,i));
          if (nx3 > 1) {
            d2 += SQR(u0(m,I_Z4C_CHI,k+1,j,i) - u0(m,I_Z4C_CHI,k-1,j,i));
          }
          dmax = fmax((sqrt(d2)), dmax);
        },
        Kokkos::Max<Real>(team_dmax));

      if (team_dmax > dchi_thresh) {
        refine_flag.d_view(m + mbs) = 1;
      }
      if (team_dmax < dchi_derefine_factor * dchi_thresh) {
        refine_flag.d_view(m + mbs) = -1;
      }
      if (capture_dchi) block_dchi(m) = team_dmax;
    });

  if (capture_replay_dchi) {
    par_for("Z4c_AMR::DchiArgmax", DevExeSpace(), 0, nmb - 1, ks, ks + nx3 - 1,
            js, js + nx2 - 1, is, is + nx1 - 1,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
          Real d2 = SQR(u0(m, I_Z4C_CHI, k, j, i + 1) -
                        u0(m, I_Z4C_CHI, k, j, i - 1));
          d2 += SQR(u0(m, I_Z4C_CHI, k, j + 1, i) -
                    u0(m, I_Z4C_CHI, k, j - 1, i));
          if (nx3 > 1) {
            d2 += SQR(u0(m, I_Z4C_CHI, k + 1, j, i) -
                      u0(m, I_Z4C_CHI, k - 1, j, i));
          }
          if (sqrt(d2) == block_dchi(m)) {
            const int ordinal = ((k - ks) * nx2 + (j - js)) * nx1 + (i - is);
            Kokkos::atomic_min(&block_dchi_ordinal(m), ordinal);
          }
        });
  }

  // sync host and device
  refine_flag.template modify<DevExeSpace>();
  refine_flag.template sync<HostMemSpace>();

  // Honor the Z4c-specific cap as well as AthenaK's mesh-tree num_levels cap.
  // Deep-level gate: see deep_level in the header.
  DvceArray1D<Real> block_scale("Z4c deep-level scale", nmb);
  const bool gated = truncation && deep_level >= 0;
  if (gated) {
    const Real chi_min = deep_chi_min;
    Kokkos::parallel_for(
        "Z4c_AMR::DeepScale", Kokkos::RangePolicy<DevExeSpace>(0, nmb),
        KOKKOS_LAMBDA(const int m) {
          Real largest = 0.0;
          for (int k = ks; k < ks + nx3; ++k) {
            for (int j = js; j < js + nx2; ++j) {
              for (int i = is; i < is + nx1; ++i) {
                const Real chi = u0(m, I_Z4C_CHI, k, j, i);
                if (!(chi >= chi_min) || !(chi > 0.0)) continue;
                if (horizon.nsurface > 0 &&
                    horizon.Inside(
                        sizes(m).x1min + (i - is + cell_offset) * sizes(m).dx1,
                        sizes(m).x2min + (j - js + cell_offset) * sizes(m).dx2)) continue;
                const Real d1 = u0(m, I_Z4C_CHI, k, j, i + 1) - u0(m, I_Z4C_CHI, k, j, i - 1);
                const Real d2 = u0(m, I_Z4C_CHI, k, j + 1, i) - u0(m, I_Z4C_CHI, k, j - 1, i);
                largest = fmax(largest, sqrt(d1 * d1 + d2 * d2) / (2.0 * chi));
              }
            }
          }
          block_scale(m) = largest;
        });
  }
  const auto host_scale =
      Kokkos::create_mirror_view_and_copy(HostMemSpace(), block_scale);
  for (int m = 0; m < nmb; ++m) {
    int level = pmesh->lloc_eachmb[m + mbs].level - root_lev;
    if (gated) {
      int &flag = refine_flag.h_view(m + mbs);
      if (level >= deep_level && flag == 1 && !(host_scale(m) > deep_log_gradient)) {
        flag = 0;
      }
      if (level > deep_level && host_scale(m) < 0.4 * deep_log_gradient) flag = -1;
    }
    if (level > max_ref_lev) {
      refine_flag.h_view(m + mbs) = -1;
    } else if (level == max_ref_lev && refine_flag.h_view(m + mbs) == 1) {
      refine_flag.h_view(m + mbs) = 0;
    }
  }

  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
  if (capture_replay_dchi) {
    const auto host_dchi =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), block_dchi);
    const auto host_ordinal =
        Kokkos::create_mirror_view_and_copy(HostMemSpace(), block_dchi_ordinal);
    last_dchi_max.assign(static_cast<std::size_t>(nmb), 0.0);
    last_dchi_ordinal.assign(static_cast<std::size_t>(nmb), -1);
    for (int m = 0; m < nmb; ++m) {
      last_dchi_max[m] = host_dchi(m);
      last_dchi_ordinal[m] = host_ordinal(m);
    }
  }
}

void Z4c_AMR::WriteDchiShadow(MeshBlockPack *pmbp) {
  Mesh *pmesh = pmbp->pmesh;
  const auto bounds = pmbp->pz4c->layout;
  const int nmb = pmbp->nmb_thispack;
  const int mbs = pmesh->gids_eachrank[global_variable::my_rank];
  constexpr int kCategories = 3;  // interior, active-edge, coarse-fine-adjacent block
  DvceArray3D<Real> maximum("Z4c dchi shadow maxima", nmb, kCategories, Z4c::nz4c);
  DvceArray1D<int> coarse_fine("Z4c dchi shadow coarse-fine", nmb);
  Kokkos::deep_copy(maximum, 0.0);
  auto coarse_fine_host = Kokkos::create_mirror_view(coarse_fine);
  auto &neighbors = pmbp->pmb->nghbr.h_view;
  auto &levels = pmbp->pmb->mb_lev.h_view;
  for (int m = 0; m < nmb; ++m) {
    bool adjacent = false;
    for (int ox2 = -1; ox2 <= 1; ++ox2) {
      for (int ox1 = -1; ox1 <= 1; ++ox1) {
        if (ox1 == 0 && ox2 == 0) continue;
        for (int child = 0; child < 2; ++child) {
          const auto neighbor = neighbors(m, NeighborIndex(ox1, ox2, 0, child, 0));
          adjacent = adjacent || (neighbor.gid >= 0 && neighbor.lev != levels(m));
        }
      }
    }
    coarse_fine_host(m) = adjacent ? 1 : 0;
  }
  Kokkos::deep_copy(coarse_fine, coarse_fine_host);
  const auto u0 = pmbp->pz4c->u0;
  par_for("Z4c_AMR::DchiShadow", DevExeSpace(), 0, nmb - 1, bounds.ks,
          bounds.ke, bounds.js, bounds.je, bounds.is, bounds.ie,
          KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
            const bool edge = (i - bounds.is < 2 || bounds.ie - i < 2 ||
                               j - bounds.js < 2 || bounds.je - j < 2);
            for (int v = 0; v < Z4c::nz4c; ++v) {
              const Real value = FourthDifferenceShadow2D(
                  u0(m, v, k, j, i - 2), u0(m, v, k, j, i - 1),
                  u0(m, v, k, j, i), u0(m, v, k, j, i + 1),
                  u0(m, v, k, j, i + 2), u0(m, v, k, j - 2, i),
                  u0(m, v, k, j - 1, i), u0(m, v, k, j + 1, i),
                  u0(m, v, k, j + 2, i));
              if (!edge) Kokkos::atomic_max(&maximum(m, 0, v), value);
              if (edge) Kokkos::atomic_max(&maximum(m, 1, v), value);
              if (coarse_fine(m) != 0) Kokkos::atomic_max(&maximum(m, 2, v), value);
            }
          });
  const auto host = Kokkos::create_mirror_view_and_copy(HostMemSpace(), maximum);
  std::ostringstream name;
  name << "z4c_amr_shadow.rank" << std::setw(4) << std::setfill('0')
       << global_variable::my_rank << ".csv";
  const bool first = !std::ifstream(name.str()).good();
  std::ofstream output(name.str(), std::ios::app);
  if (!output) Kokkos::abort("cannot open Z4c AMR shadow diagnostic");
  if (first) output << "cycle,time,gid,level,region,component,eta4\n";
  constexpr std::array<const char *, kCategories> labels = {
      "clean_interior", "block_edge", "coarse_fine_adjacent_block"};
  for (int m = 0; m < nmb; ++m) {
    const auto &location = pmesh->lloc_eachmb[m + mbs];
    for (int category = 0; category < kCategories; ++category) {
      for (int v = 0; v < Z4c::nz4c; ++v) {
        output << pmesh->ncycle << ',' << std::setprecision(17) << pmesh->time << ','
               << (m + mbs) << ',' << location.level << ',' << labels[category] << ','
               << Z4c::Z4c_names[v] << ',' << host(m, category, v) << '\n';
      }
    }
  }
  if (!output) Kokkos::abort("cannot write Z4c AMR shadow diagnostic");
}

// Enforce some minimum resolution within a certain spherical region
void Z4c_AMR::RefineRadii(MeshBlockPack *pmbp) {
  Mesh *pmesh       = pmbp->pmesh;
  auto &refine_flag = pmesh->pmr->refine_flag;
  auto &size        = pmbp->pmb->mb_size;
  int nmb           = pmbp->nmb_thispack;
  int mbs           = pmesh->gids_eachrank[global_variable::my_rank];

  for (int m = 0; m < nmb; ++m) {
    // current refinement level
    int level = pmesh->lloc_eachmb[m + mbs].level - pmesh->root_level;

    // extract MeshBlock bounds
    Real &x1min = size.h_view(m).x1min;
    Real &x1max = size.h_view(m).x1max;
    Real &x2min = size.h_view(m).x2min;
    Real &x2max = size.h_view(m).x2max;
    Real &x3min = size.h_view(m).x3min;
    Real &x3max = size.h_view(m).x3max;

    const Real rmin2 = SquaredDistanceToAABB(
        0.0, 0.0, 0.0, x1min, x1max, x2min, x2max, x3min, x3max);

    for (size_t ir = 0; ir < radius.size(); ++ir) {
      if (rmin2 < SQ(radius[ir])) {
        if (level < reflevel[ir]) {
          refine_flag.h_view(m + mbs) = 1;
        } else if (level == reflevel[ir] && refine_flag.h_view(m + mbs) == -1) {
          refine_flag.h_view(m + mbs) = 0;
        }
      }
    }
  }

  // sync host and device
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

} // namespace z4c
