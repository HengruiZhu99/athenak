// Copyright(C) 2026 AthenaK contributors. BSD-3-Clause; see LICENSE.
//! \file z4c_hyperboloidal_rhs.cpp
//! \brief Rank-batched mapped RHS on disjoint native block work lists.

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "bvals/multirate_exchange.hpp"
#include "driver/driver.hpp"
#include "mesh/mesh.hpp"
#include "z4c_hyperboloidal/dissipation_plan.hpp"
#include "z4c_hyperboloidal/endpoint_state.hpp"
#include "z4c_hyperboloidal/point_rhs.hpp"
#include "z4c_hyperboloidal/surface_exchange.hpp"
#include "z4c_hyperboloidal/units.hpp"
#include "z4c_hyperboloidal/z4c_hyperboloidal.hpp"

namespace z4c_hyperboloidal {

namespace {
// Each field stores its value, three gradients, nine Hessian entries and transport.
constexpr int components_per_jet = 14;

template <class... T>
KOKKOS_INLINE_FUNCTION void Capture(const T &...) {}

// The interior and non-scri dependent lists contain no radial closure rows.
// Compile their point kernel without the endpoint reconstruction temporaries.
// nvcc admits no device lambda inside a generic lambda, hence a function template.
template <bool with_radial_rows, bool precomputed_jets, class Policy, class Cells,
          class Blocks, class Surface, class Parameters>
void EvaluateBlocks(const Policy &bulk_policy, const DvceArray1D<int> &selected,
                    const Cells &cells, const Blocks &blocks, const Surface &surface,
                    const DvceArray1D<mapped::Point> &maps,
                    const DvceArray1D<CartesianChartJets> &refs,
                    const DvceArray1D<StationaryGaugeSource<Real>> &sources,
                    const DvceArray1D<mapped::Jet> &weights,
                    const DvceArray1D<OmegaJet<Real>> &omega, const Parameters &params,
                    const DvceArray5D<Real> &delta, const DvceArray5D<Real> &output,
                    const DvceArray2D<Real> &scratch, const DvceArray1D<int> &statuses,
                    const DvceArray1D<Real> &gaps, const DvceArray1D<Real> &cfls, Real dt,
                    int count, IndependentFields ind) {
  Kokkos::parallel_for(
      "hyperboloidal block RHS", bulk_policy, KOKKOS_LAMBDA(int index) {
        // nvcc cannot first-capture a variable inside a constexpr-if branch.
        Capture(blocks, surface, refs, sources, weights, omega, params, scratch, statuses,
                output);
        const int p = selected(index);
        const auto c = cells(p);
        const auto map = maps(p);
        const Real inv_h[3] = {Real(count), Real(count), Real(count)};
        const BlockPointReader reader{delta, c.m, c.k, c.j, c.i};
        BulkPointResult result;
        if constexpr (precomputed_jets) {
          const Real radius = SphericalPolicy::Radius(map.x);
          if (!Kokkos::isfinite(radius) || !(radius >= 0) ||
              (radius == 0 && !params.residual_weight.Regular())) {
            statuses(p) = static_cast<int>(PointStatus::invalid_input);
            return;
          }
          PointForcing forcing;
          for (int f = 0; f < Fields::count; ++f)
            forcing.dissipation[f] = output(c.m, f, c.k, c.j, c.i);
          const bool endpoint = with_radial_rows && surface.HasRadialRow(p);
          const auto load = [&](int f, bool second) {
            const int first = components_per_jet * ind.Slot(f);
            mapped::Jet q(scratch(first, index));
            for (int k = 0; k < 3; ++k) {
              q.d[k] = scratch(first + 1 + k, index);
              if (second) {
                for (int l = 0; l < 3; ++l)
                  q.h[k][l] = scratch(first + 4 + 3 * k + l, index);
              }
            }
            forcing.transport[f] = scratch(first + 13, index);
            if (f == Fields::chi) {
              forcing.transport[f] *= params.residual_weight.Regular()
                                          ? weights(p).f
                                          : params.residual_weight.Value(map.x);
              if (params.residual_weight.Regular()) return refs(p)[f] + weights(p) * q;
              const auto r2 = SphericalPolicy::Radius2(map.x);
              return (q + refs(p)[f] / r2) * r2;
            }
            if (f == Fields::lapse) {
              ApplyCompatibleLapse(q, reader, map, inv_h, radius, params);
            }
            auto restored = q + refs(p)[f];
            if (endpoint && f >= Fields::shift && f < Fields::shift + 3)
              restored = restored + surface.NormalCorrection(p, map, f - Fields::shift);
            return restored;
          };
          result =
              EvaluateBulkFieldJets(map, params, sources(p), forcing, load, omega(p),
                                    ind.all);
        } else {
          PointState state;
          if constexpr (with_radial_rows) {
            state = surface.HasRadialRow(p)
                        ? EndpointState(p, reader, map, inv_h, refs(p), params, surface,
                                        &weights(p), ind)
                        : BuildPointState(reader, map, inv_h, refs(p), params, nullptr,
                                          &weights(p), blocks(c.m).face < 0, ind);
          } else {
            state = BuildPointState(reader, map, inv_h, refs(p), params, nullptr,
                                    &weights(p), blocks(c.m).face < 0, ind);
          }
          statuses(p) = static_cast<int>(state.status);
          if (state.status != PointStatus::success) return;
          PointForcing forcing;
          for (int f = 0; f < Fields::count; ++f) {
            forcing.transport[f] = state.transport[f];
            forcing.dissipation[f] = output(c.m, f, c.k, c.j, c.i);
          }
          result = EvaluateBulkPoint(map, state.jets, params, sources(p), forcing,
                                     &omega(p));
        }
        statuses(p) = static_cast<int>(result.status);
        gaps(p) = result.gap;
        cfls(p) = dt * count * (result.speed[0] + result.speed[1] + result.speed[2]);
        if (dt / fmin(params.tau, Real(InnerTelegrapher::tau)) > .25)
          statuses(p) = static_cast<int>(PointStatus::cfl_exceeded);
        for (int f = 0; f < Fields::count; ++f) output(c.m, f, c.k, c.j, c.i) = result.rate[f];
      });
}
}  // namespace

TaskStatus Z4cHyperboloidal::CalcRHS(Driver *driver, int stage, RHSSubset subset,
                                     Real max_characteristic_cfl,
                                     bvals::multirate::RecordExchange *progress,
                                     const std::function<void()> &host_work) {
  if (!plans_ready_) throw std::logic_error("Hyperboloidal RHS has no stage plans");
  if (!driver->UsesSchemeARK() || stage < 1 || stage > 4) {
    throw std::invalid_argument("Hyperboloidal RHS requires classical RK4 stage");
  }
  const auto &lists = active_blocks.extent(0) ? active_rhs_points : rhs_points_;
  const auto selected = lists[static_cast<int>(subset)];
  if (!selected.extent(0)) {
    if (host_work) {
      host_work();
      Kokkos::fence("surface-only stage complete");
    }
    return TaskStatus::complete;
  }
  const auto cells = points.d_view;
  const auto maps = geometry;
  const auto blocks = pmy_pack->pmb->mb_map.d_view;
  const auto refs = reference;
  const auto sources = stationary_source;
  const auto weights = residual_weights;
  const auto omega = spatial_omega;
  const auto params = parameters;
  const auto physical = u0, delta = residual, output = u_rhs;
  const auto statuses = rhs_status;
  const auto gaps = rhs_gap, cfls = rhs_cfl;
  const auto dissipation = dissipation_plan_->Bind();
  // The joined dependent batch has current bulk ghosts and scri samples. Its
  // ordinary points ignore the endpoint cache, as in the original work lists.
  const bool radial = (subset == RHSSubset::Surface || subset == RHSSubset::Dependent) &&
                      lists[static_cast<int>(RHSSubset::Surface)].extent(0);
  const auto surface =
      radial ? surface_exchange_->PrepareRadialJets()
             : SurfaceExchange::CachedKernel{surface_exchange_->BindKernel(),
                                             DvceArray2D<mapped::Jet>()};
  const bool shell_residual = ko_shell_residual;
  // ko is a dimensionless strength; the KO operator is a rate (length weight -1).
  const Real epsilon = ko / units::length, dt = active_step_dt > 0 ? active_step_dt : pmy_pack->pmesh->dt;
  const int count = n[0];
  const int selected_count = selected.extent_int(0);
  // Keep each subset's halo dependencies. RHS storage holds KO only until the
  // point kernel loads all fields, including Lambda's contribution to D.
  constexpr int shift_start = components_per_jet * Fields::max_independent;
  const auto ind = independent;
  const int angular_order = angular_stencil_points == 7 ? 6 : 4;
  const bool precompute_jets = split_bulk_jets_;
  if (precompute_jets && selected_count > residual_jet_scratch_.extent_int(1)) {
    residual_jet_scratch_ = DvceArray2D<Real>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "hyperboloidal residual jets"),
        shift_start + 3, selected_count);
  }
  const auto scratch = residual_jet_scratch_;
  using KOIndex = std::int64_t;
  Kokkos::parallel_for(
      "hyperboloidal field KO",
      Kokkos::RangePolicy<Kokkos::IndexType<KOIndex>>(0, KOIndex(selected_count) * nvar),
      KOKKOS_LAMBDA(KOIndex task) {
        const int index = static_cast<int>(task % selected_count);
        const int f = static_cast<int>(task / selected_count);
        const int p = selected(index);
        const auto c = cells(p);
        // Shell lines stay in evolved storage, where the residual is u-reference
        // with chi divided by its weight. Constrained components keep the field.
        if (shell_residual && blocks(c.m).face >= 0 && ind.Has(f)) {
          const Real scale = f != Fields::chi ? 1
                             : params.residual_weight.Regular()
                                   ? weights(p).f
                                   : params.residual_weight.Value(maps(p).x);
          output(c.m, f, c.k, c.j, c.i) =
              scale * dissipation.Evaluate(p, f, {delta, c.m, c.k, c.j, c.i}, epsilon);
        } else {
          output(c.m, f, c.k, c.j, c.i) =
              dissipation.Evaluate(p, f, {physical, c.m, c.k, c.j, c.i}, epsilon);
        }
        if (precompute_jets && f == 0) {
          const auto &map = maps(p);
          const BlockPointReader reader{delta, c.m, c.k, c.j, c.i};
          Real beta[3];
          for (int a = 0; a < 3; ++a)
            beta[a] = reader(22 + a) + refs(p)[22 + a].f - map.x[a] / units::length;
          const bool affine =
              blocks(c.m).face < 0 && !(radial && surface.HasRadialRow(p));
          const auto shift = LogicalShift::Project(map, beta, affine);
          for (int a = 0; a < 3; ++a) scratch(shift_start + a, index) = shift.value[a];
        }
      });
  auto bulk_policy = Kokkos::RangePolicy<>(0, selected_count);
#ifdef KOKKOS_ENABLE_SYCL
  // A chunk of one selects Kokkos automatic sizing. Larger chunks set the workgroup.
  bulk_policy.set_chunk_size(rhs_workgroup_size_);
#endif
  // Each field's logical finite differences are independent. Store their Cartesian
  // jets component-major so adjacent points write adjacent device addresses.
  if (precompute_jets) {
    Kokkos::parallel_for(
        "hyperboloidal residual field jets",
        Kokkos::RangePolicy<Kokkos::IndexType<KOIndex>>(
            0, KOIndex(selected_count) * ind.Count()),
        KOKKOS_LAMBDA(KOIndex task) {
          const int index = static_cast<int>(task % selected_count);
          const int slot = static_cast<int>(task / selected_count);
          const int field = ind.Field(slot);
          const int p = selected(index);
          const auto c = cells(p);
          const auto map = maps(p);
          const BlockPointReader reader{delta, c.m, c.k, c.j, c.i};
          const Real inv_h[3] = {Real(count), Real(count), Real(count)};
          LogicalShift shift;
          for (int a = 0; a < 3; ++a) shift.value[a] = scratch(shift_start + a, index);
          Real transport = 0;
          const auto jet =
              radial && surface.HasRadialRow(p)
                  ? SampleEndpointJet(p, field, reader, inv_h, shift, surface, transport)
                  : SampleResidualJet(reader, field, map, inv_h, shift,
                                      Fields::NeedsBulkHessian(field), transport,
                                      blocks(c.m).face < 0, angular_order);
          const int first = components_per_jet * slot;
          scratch(first, index) = jet.f;
          for (int a = 0; a < 3; ++a) {
            scratch(first + 1 + a, index) = jet.d[a];
            for (int b = 0; b < 3; ++b)
              scratch(first + 4 + 3 * a + b, index) = jet.h[a][b];
          }
          scratch(first + 13, index) = transport;
        });
  }
  const auto evaluate = [&](auto radial_rows, auto precomputed) {
    EvaluateBlocks<decltype(radial_rows)::value, decltype(precomputed)::value>(
        bulk_policy, selected, cells, blocks, surface, maps, refs, sources, weights,
        omega, params, delta, output, scratch, statuses, gaps, cfls, dt, count, ind);
  };
  if (radial && precompute_jets) {
    evaluate(std::true_type{}, std::true_type{});
  } else if (radial) {
    evaluate(std::true_type{}, std::false_type{});
  } else if (precompute_jets) {
    evaluate(std::false_type{}, std::true_type{});
  } else {
    evaluate(std::false_type{}, std::false_type{});
  }
#if MPI_PARALLEL_ENABLED
  // Give posted records one poll on the calling MPI thread. The host-scalar
  // validity reduction below waits for the bulk kernels to finish.
  if (progress != nullptr) {
    progress->Poll();
  }
#else
  (void)progress;
#endif
  if (host_work) host_work();
  int invalid = 0;
  Kokkos::parallel_reduce(
      "hyperboloidal RHS validity", Kokkos::RangePolicy<>(0, selected_count),
      KOKKOS_LAMBDA(int i, int &bad) {
        const int point = selected(i);
        if (statuses(point) != static_cast<int>(PointStatus::success)) {
          bad = 2;
        } else if (bad < 1 && max_characteristic_cfl > 0 &&
                   (!Kokkos::isfinite(cfls(point)) ||
                    cfls(point) > max_characteristic_cfl)) {
          bad = 1;
        }
      },
      Kokkos::Max<int>(invalid));
  if (invalid == 1) {
    throw std::runtime_error(
        "Multirate monitored characteristic CFL bound exceeded; fixed timestep and "
        "hierarchy retained, run stopped");
  }
  if (invalid == 2) throw std::runtime_error("Invalid native hyperboloidal bulk RHS");
  return TaskStatus::complete;
}
}  // namespace z4c_hyperboloidal
