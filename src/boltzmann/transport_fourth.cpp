#include <cstdint>
#include <limits>

#include "boltzmann/boltzmann.hpp"
#include "boltzmann/fourth_order.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"

namespace boltzmann {

TaskStatus Boltzmann::FluxesFourth(Driver* driver, int stage) {
  const auto sz = pack->pmb->mb_size.d_view;
  const auto b = pack->pmesh->mb_indcs;
  const auto native = pack->pz4c->u_adm_native;
  const auto cells = geometry;
  const auto faces = face_geometry;
  const auto a = speeds;
  const auto inv = inverse_budget;
  const auto parent = coarse;
  const auto rules = polar_rules;
  const auto polar = polar_flux_weights;
  const bool theta = theta_latitude && (latitude_parts & 1);
  const bool theta_source = theta_latitude && (latitude_parts & 2);
  const bool theta_faces = theta_latitude && (latitude_parts & 4);
  const auto lat_source = latitude_source;
  const auto lat_faces = latitude_faces;
  const bool mapped = adaptive;
  const auto table = map_table;
  const auto in_plane = sector_table;
  const int bands = nmu;
  const bool multilevel = pack->pmesh->multilevel;
  const auto neighbors = pack->pmb->nghbr.d_view;
  const auto levels = pack->pmb->mb_lev.d_view;
  // Four spatial sides, four angular sides and the source share one Euler
  // donor budget. Reserve a known spatial share for fine-to-coarse reflux.
  const Real space_floor = multilevel ? .08 : .02;
  const Real normalization = multilevel ? 1 + 4 * space_floor + 5 * .02 : 1.18;
  const Real reflux_share = space_floor / normalization;
  const int hemisphere = nmu_half, sectors = npsi, count = nang,
            blocks = pack->nmb_thispack;
  const Real start = mu_min, dm = dmu, dp = dpsi;
  const bool ssp4 = driver->integrator == "ssprk104";
  // The angular-momentum state has no redshift source: no a[4], no sink share of the
  // donor budget and four flux passes.
  const bool sourceless = conserve_j;
  const bool weighted_flux = weighted_reconstruction;
  const auto radial_faces = radial_face_weights;
  using PhasePolicy = Kokkos::MDRangePolicy<DevExeSpace,
      Kokkos::Rank<4, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
  using Location = Kokkos::MaxLoc<Real, std::int64_t>;
  // The accepted metric sets the next timestep. With an occupancy floor the
  // bound also follows the radiation, including on a prescribed metric.
  const bool rebuild = !speed_cache_valid;
  const bool bound_step = rebuild ? (stage == 0 || fixed_metric)
                                  : (stage == 0 && timestep_floor > 0);
  // Occupancy and peak read an energy; the donor caps below act on the transported
  // state. The energy only matters through the occupancy threshold, which exists only
  // with timestep_floor > 0 (otherwise every comparison with threshold = -1 holds for
  // any value >= 0). The angular-momentum state then reads the low-order energy
  // u / <w> (FormOccupancy), not the recovered fourth-order energy; with
  // occupancy = content both states compare the energy content rho e instead.
  const bool thresholded = bound_step && timestep_floor > 0;
  const auto intensity =
      thresholded && (conserve_j || occupancy_content) ? FormOccupancy() : Energy();
  const std::int64_t ni = intensity.extent_int(4), nj = intensity.extent_int(3);
  // The donor caps below keep every Euler stage positive and conservative for
  // any step. The step therefore only has to resolve the bins that carry the
  // radiation: a phase cell whose mean is below a fixed fraction of the peak
  // ordinate has its outflow capped instead of setting the step.
  Real threshold = -1;
  if (bound_step && timestep_floor > 0) {
    Real peak = 0;
    Kokkos::parallel_reduce("FV4 peak ordinate", PhasePolicy(
        {0, 0, b.js, b.is}, {blocks, count, b.je + 1, b.ie + 1}, {1, 1, 4, 32}),
        KOKKOS_LAMBDA(int m, int n, int j, int i, Real& largest) {
          largest = fmax(largest, intensity(m, n, 0, j, i));
        }, Kokkos::Max<Real>(peak));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
    threshold = timestep_floor * peak;
  }
  // Interior phase cell: raise the bound over occupied bins and over all bins.
  const auto step_bound = KOKKOS_LAMBDA(int m, int n, int j, int i, Real total,
                                        Real& largest, Location::value_type& all) {
    PhaseCell p{i, j, n / sectors, n % sectors};
    Real h[2] = {sz(m).dx1, sz(m).dx2};
    const Real mean = intensity(m, n, 0, j, i);
    Real rate = multilevel ? total * normalization / .99 : total;
    Real occupied = mean > threshold ? rate : 0;
    if (multilevel) {
      for (int side = 0; side < 4; ++side) {
        const bool on_face = side == 0   ? i == b.is
                             : side == 1 ? i == b.ie
                             : side == 2 ? j == b.js
                                         : j == b.je;
        if (!on_face) continue;
        if (!HasCoarserFace(neighbors, m, side, levels(m))) continue;
        const int d = side / 2;
        const auto face = p.Shift(d, side % 2, sectors);
        // Parent width is twice this fine width. Keep a smooth inflow
        // below its reserved share without an extra MPI exchange.
        const Real inflow = fabs(face.Read(a[d], m, sectors)) /
                            (.99 * 2 * h[d] * reflux_share);
        rate = fmax(rate, inflow);
        // The coarse donor lies across the face, in this block's ghosts.
        const auto donor = p.Shift(d, side % 2 ? 1 : -1, sectors);
        if (fmax(mean, donor.Read(intensity, m, sectors)) > threshold)
          occupied = fmax(occupied, inflow);
      }
    }
    largest = fmax(largest, occupied);
    if (rate > all.val) {
      all.val = rate;
      all.loc = ((static_cast<std::int64_t>(m) * count + n) * nj + j) * ni + i;
    }
  };
  Real maxrate = 0;
  Location::value_type every;
  every.val = 0;
  every.loc = 0;
  const auto cut = excision;
  if (!speed_cache_valid) {
    for (int d = 0; d < 2; ++d) {
      const int di = d == 0, dj = d == 1;
      par_for(
          "FV4 spatial face frames", DevExeSpace(), 0, blocks - 1, b.js - 1,
          b.je + 1 + dj, b.is - 1, b.ie + 1 + di,
          KOKKOS_LAMBDA(int m, int j, int i) {
            using A = adm::ADM;
            auto midpoint = [&](int v) {
              return (9 * (native(m, v, 0, j, i) +
                           native(m, v, 0, j + di, i + dj)) -
                      native(m, v, 0, j - di, i - dj) -
                      native(m, v, 0, j + 2 * di, i + 2 * dj)) /
                     16;
            };
            const int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
            Real metric[3][3];
            for (int k = 0; k < 3; ++k)
              for (int l = 0; l < 3; ++l)
                metric[k][l] = midpoint(A::I_ADM_GXX + sym[k][l]);
            const bool flat =
                cut.Inside(sz(m).x1min + (i - b.is + 0.5 * dj) * sz(m).dx1,
                           sz(m).x2min + (j - b.js + 0.5 * di) * sz(m).dx2);
            Frame frame{};
            frame.Set(metric, flat);
            const bool axis = di && i == b.is && sz(m).x1min == 0;
            auto& f = faces(m, d, j, i);
            f.minus_shift = axis || flat ? 0 : -midpoint(A::I_ADM_BETAX + d);
            for (int k = 0; k < 3; ++k)
              f.triad[k] = axis ? 0
                                : (flat ? 1 : midpoint(A::I_ADM_ALPHA)) * frame.inverse[k][d];
            f.killing_norm = (sz(m).x1min + (i - b.is + 0.5 * dj) * sz(m).dx1) *
                             frame.co[2][2];
          });
      const auto lat = d == 0 ? latitude_x1 : latitude_x2;
      par_for(
          "FV4 spatial face characteristics", DevExeSpace(), 0, blocks - 1, 0,
          count - 1, b.js - 1, b.je + 1 + dj, b.is - 1, b.ie + 1 + di,
          KOKKOS_LAMBDA(int m, int n, int j, int i) {
            Real mu = start + (n / sectors + 0.5) * dm,
                 psi = (n % sectors + 0.5) * dp;
            if (theta) {
              // Band mean of the face speed and its in-band latitude weights.
              const auto& rule = rules(n / sectors);
              Real mean = 0, weights[4]{};
              for (int q = 0; q < 4; ++q) {
                const Real s = sqrt(fmax(0., 1 - rule.mu[q] * rule.mu[q]));
                const Real dir[3] = {s * cos(psi), s * sin(psi), rule.mu[q]};
                const Real v = rule.weight[q] * faces(m, d, j, i).Speed(dir);
                mean += v;
                for (int k = 0; k < 4; ++k) weights[k] += v * rule.basis[q][k];
              }
              a[d](m, n, 0, j, i) = mean;
              int c = 0;
              for (int k = 0; k < 4; ++k)
                if (rule.offset + k != 0) lat[c++](m, n, 0, j, i) = weights[k];
              return;
            }
            if (mapped) {
              // Band-centre direction at the face, from the two cells on each
              // side of it.
              const int band = n / sectors, sector = n % sectors;
              mu = (9 * (table(m, band, 0, j, i) + table(m, band, 0, j - dj, i - di)) -
                    table(m, band, 0, j + dj, i + di) -
                    table(m, band, 0, j - 2 * dj, i - 2 * di)) / 16;
              // The sector centre likewise; slot zero is continuous in space.
              psi = (9 * (in_plane(m, sector, 0, j, i) + in_plane(m, sector, 0, j - dj, i - di)) -
                     in_plane(m, sector, 0, j + dj, i + di) -
                     in_plane(m, sector, 0, j - 2 * dj, i - 2 * di)) / 16;
            }
            Real s = sqrt(fmax(0., 1 - mu * mu)),
                 dir[3] = {s * cos(psi), s * sin(psi), mu};
            a[d](m, n, 0, j, i) = faces(m, d, j, i).Speed(dir);
          });
    }
    // Nearby angles reuse the same geometry, while neighboring radial cells
    // occupy contiguous addresses in each output ordinate.
    Kokkos::parallel_for(
        "FV4 angular characteristics", PhasePolicy(
            {0, 0, b.js - 1, b.is - 1}, {blocks, count, b.je + 2, b.ie + 2}, {1, 8, 1, 16}),
        KOKKOS_LAMBDA(int m, int n, int j, int i) {
          Real mu = start + (n / sectors + 0.5) * dm,
               psi = (n % sectors + 0.5) * dp;
          const Geometry& g = cells(m, j, i);
          if (mapped) {
            using namespace map_slot;  // NOLINT
            const int band = n / sectors;
            auto at = [&](int slot) { return table(m, slot * bands + band, 0, j, i); };
            auto sector_at = [&](int slot) {
              return in_plane(m, slot * sectors + n % sectors, 0, j, i);
            };
            psi = sector_at(sector_slot::centre);
            // Latitude face: photon rate less the motion of the face itself.
            if (band % hemisphere == 0) {
              a[2](m, n, 0, j, i) = 0;
            } else {
              const Rates r = Characteristics(g, at(edge), psi);
              a[2](m, n, 0, j, i) = (r.mu - at(edge_dt) - r.speed[0] * at(edge_dr) -
                                     r.speed[1] * at(edge_dz)) / at(edge_jac);
            }
            // Sector face, at each latitude node of the band: photon rate less
            // the motion of the face, per unit eta.
            const Real face = sector_at(sector_slot::edge), slope = sector_at(sector_slot::edge_jac),
                       moving = sector_at(sector_slot::edge_dt),
                       along_r = sector_at(sector_slot::edge_dr),
                       along_z = sector_at(sector_slot::edge_dz);
            Real mean = 0, weights[4]{};
            for (int q = 0; q < 4; ++q) {
              const Rates r = Characteristics(g, at(node + q), face);
              const Real v = at(weight + q) *
                             (r.psi - moving - r.speed[0] * along_r - r.speed[1] * along_z) / slope;
              mean += v;
              for (int k = 0; k < 4; ++k) weights[k] += v * at(basis + 4 * q + k);
            }
            a[3](m, n, 0, j, i) = mean;
            const int first = static_cast<int>(at(offset));
            int c = 0;
            for (int k = 0; k < 4; ++k)
              if (first + k != 0) polar[c++](m, n, 0, j, i) = weights[k];
            if (!sourceless) a[4](m, n, 0, j, i) = Characteristics(g, at(centre), psi).redshift;
            return;
          }
          a[2](m, n, 0, j, i) =
              n / sectors % hemisphere == 0
                  ? 0
                  : Characteristics(g, start + n / sectors * dm, psi).mu;
          const auto& rule = rules(n / sectors);
          Real mean = 0, weights[4]{};
          for (int q = 0; q < 4; ++q) {
            Real v = rule.weight[q] *
                     Characteristics(g, rule.mu[q], n % sectors * dp).psi;
            mean += v;
            for (int k = 0; k < 4; ++k) weights[k] += v * rule.basis[q][k];
          }
          a[3](m, n, 0, j, i) = mean;
          int c = 0;
          for (int k = 0; k < 4; ++k)
            if (rule.offset + k != 0) polar[c++](m, n, 0, j, i) = weights[k];
          if (theta_source) {
            // Band mean of the redshift rate at the sector centre, as for the
            // spatial faces.
            Real q_mean = 0, q_weights[4]{};
            for (int q = 0; q < 4; ++q) {
              const Real v = rule.weight[q] * Characteristics(g, rule.mu[q], psi).redshift;
              q_mean += v;
              for (int k = 0; k < 4; ++k) q_weights[k] += v * rule.basis[q][k];
            }
            a[4](m, n, 0, j, i) = q_mean;
            c = 0;
            for (int k = 0; k < 4; ++k)
              if (rule.offset + k != 0) lat_source[c++](m, n, 0, j, i) = q_weights[k];
          } else if (!sourceless) {
            a[4](m, n, 0, j, i) = Characteristics(g, mu, psi).redshift;
          }
        });
    const PhasePolicy budget_cells({0, 0, b.js - 1, b.is - 1},
                                   {blocks, count, b.je + 2, b.ie + 2}, {1, 1, 4, 32});
    const auto cell_budget = KOKKOS_LAMBDA(int m, int n, int j, int i) {
      PhaseCell p{i, j, n / sectors, n % sectors};
      Real h[4] = {sz(m).dx1, sz(m).dx2, dm, dp};
      Real total = sourceless ? 0 : fabs(p.Read(a[4], m, sectors));
      for (int d = 0; d < 4; ++d) {
        Real right = d == 2 && (p.band + 1) % hemisphere == 0
                         ? 0
                         : p.Shift(d, 1, sectors).Read(a[d], m, sectors);
        total += (fabs(right) + fabs(p.Read(a[d], m, sectors))) / h[d];
      }
      inv(m, n, 0, j, i) = total > 0 ? 1 / total : 0;
      return total;
    };
    // Only the accepted metric sets the next timestep. At intermediate stages
    // retain every donor budget and evaluate the volume source directly.
    if (!bound_step) {
      Kokkos::parallel_for("FV4 stage donor budgets", budget_cells,
          KOKKOS_LAMBDA(int m, int n, int j, int i) { cell_budget(m, n, j, i); });
      source_free = false;
    } else {
      Real maxsource = 0;
      Kokkos::parallel_reduce("FV4 outgoing flux budgets", budget_cells,
          KOKKOS_LAMBDA(int m, int n, int j, int i, Real& largest, Real& sink,
                        Location::value_type& all) {
            const Real total = cell_budget(m, n, j, i);
            if (!sourceless) sink = fmax(sink, fabs(a[4](m, n, 0, j, i)));
            if (j >= b.js && j <= b.je && i >= b.is && i <= b.ie)
              step_bound(m, n, j, i, total, largest, all);
          },
          Kokkos::Max<Real>(maxrate), Kokkos::Max<Real>(maxsource), Location(every));
      source_free = maxsource == 0;
      if (source_free) Kokkos::deep_copy(DevExeSpace(), source, 0.);
    }
    speed_cache_valid = true;
  } else if (bound_step) {
    // Same characteristics, new occupancy: reuse the stored donor budgets.
    Kokkos::parallel_reduce("FV4 occupied flux budgets", PhasePolicy(
        {0, 0, b.js, b.is}, {blocks, count, b.je + 1, b.ie + 1}, {1, 1, 4, 32}),
        KOKKOS_LAMBDA(int m, int n, int j, int i, Real& largest,
                      Location::value_type& all) {
          const Real budget = inv(m, n, 0, j, i);
          step_bound(m, n, j, i, budget > 0 ? 1 / budget : 0, largest, all);
        }, Kokkos::Max<Real>(maxrate), Location(every));
  }
  if (bound_step) {
    const Real tiny = std::numeric_limits<Real>::min();
    dtnew = (ssp4 ? 6 : 1) / fmax(maxrate, tiny);
    Real global = every.val;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &global, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
    dt_all_bins = (ssp4 ? 6 : 1) / fmax(global, tiny);
    for (auto& value : limiter) value = std::numeric_limits<Real>::lowest();
    if (every.val == global && global > 0) {
      std::int64_t index = every.loc;
      const int i = index % ni;
      index /= ni;
      const int j = index % nj;
      index /= nj;
      const int n = index % count, m = index / count;
      const auto& size = pack->pmb->mb_size.h_view(m);
      limiter[0] = size.x1min + (i - b.is + 0.5) * size.dx1;
      limiter[1] = size.x2min + (j - b.js + 0.5) * size.dx2;
      limiter[2] = start + (n / sectors + 0.5) * dm;
      limiter[3] = (n % sectors + 0.5) * dp;
    }
  }
  if (bound_step && step_diagnostic) {
    // The occupied phase cell that sets the applied bound, its rate through
    // each pair of faces, and the map parameters there.
    Location::value_type worst;
    worst.val = 0;
    worst.loc = 0;
    Kokkos::parallel_reduce("FV4 step limiter", PhasePolicy(
        {0, 0, b.js, b.is}, {blocks, count, b.je + 1, b.ie + 1}, {1, 1, 4, 32}),
        KOKKOS_LAMBDA(int m, int n, int j, int i, Location::value_type& w) {
          const Real budget = inv(m, n, 0, j, i);
          if (!(intensity(m, n, 0, j, i) > threshold) || !(budget > 0)) return;
          if (1 / budget > w.val) {
            w.val = 1 / budget;
            w.loc = ((static_cast<std::int64_t>(m) * count + n) * nj + j) * ni + i;
          }
        }, Location(worst));
    Real global = worst.val;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &global, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
    for (auto& value : step_limiter) value = std::numeric_limits<Real>::lowest();
    if (worst.val == global && global > 0) {
      std::int64_t index = worst.loc;
      const int i = index % ni;
      index /= ni;
      const int j = index % nj;
      index /= nj;
      const int n = index % count, m = index / count;
      const auto& size = pack->pmb->mb_size.h_view(m);
      const auto fields = map_fields;
      step_limiter[0] = size.x1min + (i - b.is + 0.5) * size.dx1;
      step_limiter[1] = size.x2min + (j - b.js + 0.5) * size.dx2;
      step_limiter[3] = (n % sectors + 0.5) * dp;
      for (int q = 0; q < 9; ++q) {
        Real value = 0;
        Kokkos::parallel_reduce("FV4 step limiter rates",
            Kokkos::RangePolicy<DevExeSpace>(0, 1),
            KOKKOS_LAMBDA(int, Real& out) {
              PhaseCell p{i, j, n / sectors, n % sectors};
              const Real h[4] = {sz(m).dx1, sz(m).dx2, dm, dp};
              if (q < 4) {
                const Real right = q == 2 && (p.band + 1) % hemisphere == 0
                                       ? 0
                                       : p.Shift(q, 1, sectors).Read(a[q], m, sectors);
                out = (fabs(right) + fabs(p.Read(a[q], m, sectors))) / h[q];
              } else if (q == 4) {
                out = sourceless ? 0 : fabs(p.Read(a[4], m, sectors));
              } else if (q == 5) {
                out = mapped ? table(m, p.band, 0, j, i) : start + (p.band + 0.5) * dm;
              } else if (q == 8) {
                out = mapped ? in_plane(m, p.sector, 0, j, i) : (p.sector + 0.5) * dp;
              } else {
                out = mapped ? fields(m, q - 6, j, i) : 0;
              }
            }, value);
        if (q == 5) step_limiter[2] = value;
        else if (q == 8) step_limiter[3] = value;
        else step_limiter[q < 5 ? 4 + q : 3 + q] = value;
      }
    }
  }
  if (!stage) return TaskStatus::complete;
  speed_cache_valid = fixed_metric;
  const Real euler_dt = pack->pmesh->dt / (ssp4 ? 6 : 1);
  const auto state = u;
  for (int d = 0; d < (source_free || sourceless ? 4 : 5); ++d) {
    auto out = d == 0   ? flux.x1f
               : d == 1 ? flux.x2f
               : d == 2 ? angular_mu
               : d == 3 ? angular_psi
                        : source;
    // All threads in this launch reconstruct the same phase-space direction.
    const auto speed = a[d];
    // Latitude products of the spatial fluxes and the source use the theta
    // cubic like the psi flux; mu faces use the theta quartic.
    const bool latitude_product = d == 3 || (theta && d < 2) || (theta_source && d == 4);
    const auto product_weights = d == 3   ? polar
                                 : d == 0 ? latitude_x1
                                 : d == 1 ? latitude_x2
                                          : lat_source;
    const auto face_weights = (theta_faces || weighted_flux) && d == 2 ? lat_faces
                                                                       : DvceArray3D<Real>();
    const auto radial_weights = weighted_flux && d == 0 ? radial_faces : DvceArray3D<Real>();
    const Real relax = cap_scale;
    const bool record_diag = (stage == driver->nexp_stages);
    const auto compute_flux = KOKKOS_LAMBDA(int m, int n, int j, int i, Real& cut_out,
                                            Real& all_out, Real& pole_out, Real& axis_out) {
      PhaseCell p{i, j, n / sectors, n % sectors};
      if ((d == 2 && p.band % hemisphere == 0) ||
          (d == 0 && i == b.is && sz(m).x1min == 0)) {
        out(m, n, 0, j, i) = 0;
        return;
      }
      if (d < 4 && p.Read(state, m, sectors) == 0 &&
          p.Shift(d, -1, sectors).Read(state, m, sectors) == 0) {
        out(m, n, 0, j, i) = 0;
        return;
      }
      PhaseFace face{d, m, hemisphere, sectors, state, speed, face_weights};
      if (mapped) face.jacobian = table;
      if (radial_weights.extent(0) > 0) {
        face.radial = radial_weights;
        face.origin = static_cast<int>(sz(m).x1min / sz(m).dx1 + 0.5) - b.is;
      }
      const int first =
          mapped ? static_cast<int>(table(m, map_slot::offset * bands + p.band, 0, j, i))
                 : rules(p.band).offset;
      Real value = latitude_product ? face.PolarFlux(p, first, product_weights)
                                    : face.Product(p);
      if (d < 4 || value < 0) {
        PhaseCell donor =
            (d < 4 && value > 0) ? p.Shift(d, -1, sectors) : p;
        Real width = d == 0   ? sz(m).dx1
                     : d == 1 ? sz(m).dx2
                     : d == 2 ? dm
                     : d == 3 ? dp
                              : 1;
        // Allocate one positive Euler budget across eight faces and the
        // sink. The small equal share also permits a transverse flux at a
        // velocity zero.
        Real norm = donor.Read(inv, m, sectors);
        Real share = norm == 0
                         ? 1. / 9
                         : (fabs(p.Read(speed, m, sectors)) * norm / width +
                            (d < 2 ? space_floor : .02)) /
                               normalization;
        // A small unspent fraction keeps the Euler mass positive after
        // rounding.
        // Subnormal donors cannot represent a fractional outflow budget.
        // Retain that mass until incoming flux restores normal precision.
        Real mass = donor.Read(state, m, sectors);
        if (multilevel && d < 2 &&
            (donor.i < b.is || donor.i > b.ie || donor.j < b.js ||
             donor.j > b.je)) {
          const int side = 2 * d + (donor.i > b.ie || donor.j > b.je);
          if (HasCoarserFace(neighbors, m, side, levels(m))) {
            // Even if the two subface fluxes have opposite signs, their
            // area-averaged outward part cannot exceed the parent's share.
            const int ci = (donor.i - b.is + 2 * b.cis) / 2;
            const int cj = (donor.j - b.js + 2 * b.cjs) / 2;
            mass = parent(m, n, 0, cj, ci);
            width *= 2;
            share = reflux_share;
          }
        }
        const Real cap = mass < 16 * std::numeric_limits<Real>::min()
                             ? 0
                             : relax * (0.99 * share * (width / euler_dt)) * mass;
        if (record_diag) {
          // Energy per unit time attempted and withheld, so that fast but
          // nearly empty bins do not dominate the diagnostic.
          all_out += fabs(value) / width;
          const Real held = fmax(0., fabs(value) - cap) / width;
          cut_out += held;
          // Where the cap acts: within three bands of the momentum pole, and
          // within unit coordinate radius of the symmetry axis.
          if (donor.band % hemisphere >= hemisphere - 3) pole_out += held;
          if (sz(m).x1min + (donor.i - b.is + 0.5) * sz(m).dx1 < 1) axis_out += held;
        }
        value = copysign(fmin(fabs(value), cap), value);
      }
      out(m, n, 0, j, i) = value;
    };
#ifdef KOKKOS_ENABLE_CUDA
    const PhasePolicy flux_policy(
        {0, 0, b.js, b.is},
        {blocks, count, b.je + (d == 1) + 1, b.ie + (d == 0) + 1}, {1, 1, 4, 32});
#else
    const Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>> flux_policy(
        {0, 0, b.js, b.is},
        {blocks, count, b.je + (d == 1) + 1, b.ie + (d == 0) + 1});
#endif
    if (record_diag) {
      Real clipped = 0, attempted = 0, at_pole = 0, at_axis = 0;
      Kokkos::parallel_reduce(
          "FV4 phase space flux", flux_policy,
          KOKKOS_LAMBDA(int m, int n, int j, int i, Real& cut, Real& all, Real& pole,
                        Real& axis) {
            compute_flux(m, n, j, i, cut, all, pole, axis);
          },
          clipped, attempted, at_pole, at_axis);
      flux_pole[d] = at_pole;
      flux_axis[d] = at_axis;
      flux_clipped[d] = clipped;
      flux_attempted[d] = attempted;
    } else {
      Kokkos::parallel_for(
          "FV4 phase space flux", flux_policy,
          KOKKOS_LAMBDA(int m, int n, int j, int i) {
            Real unused = 0;
            compute_flux(m, n, j, i, unused, unused, unused, unused);
          });
    }
  }
  ReflectEquatorialFlux();
  return TaskStatus::complete;
}
}  // namespace boltzmann
