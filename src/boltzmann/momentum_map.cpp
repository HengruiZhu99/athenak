// Tabulate, measure and store the adaptive latitude and sector maps
// (momentum_map.hpp).
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "boltzmann/boltzmann.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"

namespace boltzmann {
namespace {
// Four-point Gauss rule on [-1,1], by value so device kernels can hold it.
struct GaussRule {
  Real node[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563,
                  0.8611363115940526};
  Real weight[4] = {0.3478548451374539, 0.6521451548625461, 0.6521451548625461,
                    0.3478548451374539};
};
}  // namespace

void Boltzmann::BuildMap(Real time) {
  Real rate = 0, blend = 1;
  if (ramp_time > 0) {
    blend = Ramp((time - ramp_start) / ramp_time, rate);
    rate /= ramp_time;
  }
  map_clock = time;
  const bool moved = !map_valid || blend != map_blend || rate != map_rate;
  // On a prescribed metric an unchanged map keeps its table and the cached
  // characteristic fields. An evolving mesh retabulates every stage, except with the
  // angular-momentum state: the table does not depend on the metric, and keeping it
  // keeps the energy recovered from the state (its weight reads the table) as well.
  if (!moved && (fixed_metric || conserve_j)) return;
  if (moved) speed_cache_valid = false;
  map_blend = blend;
  map_rate = rate;
  map_valid = true;
  const bool warm = map_warm;
  map_warm = true;
  const auto sizes = pack->pmb->mb_size.d_view;
  const auto b = pack->pmesh->mb_indcs;
  const auto ctrl = control;
  const auto fields = map_fields;
  const auto table = map_table;
  const auto lat = lattice;
  const auto shape = map_shape;
  const auto sector_rule = sector_shape;
  const auto sector_points = sector_table;
  const int nj = table.extent_int(3), ni = table.extent_int(4), bands = nmu,
            hemisphere = nmu_half, last = pack->nmb_thispack - 1, sectors = npsi;
  const Real start = mu_min, h = dmu, hp = dpsi;
  // The angular-momentum state's weight factor |mu| / |xi| (its own table).
  const bool weighted = conserve_j;
  const auto ratio_table = weight_ratio;
  // The angular-momentum state's energy depends on the map through its weight; this
  // point is reached only when the map moved (or energy mode retabulates).
  InvalidateEnergyState(true);
  par_for(
      "latitude map parameters", DevExeSpace(), 0, last, 0, nj - 1, 0, ni - 1,
      KOKKOS_LAMBDA(int m, int j, int i) {
        const Real rho = sizes(m).x1min + (i - b.is + 0.5) * sizes(m).dx1;
        const Real z = sizes(m).x2min + (j - b.js + 0.5) * sizes(m).dx2;
        Real p1[2], g1[2][2], p0[2], g0[2][2];
        MapParameters(ctrl, lat, shape, 1, rho, z, p1, g1);
        if (blend < 1 || rate != 0) {
          MapParameters(ctrl, lat, shape, 0, rho, z, p0, g0);
        } else {
          for (int k = 0; k < 2; ++k) {
            p0[k] = p1[k];
            g0[k][0] = g1[k][0];
            g0[k][1] = g1[k][1];
          }
        }
        for (int k = 0; k < 2; ++k) {
          fields(m, k, j, i) = p0[k] + blend * (p1[k] - p0[k]);
          fields(m, 2 + k, j, i) = rate * (p1[k] - p0[k]);
          fields(m, 4 + k, j, i) = g0[k][0] + blend * (g1[k][0] - g0[k][0]);
          fields(m, 6 + k, j, i) = g0[k][1] + blend * (g1[k][1] - g0[k][1]);
        }
        // The sector parameter blends between the same two epochs.
        SectorParameters(ctrl, lat, sector_rule, 1, rho, z, p1, g1);
        if (blend < 1 || rate != 0) {
          SectorParameters(ctrl, lat, sector_rule, 0, rho, z, p0, g0);
        } else {
          for (int k = 0; k < 2; ++k) {
            p0[k] = p1[k];
            g0[k][0] = g1[k][0];
            g0[k][1] = g1[k][1];
          }
        }
        for (int k = 0; k < 2; ++k) {
          fields(m, 8 + k, j, i) = p0[k] + blend * (p1[k] - p0[k]);
          fields(m, 10 + k, j, i) = rate * (p1[k] - p0[k]);
          fields(m, 12 + k, j, i) = g0[k][0] + blend * (g1[k][0] - g0[k][0]);
          fields(m, 14 + k, j, i) = g0[k][1] + blend * (g1[k][1] - g0[k][1]);
        }
      });
  par_for(
      "sector map points", DevExeSpace(), 0, last, 0, sectors - 1, 0, nj - 1, 0, ni - 1,
      KOKKOS_LAMBDA(int m, int sector, int j, int i) {
        const GaussRule rule;
        using namespace sector_slot;  // NOLINT
        const SectorMap map{{fields(m, 8, j, i), fields(m, 9, j, i)}};
        auto at = [&](int slot) -> Real& {
          return sector_points(m, slot * sectors + sector, 0, j, i);
        };
        const Real lo = sector * hp;
        const SectorPoint e = map(lo);
        at(edge) = e.psi;
        at(edge_jac) = e.jac;
        at(edge_dt) = e.da[0] * fields(m, 10, j, i) + e.da[1] * fields(m, 11, j, i);
        at(edge_dr) = e.da[0] * fields(m, 12, j, i) + e.da[1] * fields(m, 13, j, i);
        at(edge_dz) = e.da[0] * fields(m, 14, j, i) + e.da[1] * fields(m, 15, j, i);
        at(centre) = map(lo + 0.5 * hp).psi;
        Real c = 0, sn = 0, c2 = 0, cs = 0;
        for (int q = 0; q < 4; ++q) {
          const Real psi = map(lo + 0.5 * hp * (1 + rule.node[q])).psi;
          const Real w = 0.5 * rule.weight[q], cosine = cos(psi), sine = sin(psi);
          c += w * cosine;
          sn += w * sine;
          c2 += w * cosine * cosine;
          cs += w * cosine * sine;
        }
        at(mean_c) = c;
        at(mean_s) = sn;
        at(mean_c2) = c2;
        at(mean_cs) = cs;
      });
  par_for(
      "latitude map points", DevExeSpace(), 0, last, 0, bands - 1, 0, nj - 1, 0, ni - 1,
      KOKKOS_LAMBDA(int m, int band, int j, int i) {
        const GaussRule rule;
        using namespace map_slot;  // NOLINT
        const MapNorm map(fields(m, 0, j, i), fields(m, 1, j, i), shape);
        const Real lo = start + band * h;
        auto at = [&](int slot) -> Real& { return table(m, slot * bands + band, 0, j, i); };
        // The table of the previous stage starts every solve beside its root.
        auto guess = [&](int slot) { return warm ? fabs(at(slot)) : -1.; };
        const MapPoint e = map(lo, guess(edge));
        at(edge) = e.mu;
        at(edge_jac) = e.jac;
        at(edge_dt) = e.dc * fields(m, 2, j, i) + e.dd * fields(m, 3, j, i);
        at(edge_dr) = e.dc * fields(m, 4, j, i) + e.dd * fields(m, 5, j, i);
        at(edge_dz) = e.dc * fields(m, 6, j, i) + e.dd * fields(m, 7, j, i);
        at(centre) = map(lo + 0.5 * h, guess(centre)).mu;
        Real s = 0, sm = 0, mean = 0, m2 = 0, ratio = 0;
        for (int q = 0; q < 4; ++q) {
          const Real xi = lo + 0.5 * h * (1 + rule.node[q]);
          const MapPoint n = map(xi, guess(node + q));
          at(node + q) = n.mu;
          at(node_jac + q) = n.jac;
          const Real sine = sqrt(fmax(0., 1 - n.mu * n.mu)), w = 0.5 * rule.weight[q];
          s += w * sine;
          sm += w * sine * n.mu;
          mean += w * n.mu;
          m2 += w * n.mu * n.mu;
          // The Gauss nodes never reach xi = 0, where |mu| / |xi| tends to dM/dxi.
          if (weighted) ratio += w * fabs(n.mu) / fabs(xi);
        }
        at(mean_s) = s;
        at(mean_sm) = sm;
        at(mean_m) = mean;
        at(mean_m2) = m2;
        if (weighted) ratio_table(m, band, 0, j, i) = ratio;
      });
  par_for(
      "latitude map rules", DevExeSpace(), 0, last, 0, bands - 1, 0, nj - 1, 0, ni - 1,
      KOKKOS_LAMBDA(int m, int band, int j, int i) {
        const GaussRule rule;
        using namespace map_slot;  // NOLINT
        auto at = [&](int slot, int k) -> Real& {
          return table(m, slot * bands + k, 0, j, i);
        };
        const int k = band % hemisphere;
        // The band above the last one of a hemisphere starts at mu = 0 or 1.
        const Real top = k + 1 < hemisphere ? at(edge, band + 1)
                                            : (start + (band + 1) * h > 0.5 ? 1 : 0);
        at(jacobian, band) = (top - at(edge, band)) / h;
        // Cubic in xi through the dmu means of four bands, as the fixed
        // colatitude rule, evaluated at this band's nodes.
        const int left = at(centre, band) < 0 ? 2 : 1;
        const int first = Kokkos::max(0, Kokkos::min(k - left, hemisphere - 4)) - k;
        at(offset, band) = first;
        Real matrix[4][8]{};
        for (int s = 0; s < 4; ++s) {
          Real norm = 0;
          for (int q = 0; q < 4; ++q) {
            const Real w = rule.weight[q] * at(node_jac + q, band + first + s);
            const Real x = first + s + 0.5 * rule.node[q];
            norm += w;
            Real power = 1;
            for (int l = 0; l < 4; ++l) {
              matrix[l][s] += w * power;
              power *= x;
            }
          }
          for (int l = 0; l < 4; ++l) matrix[l][s] /= norm;
        }
        Real total = 0;
        for (int q = 0; q < 4; ++q) {
          total += rule.weight[q] * at(node_jac + q, band);
          Real power = 1;
          for (int l = 0; l < 4; ++l) {
            matrix[l][4 + q] = power;
            power *= 0.5 * rule.node[q];
          }
        }
        for (int l = 0; l < 4; ++l) {
          int pivot = l;
          for (int r = l + 1; r < 4; ++r)
            if (fabs(matrix[r][l]) > fabs(matrix[pivot][l])) pivot = r;
          for (int c = 0; c < 8; ++c) {
            const Real swap = matrix[l][c];
            matrix[l][c] = matrix[pivot][c];
            matrix[pivot][c] = swap;
          }
          const Real scale = matrix[l][l];
          for (int c = l; c < 8; ++c) matrix[l][c] /= scale;
          for (int r = 0; r < 4; ++r)
            if (r != l) {
              const Real factor = matrix[r][l];
              for (int c = l; c < 8; ++c) matrix[r][c] -= factor * matrix[l][c];
            }
        }
        for (int q = 0; q < 4; ++q) {
          at(weight + q, band) = rule.weight[q] * at(node_jac + q, band) / total;
          for (int s = 0; s < 4; ++s) at(basis + 4 * q + s, band) = matrix[s][4 + q];
        }
      });
}

void Boltzmann::AdaptMap(Real time, Real duration) {
  const auto sizes = pack->pmb->mb_size.d_view;
  const auto b = pack->pmesh->mb_indcs;
  // Energy state: u, or the energy recovered from the angular-momentum state.
  const auto state = Energy();
  const auto table = map_table;
  const auto in_plane = sector_table;
  const auto lat = lattice;
  const int bands = nmu, sectors = npsi, g = kControlGhost, fields = kControlFields;
  const Real pole = map_shape.pole;
  const int nzc = lat.nz + 2 * g, nrc = lat.nr + 2 * g;
  DvceArray3D<Real> deposit("map deposit", fields, nzc, nrc);
  par_for(
      "latitude distribution", DevExeSpace(), 0, pack->nmb_thispack - 1, b.js, b.je, b.is,
      b.ie, KOKKOS_LAMBDA(int m, int j, int i) {
        Real sum[kControlFields]{};
        for (int band = 0; band < bands; ++band) {
          Real energy = 0;
          for (int s = 0; s < sectors; ++s) {
            const Real share = fmax(0., state(m, band * sectors + s, 0, j, i));
            energy += share;
            sum[3] += share * in_plane(m, sector_slot::mean_c * sectors + s, 0, j, i);
            sum[4] += share * in_plane(m, sector_slot::mean_s * sectors + s, 0, j, i);
          }
          const Real lat_g = MapLatitude(table(m, map_slot::centre * bands + band, 0, j, i), pole);
          sum[0] += energy;
          sum[1] += energy * lat_g;
          sum[2] += energy * lat_g * lat_g;
        }
        // A cell deposits on every control cell it overlaps, by shared area, so
        // cells coarser than the lattice leave no gaps.
        const Real r0 = sizes(m).x1min + (i - b.is) * sizes(m).dx1, r1 = r0 + sizes(m).dx1;
        const Real z0 = sizes(m).x2min + (j - b.js) * sizes(m).dx2, z1 = z0 + sizes(m).dx2;
        const int ia = Kokkos::max(0, static_cast<int>(r0 / lat.dr));
        const int ib = Kokkos::min(lat.nr - 1, static_cast<int>(r1 / lat.dr));
        const int ja = Kokkos::max(0, static_cast<int>((z0 - lat.z0) / lat.dz));
        const int jb = Kokkos::min(lat.nz - 1, static_cast<int>((z1 - lat.z0) / lat.dz));
        for (int jc = ja; jc <= jb; ++jc) {
          const Real lo = lat.z0 + jc * lat.dz;
          const Real height = fmin(z1, lo + lat.dz) - fmax(z0, lo);
          if (height <= 0) continue;
          for (int ic = ia; ic <= ib; ++ic) {
            const Real width = fmin(r1, (ic + 1) * lat.dr) - fmax(r0, ic * lat.dr);
            if (width <= 0) continue;
            for (int k = 0; k < fields; ++k)
              Kokkos::atomic_add(&deposit(k, jc + g, ic + g), width * height * sum[k]);
          }
        }
      });
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), deposit);
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, host.data(), static_cast<int>(host.size()), MPI_ATHENA_REAL,
                MPI_SUM, MPI_COMM_WORLD);
#endif
  // A weak base-grid prior fixes the map where no radiation lies.
  Real peak = 0;
  for (int j = g; j < g + lat.nz; ++j)
    for (int i = g; i < g + lat.nr; ++i) peak = std::max(peak, host(0, j, i));
  const Real prior = peak > 0 ? map_prior * peak : 1;
  const Real wide = 2 / map_shape.coverage;
  const bool mirror_z =
      pack->pmesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect;
  for (int j = g; j < g + lat.nz; ++j)
    for (int i = g; i < g + lat.nr; ++i) {
      host(0, j, i) += prior;
      host(1, j, i) += 0.5 * prior;
      host(2, j, i) += (0.25 + wide * wide) * prior;
    }
  for (int k = 0; k < fields; ++k) {
    // The radial direction (cos psi) is odd about the axis and the vertical
    // one (sin psi) odd about a reflecting plane; the rest is even.
    const Real across = k == 3 ? -1 : 1, below = k == 4 ? -1 : 1;
    for (int j = g; j < g + lat.nz; ++j)
      for (int a = 0; a < g; ++a) {
        host(k, j, g - 1 - a) = across * host(k, j, g + a);
        host(k, j, g + lat.nr + a) = host(k, j, g + lat.nr - 1);
      }
    for (int i = 0; i < nrc; ++i)
      for (int a = 0; a < g; ++a) {
        host(k, g - 1 - a, i) = mirror_z ? below * host(k, g + a, i) : host(k, g, i);
        host(k, g + lat.nz + a, i) = host(k, g + lat.nz - 1, i);
      }
  }
  auto current = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), control);
  for (int k = 0; k < fields; ++k)
    for (int j = 0; j < nzc; ++j)
      for (int i = 0; i < nrc; ++i) {
        current(k, j, i) = duration > 0 ? current(fields + k, j, i) : host(k, j, i);
        current(fields + k, j, i) = host(k, j, i);
      }
  Kokkos::deep_copy(control, current);
  control_host = current;
  ramp_start = time;
  ramp_time = duration;
  if (duration > 0) {
    // The new ramp starts from the state the table already holds.
    map_blend = 0;
    map_rate = 0;
  } else {
    map_valid = false;
  }
}

void Boltzmann::MapEdges(Real rho, Real z, std::vector<double>& mu) const {
  const auto& host = control_host;
  Real p1[2], p0[2], grad[2][2];
  MapParameters(host, lattice, map_shape, 1, rho, z, p1, grad);
  MapParameters(host, lattice, map_shape, 0, rho, z, p0, grad);
  const Real blend = ramp_time > 0 ? map_blend : 1;
  const MapNorm map(p0[0] + blend * (p1[0] - p0[0]), p0[1] + blend * (p1[1] - p0[1]),
                    map_shape);
  mu.resize(nmu + 1);
  for (int e = 0; e <= nmu; ++e) mu[e] = map(mu_min + e * dmu).mu;
}

void Boltzmann::SectorEdges(Real rho, Real z, std::vector<double>& psi) const {
  const auto& host = control_host;
  Real a1[2], a0[2], grad[2][2];
  SectorParameters(host, lattice, sector_shape, 1, rho, z, a1, grad);
  SectorParameters(host, lattice, sector_shape, 0, rho, z, a0, grad);
  const Real blend = ramp_time > 0 ? map_blend : 1;
  const SectorMap map{{a0[0] + blend * (a1[0] - a0[0]), a0[1] + blend * (a1[1] - a0[1])}};
  psi.resize(npsi + 1);
  for (int e = 0; e < npsi; ++e) psi[e] = map(e * dpsi).psi;
  psi[npsi] = psi[0] + 2 * M_PI;
}

void Boltzmann::StoreMap(ParameterInput* pin) const {
  if (!adaptive) return;
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), control);
  std::ostringstream out;
  out.precision(17);
  for (size_t n = 0; n < host.size(); ++n) out << (n ? "," : "") << host.data()[n];
  // A block of its own: the parameter dump pads every value of a block to its longest.
  pin->SetString("boltzmann_restart_map", "map_control", out.str());
  std::ostringstream ramp;
  ramp.precision(17);
  ramp << ramp_start << "," << ramp_time;
  pin->SetString("boltzmann_restart", "map_ramp", ramp.str());
  pin->SetInteger("boltzmann_restart", "map_nodes", static_cast<int>(host.size()));
}

void Boltzmann::LoadMap(ParameterInput* pin) {
  if (!adaptive) return;
  auto host = Kokkos::create_mirror_view(Kokkos::HostSpace(), control);
  // Restart files written before the record had its own block keep it in boltzmann_restart.
  const std::string home = pin->DoesParameterExist("boltzmann_restart_map", "map_control")
                               ? "boltzmann_restart_map" : "boltzmann_restart";
  if (!pin->DoesParameterExist(home, "map_control") ||
      pin->GetInteger("boltzmann_restart", "map_nodes") != static_cast<int>(host.size()))
    throw std::runtime_error("restart lacks a matching Boltzmann latitude map");
  auto parse = [](const std::string& text, Real* values, size_t count) {
    std::istringstream in(text);
    std::string item;
    for (size_t n = 0; n < count; ++n) {
      if (!std::getline(in, item, ',')) throw std::runtime_error("short latitude map record");
      values[n] = std::stod(item);
    }
  };
  parse(pin->GetString(home, "map_control"), host.data(), host.size());
  Real ramp[2];
  parse(pin->GetString("boltzmann_restart", "map_ramp"), ramp, 2);
  Kokkos::deep_copy(control, host);
  control_host = host;
  ramp_start = ramp[0];
  ramp_time = ramp[1];
  map_valid = false;
}
}  // namespace boltzmann
