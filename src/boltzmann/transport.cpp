#include <limits>
#include "boltzmann/angular_momentum.hpp"
#include "boltzmann/boltzmann.hpp"
#include "boltzmann/reconstruction.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"

namespace boltzmann {

void Boltzmann::ReflectEquatorialFlux() {
  if (pack->pmesh->mesh_bcs[BoundaryFace::inner_x2] != BoundaryFlag::reflect) return;
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto b = pack->pmesh->mb_indcs;
  const auto face = flux.x2f;
  const int sectors = npsi;
  par_for("paired equatorial flux", DevExeSpace(), 0, pack->nmb_thispack - 1,
          0, nmu - 1, 0, sectors / 2 - 1, b.is, b.ie,
          KOKKOS_LAMBDA(int m, int band, int sector, int i) {
            if (flags(m, BoundaryFace::inner_x2) != BoundaryFlag::reflect) return;
            auto &a = face(m, band * sectors + sector, 0, b.js, i);
            auto &bflux = face(m, EquatorialPartner(band * sectors + sector, sectors), 0, b.js, i);
            // Equal and opposite, with no increase in either limited donor flux.
            const Real paired = (a > 0 && bflux < 0) ? fmin(a, -bflux) :
                                (a < 0 && bflux > 0) ? fmax(a, -bflux) : 0;
            a = paired;
            bflux = -paired;
          });
}

TaskStatus Boltzmann::Fluxes(Driver* driver, int stage) {
  if (transport_order == 4) return FluxesFourth(driver, stage);
  const auto sz = pack->pmb->mb_size.d_view;
  const auto b = pack->pmesh->mb_indcs;
  const auto native = pack->pz4c->adm;
  const auto g = geometry;
  const auto faces = face_geometry;
  const auto state = u, angular1 = angular_mu, angular2 = angular_psi, q = source;
  const int hemisphere = nmu_half, sectors = npsi, count = nang, blocks = pack->nmb_thispack;
  const Real dm = dmu, dp = dpsi, start = mu_min;
  const auto cut = excision;
  for (int d = 0; d < 2; ++d) {
    const int di = d == 0, dj = d == 1;
    const auto face = d == 0 ? flux.x1f : flux.x2f;
    par_for(
        "boltzmann spatial flux", DevExeSpace(), 0, blocks - 1, b.js, b.je + dj, b.is,
        b.ie + di, KOKKOS_LAMBDA(int m, int j, int i) {
          const bool axis = di && i == b.is && sz(m).x1min == 0;
          Real metric[3][3];
          for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) {
              metric[a][c] = 0.5 * (native.g_dd(m, a, c, 0, j, i) +
                                    native.g_dd(m, a, c, 0, j + di, i + dj));
            }
          const bool flat = cut.Inside(sz(m).x1min + (i - b.is + 0.5 * dj) * sz(m).dx1,
                                       sz(m).x2min + (j - b.js + 0.5 * di) * sz(m).dx2);
          Frame frame{};
          frame.Set(metric, flat);
          const Real alpha = flat ? 1 :
              0.5 * (native.alpha(m, 0, j, i) + native.alpha(m, 0, j + di, i + dj));
          const Real beta = flat ? 0 :
              0.5 * (native.beta_u(m, d, 0, j, i) + native.beta_u(m, d, 0, j + di, i + dj));
          auto& f = faces(m, d, j, i);
          f.minus_shift = axis ? 0 : -beta;
          for (int a = 0; a < 3; ++a) f.triad[a] = axis ? 0 : alpha * frame.inverse[a][d];
          f.killing_norm = (sz(m).x1min + (i - b.is + 0.5 * dj) * sz(m).dx1) * frame.co[2][2];
        });
    par_for(
        "boltzmann spatial transport", DevExeSpace(), 0, blocks - 1, 0, count - 1, b.js,
        b.je + dj, b.is, b.ie + di, KOKKOS_LAMBDA(int m, int n, int j, int i) {
          Real mu = start + (n / sectors + 0.5) * dm, psi = (n % sectors + 0.5) * dp;
          Real mer = sqrt(1 - mu * mu), dir[3] = {mer * cos(psi), mer * sin(psi), mu};
          Real speed = faces(m, d, j, i).Speed(dir);
          int k = speed >= 0 ? i - di : i, l = speed >= 0 ? j - dj : j;
          face(m, n, 0, j, i) =
              speed * FaceState(state(m, n, 0, l - dj, k - di), state(m, n, 0, l, k),
                                state(m, n, 0, l + dj, k + di), speed >= 0 ? 1 : -1);
        });
  }
  // Each angular face is stored once. Periodic wrapping merely changes its index.
  Real max_rate = 0;
  Kokkos::parallel_reduce(
      "boltzmann angular flux and CFL",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>({0, 0, b.js, b.is},
                                                          {blocks, count, b.je + 1, b.ie + 1}),
      KOKKOS_LAMBDA(int m, int n, int j, int i, Real& maxval) {
        int band = n / sectors, sector = n % sectors;
        Real mu = start + (band + 0.5) * dm, psi = (sector + 0.5) * dp;
        const Geometry& cell = g(m, j, i);
        Rates center = Characteristics(cell, mu, psi);
        Real vmu = 0;
        if (band % hemisphere != 0) {
          vmu = Characteristics(cell, start + band * dm, psi).mu;
        }
        Real vpsi = Characteristics(cell, mu, sector * dp).psi;
        angular1(m, n, 0, j, i) = vmu == 0 ? 0
                                           : AngularFlux(state, m, j, i, band, sector,
                                                         hemisphere, sectors, true, vmu);
        angular2(m, n, 0, j, i) =
            AngularFlux(state, m, j, i, band, sector, hemisphere, sectors, false, vpsi);
        q(m, n, 0, j, i) = center.redshift * state(m, n, 0, j, i);
        // An outgoing PLM face state is at most twice its donor mean.
        // Sum the outgoing rates on this cell's four pairs of faces.
        Real mer = sqrt(1 - mu * mu), dir[3] = {mer * cos(psi), mer * sin(psi), mu};
        Real next_mu = (band + 1) % hemisphere == 0
                           ? 0
                           : Characteristics(cell, start + (band + 1) * dm, psi).mu;
        Real next_psi = Characteristics(cell, mu, ((sector + 1) % sectors) * dp).psi;
        Real out = (fmax(0., faces(m, 0, j, i + 1).Speed(dir)) +
                    fmax(0., -faces(m, 0, j, i).Speed(dir))) /
                       sz(m).dx1 +
                   (fmax(0., faces(m, 1, j + 1, i).Speed(dir)) +
                    fmax(0., -faces(m, 1, j, i).Speed(dir))) /
                       sz(m).dx2 +
                   (fmax(0., next_mu) + fmax(0., -vmu)) / dm +
                   (fmax(0., next_psi) + fmax(0., -vpsi)) / dp;
        Real rate = 2 * out + fmax(0., -center.redshift);
        maxval = fmax(maxval, rate);
      },
      Kokkos::Max<Real>(max_rate));
  dtnew = 1 / fmax(max_rate, std::numeric_limits<Real>::min());
  ReflectEquatorialFlux();
  return TaskStatus::complete;
}

TaskStatus Boltzmann::Update(Driver* driver, int stage) {
  // The state changes below; its energy is recovered again when next read.
  InvalidateEnergyState();
  const auto sz = pack->pmb->mb_size.d_view;
  const auto b = pack->pmesh->mb_indcs;
  const auto state = u, old = accumulator, fx = flux.x1f, fz = flux.x2f;
  const auto fm = angular_mu, fp = angular_psi, q = source;
  const int bands = nmu, sectors = npsi, count = nang, blocks = pack->nmb_thispack;
  const Real dm = dmu, dp = dpsi;
  const Real dt = pack->pmesh->dt * driver->beta[stage - 1];
  const Real g0 = driver->gam0[stage - 1], g1 = driver->gam1[stage - 1];
  // Photon excision: cells inside the mask hold nothing at any stage, and what the
  // update would deposit there is accumulated like the boundary outflow.
  const auto cut = excision;
  const bool excise = cut.nsurface > 0;
  const bool signed_state = conserve_j;
  const int half = nmu_half;
  const Real first_mu = mu_min;
  const Real cell_angle = 2 * M_PI * dm * dp *
      (pack->pmesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect ? 2 : 1);
  using CellPolicy = Kokkos::MDRangePolicy<DevExeSpace,
      Kokkos::Rank<4, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
  if (stage == 1 && excise) {
    // Cells that entered the mask since the last step give up their content.
    Real removed = 0;
    Kokkos::parallel_reduce(
        "boltzmann excise new cells",
        CellPolicy({0, 0, b.js, b.is}, {blocks, count, b.je + 1, b.ie + 1}
#ifdef KOKKOS_ENABLE_CUDA
                   , {1, 1, 4, 32}
#endif
                   ),
        KOKKOS_LAMBDA(int m, int n, int j, int i, Real& sum) {
          const auto& s = sz(m);
          if (!cut.Inside(s.x1min + (i - b.is + 0.5) * s.dx1,
                          s.x2min + (j - b.js + 0.5) * s.dx2)) return;
          if (signed_state)
            sum += angular_momentum::BandSign(n / sectors, half, first_mu) *
                   state(m, n, 0, j, i) * s.dx1 * s.dx2;
          state(m, n, 0, j, i) = 0;
        }, removed);
    excised_j += cell_angle * removed;
  }
  if (stage == 1) {
    excised_old = excised_j;
    Kokkos::deep_copy(DevExeSpace(), old, state);
    budget_old[0] = escaped;
    budget_old[1] = escaped_j;
    budget_old[2] = work;
  }
  const Real accumulate = driver->delta[stage - 1];
  if (driver->integrator == "ssprk104" && stage == 6) {
    budget_old[0] += accumulate * escaped;
    budget_old[1] += accumulate * escaped_j;
    budget_old[2] += accumulate * work;
    excised_old += accumulate * excised_j;
    par_for(
        "boltzmann saved SSP stage", DevExeSpace(), 0, blocks - 1, 0, count - 1, b.js, b.je,
        b.is, b.ie, KOKKOS_LAMBDA(int m, int n, int j, int i) {
          old(m, n, 0, j, i) += accumulate * state(m, n, 0, j, i);
        });
  }
  auto flags = pack->pmb->mb_bcs.d_view;
  const auto faces = face_geometry;
  const Real start = mu_min;
  const bool mapped = adaptive;
  const auto table = map_table;
  const Real copies = pack->pmesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect ? 2 : 1;
  // Angular-momentum state: no source; the escaped angular momentum is the outflow of
  // the state signed by the band's hemisphere (never the mapped mu), so the signed state
  // sum plus it is constant to rounding. The escaped energy divides each outflow by the
  // weight |mu| |xi| at the band centre and the face (second order).
  const bool exact_j = conserve_j;
  const int hemisphere = nmu_half;
  // Accumulate the three scalar diagnostics in one pass over the same RK state.
  // The rightmost cell index is contiguous in the radiation and flux views.
  Real energy_flux = 0, angular_flux = 0, source_work = 0;
  if (exact_j) {
    // In K mode source_work is identically zero; only outer outflow faces contribute.
    const auto hflags = pack->pmb->mb_bcs.h_view;
    bool any_outflow = false;
    for (int m = 0; m < blocks; ++m) {
      if (hflags(m, BoundaryFace::outer_x1) == BoundaryFlag::outflow ||
          hflags(m, BoundaryFace::outer_x2) == BoundaryFlag::outflow ||
          hflags(m, BoundaryFace::inner_x2) == BoundaryFlag::outflow) {
        any_outflow = true;
        break;
      }
    }
    if (any_outflow) {
      const int nx1 = b.ie - b.is + 1, nx2 = b.je - b.js + 1;
      const int perim = nx2 + 2 * nx1;  // outer_x1 strip, outer_x2 strip, inner_x2 strip
      using PerimPolicy = Kokkos::MDRangePolicy<
          DevExeSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
      Kokkos::parallel_reduce(
          "boltzmann integrated outflow fluxes",
          PerimPolicy({0, 0, 0}, {blocks, count, perim}
#ifdef KOKKOS_ENABLE_CUDA
                      , {1, 4, 32}
#endif
                      ),
          KOKKOS_LAMBDA(int m, int n, int idx, Real& energy, Real& angular) {
            const auto& s = sz(m);
            const int band = n / sectors;
            const Real sign = angular_momentum::BandSign(band, hemisphere, start);
            if (idx < nx2) {
              if (flags(m, BoundaryFace::outer_x1) != BoundaryFlag::outflow) return;
              const int j = b.js + idx, i = b.ie;
              const Real fr = fx(m, n, 0, j, i + 1);
              if (fr == 0) return;
              const Real mu = mapped ? table(m, band, 0, j, i) : start + (band + 0.5) * dm;
              angular += sign * fr * s.dx2;
              energy += (fr / (fabs(mu) * faces(m, 0, j, i + 1).killing_norm)) * s.dx2;
            } else if (idx < nx2 + nx1) {
              if (flags(m, BoundaryFace::outer_x2) != BoundaryFlag::outflow) return;
              const int i = b.is + (idx - nx2), j = b.je;
              const Real ft = fz(m, n, 0, j + 1, i);
              if (ft == 0) return;
              const Real mu = mapped ? table(m, band, 0, j, i) : start + (band + 0.5) * dm;
              angular += sign * ft * s.dx1;
              energy += (ft / (fabs(mu) * faces(m, 1, j + 1, i).killing_norm)) * s.dx1;
            } else {
              if (flags(m, BoundaryFace::inner_x2) != BoundaryFlag::outflow) return;
              const int i = b.is + (idx - nx2 - nx1), j = b.js;
              const Real fb = fz(m, n, 0, j, i);
              if (fb == 0) return;
              const Real mu = mapped ? table(m, band, 0, j, i) : start + (band + 0.5) * dm;
              angular -= sign * fb * s.dx1;
              energy -= (fb / (fabs(mu) * faces(m, 1, j, i).killing_norm)) * s.dx1;
            }
          },
          Kokkos::Sum<Real>(energy_flux), Kokkos::Sum<Real>(angular_flux));
    }
  } else {
    Kokkos::parallel_reduce(
        "boltzmann integrated sources and fluxes",
        CellPolicy({0, 0, b.js, b.is}, {blocks, count, b.je + 1, b.ie + 1}, {1, 1, 4, 32}),
        KOKKOS_LAMBDA(int m, int n, int j, int i, Real& energy, Real& angular, Real& src) {
          const auto& s = sz(m);
          src += q(m, n, 0, j, i) * s.dx1 * s.dx2;
          Real fr = 0, ft = 0, fb = 0;
          if (i == b.ie && flags(m, BoundaryFace::outer_x1) == BoundaryFlag::outflow)
            fr = fx(m, n, 0, j, i + 1);
          if (j == b.je && flags(m, BoundaryFace::outer_x2) == BoundaryFlag::outflow)
            ft = fz(m, n, 0, j + 1, i);
          if (j == b.js && flags(m, BoundaryFace::inner_x2) == BoundaryFlag::outflow)
            fb = fz(m, n, 0, j, i);
          const Real mu = mapped ? table(m, n / sectors, 0, j, i)
                                 : start + (n / sectors + 0.5) * dm;
          energy += fr * s.dx2 + (ft - fb) * s.dx1;
          if (fr != 0) fr *= mu * faces(m, 0, j, i + 1).killing_norm;
          if (ft != 0) ft *= mu * faces(m, 1, j + 1, i).killing_norm;
          if (fb != 0) fb *= mu * faces(m, 1, j, i).killing_norm;
          angular += fr * s.dx2 + (ft - fb) * s.dx1;
        }, Kokkos::Sum<Real>(energy_flux), Kokkos::Sum<Real>(angular_flux),
           Kokkos::Sum<Real>(source_work));
  }
  const Real solid_angle = 2 * M_PI * dm * dp;
  escaped = g0 * escaped + g1 * budget_old[0] + dt * (copies * energy_flux * solid_angle);
  escaped_j = g0 * escaped_j + g1 * budget_old[1] + dt * (copies * angular_flux * solid_angle);
  work = g0 * work + g1 * budget_old[2] + dt * (copies * source_work * solid_angle);
  if (excise) {
    Real deposit = 0;
    Kokkos::parallel_reduce(
        "boltzmann excised deposit",
        CellPolicy({0, 0, b.js, b.is}, {blocks, count, b.je + 1, b.ie + 1}
#ifdef KOKKOS_ENABLE_CUDA
                   , {1, 1, 4, 32}
#endif
                   ),
        KOKKOS_LAMBDA(int m, int n, int j, int i, Real& sum) {
          const auto& s = sz(m);
          if (!signed_state || !cut.Inside(s.x1min + (i - b.is + 0.5) * s.dx1,
                                           s.x2min + (j - b.js + 0.5) * s.dx2)) return;
          int band = n / sectors, sector = n % sectors;
          Real mu_right = band + 1 == bands ? 0 : fm(m, n + sectors, 0, j, i);
          Real psi_right = fp(m, band * sectors + (sector + 1) % sectors, 0, j, i);
          const Real rhs = -(fx(m, n, 0, j, i + 1) - fx(m, n, 0, j, i)) / s.dx1 -
                           (fz(m, n, 0, j + 1, i) - fz(m, n, 0, j, i)) / s.dx2 -
                           (mu_right - fm(m, n, 0, j, i)) / dm -
                           (psi_right - fp(m, n, 0, j, i)) / dp;
          sum += angular_momentum::BandSign(n / sectors, half, first_mu) * rhs * s.dx1 * s.dx2;
        }, deposit);
    excised_j = g0 * excised_j + g1 * excised_old + dt * cell_angle * deposit;
  }
  par_for(
      "boltzmann conservative update", DevExeSpace(), 0, blocks - 1, 0, count - 1, b.js, b.je,
      b.is, b.ie, KOKKOS_LAMBDA(int m, int n, int j, int i) {
        if (excise && cut.Inside(sz(m).x1min + (i - b.is + 0.5) * sz(m).dx1,
                                 sz(m).x2min + (j - b.js + 0.5) * sz(m).dx2)) {
          state(m, n, 0, j, i) = 0;
          return;
        }
        int band = n / sectors, sector = n % sectors;
        Real mu_right = band + 1 == bands ? 0 : fm(m, n + sectors, 0, j, i);
        Real psi_right = fp(m, band * sectors + (sector + 1) % sectors, 0, j, i);
        Real rhs = (exact_j ? 0 : q(m, n, 0, j, i)) -
                   (fx(m, n, 0, j, i + 1) - fx(m, n, 0, j, i)) / sz(m).dx1 -
                   (fz(m, n, 0, j + 1, i) - fz(m, n, 0, j, i)) / sz(m).dx2 -
                   (mu_right - fm(m, n, 0, j, i)) / dm - (psi_right - fp(m, n, 0, j, i)) / dp;
        state(m, n, 0, j, i) = g0 * state(m, n, 0, j, i) + g1 * old(m, n, 0, j, i) + dt * rhs;
      });
  return TaskStatus::complete;
}
}  // namespace boltzmann
