// Energy recovered from the angular-momentum state (boltzmann/conserved =
// angular_momentum); the pointwise pieces and the design are in angular_momentum.hpp.
#include <cmath>

#include "boltzmann/angular_momentum.hpp"
#include "boltzmann/boltzmann.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"

namespace boltzmann {
void Boltzmann::RefreshMetricEpoch() {
  // The weight depends on the metric. An evolving metric changes only through
  // Z4c::Z4cToADM, which counts its calls (adm_epoch); without Z4c every call is stale.
  if (fixed_metric) return;
  const auto* z4c = pack->pz4c;
  if (z4c == nullptr || z4c->adm_epoch != metric_epoch) {
    InvalidateEnergyState(true);
    metric_epoch = z4c == nullptr ? -1 : z4c->adm_epoch;
  }
}

void Boltzmann::EnsureEnergyState() {
  if (!conserve_j || energy_pinned) return;
  RefreshMetricEpoch();
  if (energy_fresh) return;
  FormEnergyState();
  energy_fresh = true;
}

void Boltzmann::EnsureSmoothWeight() {
  if (!conserve_j) return;
  RefreshMetricEpoch();
  if (!weight_fresh) FormSmoothWeight();
}

// Low-order energy for the occupancy threshold of the step bound: u / <w> with
// <w> = <rho> <xi_h> <w_hat>, second order where the weight is smooth and positive (inside
// every band, off the axis face). The fourth-order energy is the wrong input there: its
// radial inversion is one-sided at the axis and bounded only in latitude, so radiation
// passing a few cells off the axis rings into the axis cell, whose psi rate ~ 1 / rho
// then sets the step although no photon of that angular momentum can be there. u / <w>
// is a ratio of non-negative cell means and does not ring. Written to weighted_scratch
// (free outside FormEnergyState) on the interior and one ghost layer.
//
// u / <w> approximates the energy-state ordinate e = rho sqrt(gamma) I, which the energy
// state compares by default. With occupancy = content the threshold compares rho e
// instead, in either state: rho u / <w> here, rho u in the energy state (its own scratch
// array); the extra rho discounts the cells next to the axis.
const DvceArray5D<Real>& Boltzmann::FormOccupancy() {
  const auto b = pack->pmesh->mb_indcs;
  const auto sizes = pack->pmb->mb_size.d_view;
  const auto state = u;
  const bool content = occupancy_content;
  if (!conserve_j) {
    if (occupancy_scratch.size() != u.size())
      occupancy_scratch = DvceArray5D<Real>("boltzmann_occupancy", u.extent(0), u.extent(1),
                                            u.extent(2), u.extent(3), u.extent(4));
    const auto out = occupancy_scratch;
    par_for(
        "energy content occupancy", DevExeSpace(), 0, pack->nmb_thispack - 1, 0, nang - 1,
        b.js - 1, b.je + 1, b.is - 1, b.ie + 1, KOKKOS_LAMBDA(int m, int n, int j, int i) {
          const Real rho = fabs(sizes(m).x1min + (i - b.is + 0.5) * sizes(m).dx1);
          out(m, n, 0, j, i) = rho * state(m, n, 0, j, i);
        });
    return occupancy_scratch;
  }
  EnsureSmoothWeight();
  const auto what = smooth_weight;
  const auto out = weighted_scratch;
  const int sectors = npsi, hemisphere = nmu_half;
  const Real start = mu_min, dxi = dmu;
  par_for(
      "angular momentum occupancy", DevExeSpace(), 0, pack->nmb_thispack - 1, 0, nang - 1,
      b.js - 1, b.je + 1, b.is - 1, b.ie + 1, KOKKOS_LAMBDA(int m, int n, int j, int i) {
        const int band = n / sectors;
        const int kh = angular_momentum::FromEquator(band, hemisphere, start);
        const Real rho = fabs(sizes(m).x1min + (i - b.is + 0.5) * sizes(m).dx1);
        // <w> / rho: the energy content rho e = u / (<w> / rho).
        const Real weight = what(m, band, 0, j, i) * (content ? 1 : rho) * (kh + 0.5) * dxi;
        out(m, n, 0, j, i) = weight > 0 && rho > 0 ? state(m, n, 0, j, i) / weight : 0;
      });
  return weighted_scratch;
}

// Cell mean of the smooth weight factor per band: the point value
// <|mu| / |xi|>_xi sqrt(g_yy) at the cell centre, converted to the (rho, z) mean.
// It changes only with the map, the metric or the mesh (weight_fresh).
void Boltzmann::FormSmoothWeight() {
  const auto b = pack->pmesh->mb_indcs;
  const auto adm = pack->padm->adm;
  const auto what = smooth_weight;
  const bool mapped = adaptive;
  const auto ratio_table = weight_ratio;
  const int ni = u.extent_int(4);
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto cut = excision;
  const auto sz = pack->pmb->mb_size.d_view;
  par_for(
      "angular momentum smooth weight", DevExeSpace(), 0, pack->nmb_thispack - 1, 0, nmu - 1,
      b.js - 2, b.je + 2, 0, ni - 1, KOKKOS_LAMBDA(int m, int band, int j, int i) {
        // The weight is even across the axis. Its axis ghost columns read the mirrored
        // interior points, so the ghost weight equals the mirrored interior weight bit for
        // bit (the cell-centred metric is fourth order only down to is - 3, and the second
        // difference of column is - 3 would read is - 4), and the step-1 quotient of a
        // ghost column is that of the mirrored sector, as the symmetric axis
        // reconstruction assumes.
        const bool axis = flags(m, BoundaryFace::inner_x1) == BoundaryFlag::axis;
        auto point = [&](int jj, int column) {
          const int ii = axis && column < b.is ? 2 * b.is - 1 - column : column;
          const Real ratio = mapped ? ratio_table(m, band, 0, jj, ii) : 1;
          // Photon excision region: the flat frame's sqrt(g_yy) = 1.
          if (cut.Inside(sz(m).x1min + (ii - b.is + 0.5) * sz(m).dx1,
                         sz(m).x2min + (jj - b.js + 0.5) * sz(m).dx2)) return ratio;
          return ratio * sqrt(adm.g_dd(m, 2, 2, 0, jj, ii));
        };
        // The outermost ghost column uses the second difference one cell inward.
        const int ic = i < 1 ? 1 : (i > ni - 2 ? ni - 2 : i);
        const Real centre = point(j, i);
        const Real radial2 = point(j, ic - 1) - 2 * point(j, ic) + point(j, ic + 1);
        const Real axial2 = point(j - 1, i) - 2 * centre + point(j + 1, i);
        what(m, band, 0, j, i) = centre + (radial2 + axial2) / 24;
      });
  weight_fresh = true;
}

void Boltzmann::InvalidateEnergyState(bool weight) {
  energy_fresh = false;
  if (weight) weight_fresh = false;
}

void Boltzmann::PinEnergyState() {
  energy_pinned = true;
  energy_fresh = false;
}

void Boltzmann::FormEnergyState() {
  namespace am = angular_momentum;
  const auto b = pack->pmesh->mb_indcs;
  const auto sizes = pack->pmb->mb_size.d_view;
  const auto flags = pack->pmb->mb_bcs.d_view;
  const auto state = u;
  const auto what = smooth_weight;
  const auto weighted = weighted_scratch;
  const auto energy = energy_state;
  const auto radial = radial_inverse;
  const auto banded = band_inverse;
  const int sectors = npsi, hemisphere = nmu_half, last = pack->nmb_thispack - 1;
  const int ni = u.extent_int(4), nj = u.extent_int(3);
  const int indices = radial_inverse.extent_int(0);
  const Real start = mu_min, dxi = dmu;
  // Data ranges. Outflow ghosts hold vacuum, not the continuation of the radiation, so
  // stencils stay inside the mesh there; elsewhere ghosts are neighbour, axis or mirror
  // data. Step 1 runs on the radial range the step-2 stencils of the interior and the
  // first ghost layer read.
#define BOLTZMANN_OUTFLOW(m, face) (flags(m, BoundaryFace::face) == BoundaryFlag::outflow)

  if (!weight_fresh) FormSmoothWeight();

  // Step 1: P = <rho xi_h e>, the fourth-order quotient by the smooth factor.
  par_for(
      "angular momentum smooth quotient", DevExeSpace(), 0, last, 0, nang - 1, b.js - 1,
      b.je + 1, b.is - 3, b.ie + 3, KOKKOS_LAMBDA(int m, int n, int j, int i) {
        const int rho_hi = BOLTZMANN_OUTFLOW(m, outer_x1) ? b.ie : ni - 1;
        const int z_lo = BOLTZMANN_OUTFLOW(m, inner_x2) ? b.js : 0;
        const int z_hi = BOLTZMANN_OUTFLOW(m, outer_x2) ? b.je : nj - 1;
        if (i > rho_hi || j < z_lo || j > z_hi) return;
        const int band = n / sectors, sector = n % sectors, k = band % hemisphere;
        auto W = [&](int bb, int jj, int ii) { return what(m, bb, 0, jj, ii); };
        auto P0 = [&](int bb, int jj, int ii) {
          return state(m, bb * sectors + sector, 0, jj, ii) / W(bb, jj, ii);
        };
        const bool rho_end = i + 1 > rho_hi, z_low = j - 1 < z_lo, z_high = j + 1 > z_hi;
        // Latitude differences stay inside the hemisphere.
        const bool pole_low = k == 0, pole_high = k == hemisphere - 1;
        const Real dw[3] = {
            am::EndAwareDifference([&](int o) { return W(band, j, i + o); }, false, rho_end),
            am::EndAwareDifference([&](int o) { return W(band, j + o, i); }, z_low, z_high),
            am::EndAwareDifference([&](int o) { return W(band + o, j, i); }, pole_low,
                                   pole_high)};
        const Real dp[3] = {
            am::EndAwareDifference([&](int o) { return P0(band, j, i + o); }, false, rho_end),
            am::EndAwareDifference([&](int o) { return P0(band, j + o, i); }, z_low, z_high),
            am::EndAwareDifference([&](int o) { return P0(band + o, j, i); }, pole_low,
                                   pole_high)};
        weighted(m, n, 0, j, i) = am::SmoothQuotient(state(m, n, 0, j, i), W(band, j, i), dw, dp);
      });

  // Step 2: weighted quartic inversions in rho and in xi, then the bounded limiter in xi
  // (bound clip, then positivity clamp). The tally of both goes to a device View (no
  // host synchronization).
  const Real two_pi_domega = 2 * M_PI * dmu * dpsi;
  Kokkos::parallel_reduce(
      "angular momentum energy",
      Kokkos::MDRangePolicy<DevExeSpace,
                            Kokkos::Rank<4, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
          {0, 0, b.js - 1, b.is - 1}, {last + 1, nang, b.je + 2, b.ie + 2}
#ifdef KOKKOS_ENABLE_CUDA
          , {1, 1, 4, 32}
#endif
          ),
      KOKKOS_LAMBDA(int m, int n, int j, int i, am::LimiterTally& tally) {
        const bool axis = flags(m, BoundaryFace::inner_x1) == BoundaryFlag::axis;
        if (axis && i < b.is) return;  // continued from the interior below
        if ((i > b.ie && BOLTZMANN_OUTFLOW(m, outer_x1)) ||
            (j < b.js && BOLTZMANN_OUTFLOW(m, inner_x2)) ||
            (j > b.je && BOLTZMANN_OUTFLOW(m, outer_x2))) {
          energy(m, n, 0, j, i) = 0;  // vacuum, as the state's outflow ghosts
          return;
        }
        const auto& size = sizes(m);
        const int global = static_cast<int>(size.x1min / size.dx1 + 0.5) + i - b.is;
        const int rho_hi = BOLTZMANN_OUTFLOW(m, outer_x1) ? b.ie : b.ie + 3;
        // On axis blocks the stencil of the cells next to the axis is centred across it on
        // the step-1 quotients of the axis ghost columns (signed positions).
        const int first = am::RadialStencilStart(i, global, axis ? b.is - 2 : b.is - 3, rho_hi,
                                                 axis);
        const int offset = i - first;
        if (global < 0 || global >= indices || offset < 0 || offset > 4)
          Kokkos::abort("angular-momentum converter: radial stencil outside its table");
        const int band = n / sectors, sector = n % sectors;
        const int kh = am::FromEquator(band, hemisphere, start);
        Real cr[5], cb[5];
        for (int r = 0; r < 5; ++r) {
          cr[r] = radial(global, offset, r);
          cb[r] = banded(kh, r);
        }
        auto quotient = [&](int p, int ii) {
          return weighted(m, am::BandFromEquator(band, p, hemisphere, start) * sectors + sector,
                          0, j, ii);
        };
        Real high, bounded;
        const Real v = am::RecoverEnergy(quotient, cr, first, cb, kh, hemisphere, size.dx1, dxi,
                                         high, bounded);
        energy(m, n, 0, j, i) = v;
        if (v != high && i >= b.is && i <= b.ie && j >= b.js && j <= b.je) {
          // Photon energy as RingHistory integrates it: 2 pi dOmega dx1 dx2 sum_n v (v, like
          // the energy-state u, already carries rho sqrt(gamma)).
          const Real scale = two_pi_domega * size.dx1 * size.dx2;
          if (bounded != high) {
            tally.clip_cells += 1;
            tally.clip_energy += scale * (bounded - high);
          }
          if (v != bounded) {
            tally.pos_cells += 1;
            tally.pos_energy += scale * (v - bounded);
          }
        }
      },
      Kokkos::Sum<am::LimiterTally, DevMemSpace>(limiter_tally));

  // Axis ghost column: the even continuation that Ghosts() applies to u (same band,
  // psi -> pi - psi), so every consumer sees the energy state's convention.
  par_for(
      "angular momentum energy axis", DevExeSpace(), 0, last, 0, nang - 1, b.js - 1, b.je + 1,
      KOKKOS_LAMBDA(int m, int n, int j) {
        if (flags(m, BoundaryFace::inner_x1) != BoundaryFlag::axis) return;
        const int other =
            n / sectors * sectors + (sectors + sectors / 2 - 1 - n % sectors) % sectors;
        energy(m, n, 0, j, b.is - 1) = energy(m, other, 0, j, b.is);
      });
#undef BOLTZMANN_OUTFLOW
}
}  // namespace boltzmann
