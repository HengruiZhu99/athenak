// Axisymmetric finite-ordinate transport of collisionless massless particles.
#include <algorithm>
#include <climits>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "boltzmann/angular_momentum.hpp"
#include "boltzmann/boltzmann.hpp"
#include "boltzmann/moments.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "z4c/chi_truncation_sensor.hpp"
#include "z4c/horizon_mask.hpp"
#include "z4c/tmunu.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_vertex_topology.hpp"

namespace boltzmann {
Boltzmann::Boltzmann(MeshBlockPack* pp, ParameterInput* pin)
    : pack(pp),
      npsi(pin->GetOrAddInteger("boltzmann", "npsi", 16)),
      nmu_half(pin->GetOrAddInteger("boltzmann", "nmu_half", 4)),
      transport_order(pin->GetOrAddInteger("boltzmann", "transport_order", 2)),
      source_order(pin->GetOrAddInteger(
          "boltzmann", "source_order",
          pp->pmesh->restart_origin ? 2 : transport_order)),
      flux("boltzmann_flux", 1, 1, 1, 1, 1) {
  const auto sign = pin->GetOrAddString("boltzmann", "sign", "prograde");
  if (sign != "prograde" && sign != "retrograde" && sign != "both")
    throw std::invalid_argument("boltzmann/sign must be prograde, retrograde, or both");
  if (npsi < 4 || npsi % 2 || nmu_half < 1 || nmu_half > INT_MAX / npsi / 2)
    throw std::invalid_argument("invalid boltzmann angular grid (npsi must be even)");
  for (int f = 1; f <= 3; ++f) {
    auto bc = pp->pmesh->mesh_bcs[f];
    if (f == BoundaryFace::inner_x2 && bc == BoundaryFlag::reflect &&
        pp->pmesh->mesh_size.x2min == 0 &&
        pp->pmesh->mesh_bcs[BoundaryFace::inner_x1] == BoundaryFlag::axis &&
        pp->pmesh->mb_indcs.nx2 >= (pp->pmesh->multilevel ? 2 : 1) * pp->pmesh->mb_indcs.ng) continue;
    if (bc != BoundaryFlag::outflow && !(f >= 2 && bc == BoundaryFlag::periodic))
      throw std::invalid_argument(
          "Boltzmann transport requires open boundaries, periodic z, or inner_x2 "
          "reflection at z=0 with an axis and enough axial cells to mirror each ghost layer");
  }
  const auto rk = pin->GetOrAddString("time", "integrator", "rk2");
  if (rk != "rk1" && rk != "rk2" && rk != "rk3" && rk != "ssprk104")
    throw std::invalid_argument(
        "positive Boltzmann transport requires SSP rk1, rk2, rk3 or ssprk104");
  backreaction = pin->GetOrAddBoolean("boltzmann", "backreaction", true);
  fixed_metric = pin->GetOrAddBoolean("boltzmann", "fixed_metric", false);
  if (fixed_metric && backreaction)
    throw std::invalid_argument("a prescribed metric requires boltzmann/backreaction=false");
  source_fallback = pin->GetOrAddBoolean("boltzmann", "source_fallback", true);
  moment_order = pin->GetOrAddInteger("boltzmann", "moment_order", 2);
  if (moment_order != 2 && moment_order != 4)
    throw std::invalid_argument("boltzmann/moment_order must be 2 or 4");
  timestep_floor = pin->GetOrAddReal("boltzmann", "timestep_floor", 0.);
  step_diagnostic = pin->GetOrAddBoolean("boltzmann", "step_diagnostic", false);
  cap_scale = pin->GetOrAddReal("boltzmann", "cap_scale", 1.);
  const auto latitude = pin->GetOrAddString("boltzmann", "latitude", "mu");
  if (latitude != "mu" && latitude != "theta" && latitude != "adaptive")
    throw std::invalid_argument("boltzmann/latitude must be mu, theta or adaptive");
  theta_latitude = latitude == "theta";
  adaptive = latitude == "adaptive";
  if (adaptive && (transport_order != 4 || moment_order != 4 || rk != "ssprk104"))
    throw std::invalid_argument(
        "boltzmann/latitude=adaptive needs transport_order=4, moment_order=4 and ssprk104");
  latitude_parts = pin->GetOrAddInteger("boltzmann", "latitude_parts", theta_latitude ? 15 : 0);
  if (latitude_parts < 0 || latitude_parts > 15 || (latitude_parts && !theta_latitude))
    throw std::invalid_argument("boltzmann/latitude_parts must be a 4-bit mask with latitude=theta");
  if (theta_latitude && (transport_order != 4 || moment_order != 4))
    throw std::invalid_argument(
        "boltzmann/latitude=theta needs transport_order=4 and moment_order=4");
  // Read without adding the default, so energy-mode parameter dumps (output headers,
  // restart files) stay those of a build without the option.
  const std::string conserved = pin->DoesParameterExist("boltzmann", "conserved")
                                    ? pin->GetString("boltzmann", "conserved")
                                    : "energy";
  if (conserved != "energy" && conserved != "angular_momentum")
    throw std::invalid_argument("boltzmann/conserved must be energy or angular_momentum");
  conserve_j = conserved == "angular_momentum";
  if (conserve_j) {
    const auto& mesh = pp->pmesh->mesh_size;
    if (transport_order != 4 || theta_latitude)
      throw std::invalid_argument(
          "boltzmann/conserved=angular_momentum needs transport_order=4 and latitude=mu "
          "or adaptive");
    if (mesh.x1min != 0 || pp->pmesh->mesh_bcs[BoundaryFace::inner_x1] != BoundaryFlag::axis)
      throw std::invalid_argument(
          "boltzmann/conserved=angular_momentum needs an axis inner_x1 boundary at x1min=0");
    if (nmu_half < 5 || pp->pmesh->mesh_indcs.nx1 < 5)
      throw std::invalid_argument(
          "boltzmann/conserved=angular_momentum needs nmu_half >= 5 and five root cells in x1");
    // The energy every consumer reads is recovered from u; it is accurate only when beams
    // are resolved in latitude (docs/design/boltzmann_angular_momentum_state.md, 2.6).
    if (nmu_half < 12 && global_variable::my_rank == 0)
      std::cout << "### WARNING: boltzmann/conserved=angular_momentum with nmu_half = " << nmu_half
                << " < 12: the photon energy recovered for the moments, coupling, map and "
                   "refinement can be off by tens of percent for beams narrower than a few bands"
                << std::endl;
  }
  // Read without adding the default (energy-mode parameter dumps stay unchanged).
  const std::string occupancy = pin->DoesParameterExist("boltzmann", "occupancy")
                                    ? pin->GetString("boltzmann", "occupancy")
                                    : "intensity";
  if (occupancy != "intensity" && occupancy != "content")
    throw std::invalid_argument("boltzmann/occupancy must be intensity or content");
  occupancy_content = occupancy == "content";
  if (!(timestep_floor >= 0 && timestep_floor < 1))
    throw std::invalid_argument("boltzmann/timestep_floor must lie in [0,1)");
  if (timestep_floor > 0 && transport_order != 4)
    throw std::invalid_argument(
        "boltzmann/timestep_floor relies on the FV4 donor caps (transport_order=4)");
  nmu = nmu_half * (sign == "both" ? 2 : 1);
  mu_min = sign == "prograde" ? 0 : -1;
  nang = nmu * npsi;
  dmu = 1. / nmu_half;
  dpsi = 2 * M_PI / npsi;
  auto& b = pp->pmesh->mb_indcs;
  int cap = std::max(pp->nmb_thispack, pp->pmesh->nmb_maxperrank);
  int nj = b.nx2 + 2 * b.ng, ni = b.nx1 + 2 * b.ng;
  if (transport_order != 2 && transport_order != 4)
    throw std::invalid_argument("boltzmann/transport_order must be 2 or 4");
  if (source_order != 2 && source_order != 4)
    throw std::invalid_argument("boltzmann/source_order must be 2 or 4");
  if (backreaction && source_order == 4) {
    source_moments =
        DvceArray5D<Real>("spatial source means", cap, 10, 1, nj, ni);
    radial_source_weights =
        DvceArray2D<SourceStencil>("radial source weights", cap, ni + 1);
  }
  if (transport_order == 4) {
    if (b.ng < 4 || nmu_half < 5 || npsi < 6)
      throw std::invalid_argument("FV4 needs four ghosts, five cosine bins and six sectors");
    if (pp->pmesh->multilevel && (b.cnx1 < 4 || b.cnx2 < 4))
      throw std::invalid_argument("FV4 refinement needs at least eight cells per block direction");
    for (auto& a : speeds)
      a = DvceArray5D<Real>("boltzmann characteristic", cap, nang, 1, nj, ni);
    // The angular-momentum state has no redshift source.
    if (conserve_j) speeds[4] = DvceArray5D<Real>("boltzmann characteristic", 1, 1, 1, 1, 1);
    polar_rules = DvceArray1D<PolarQuadrature>("colatitude integration", nmu);
    auto rules = Kokkos::create_mirror_view(polar_rules);
    for (int k = 0; k < nmu; ++k) rules(k) = MakePolarQuadrature(k, nmu_half, mu_min, dmu);
    Kokkos::deep_copy(polar_rules, rules);
    for (auto& a : polar_flux_weights)
      a = DvceArray5D<Real>("polar flux coefficient", cap, nang, 1, nj, ni);
    inverse_budget = DvceArray5D<Real>("boltzmann donor budget", cap, nang, 1, nj, ni);
    if (theta_latitude) {
      for (auto* set : {&latitude_x1, &latitude_x2, &latitude_source})
        for (auto& a : *set)
          a = DvceArray5D<Real>("latitude product coefficient", cap, nang, 1, nj, ni);
      // Mu faces at the lower edge of each band, for both upwind stencils. The
      // starts repeat PhaseFace::Reconstruct, sliding inside the hemisphere.
      latitude_faces = DvceArray3D<Real>("theta face weights", nmu, 2, 5);
      auto faces = Kokkos::create_mirror_view(latitude_faces);
      for (int band = 0; band < nmu; ++band) {
        const int k = band % nmu_half;
        for (int side = 0; side < 2; ++side) {
          const int first = std::max(-k, std::min(side ? -2 : -3, nmu_half - k - 5));
          const auto face = MakeLatitudeFace(band, first, mu_min, dmu);
          for (int s = 0; s < 5; ++s) faces(band, side, s) = face.w[s];
        }
      }
      Kokkos::deep_copy(latitude_faces, faces);
    }
  }
  u = DvceArray5D<Real>("boltzmann_u", cap, nang, 1, nj, ni);
  accumulator = DvceArray5D<Real>("boltzmann_u1", cap, nang, 1, nj, ni);
  moments = DvceArray5D<Real>("boltzmann_moments", cap, 10, 1, nj, ni);
  angular_mu = DvceArray5D<Real>("boltzmann_mu_flux", cap, nang, 1, nj, ni);
  angular_psi = DvceArray5D<Real>("boltzmann_psi_flux", cap, nang, 1, nj, ni);
  // Zero and never written in the angular-momentum state.
  source = conserve_j ? DvceArray5D<Real>("boltzmann_redshift", 1, 1, 1, 1, 1)
                      : DvceArray5D<Real>("boltzmann_redshift", cap, nang, 1, nj, ni);
  if (conserve_j) {
    namespace am = angular_momentum;
    energy_state = DvceArray5D<Real>("boltzmann_energy", cap, nang, 1, nj, ni);
    limiter_tally =
        Kokkos::View<angular_momentum::LimiterTally, DevMemSpace>("boltzmann limiter tally");
    weighted_scratch = DvceArray5D<Real>("boltzmann_weighted_energy", cap, nang, 1, nj, ni);
    smooth_weight = DvceArray5D<Real>("boltzmann_smooth_weight", cap, nmu, 1, nj, ni);
    // Weighted inversions: by global radial index (cell centre at (index + 1/2) h on
    // every level) and offset of the cell in its stencil, and by band position. Stencils
    // may start up to two cells across the axis (signed positions, the axis ghosts).
    auto* mesh = pp->pmesh;
    const int levels = std::max(0, mesh->max_level - mesh->root_level);
    const int indices = (mesh->mesh_indcs.nx1 << levels) + 1;
    radial_inverse = DvceArray3D<Real>("boltzmann radial weighted inverse", indices, 5, 5);
    auto radial = Kokkos::create_mirror_view(radial_inverse);
    Kokkos::deep_copy(radial, 0.);
    for (int index = 0; index < indices; ++index)
      for (int o = 0; o < 5 && o <= index + 2; ++o) {
        Real c[5];
        if (!am::WeightedInverse(index, index - o, c))
          throw std::runtime_error("singular radial weighted inversion");
        for (int r = 0; r < 5; ++r) radial(index, o, r) = c[r];
      }
    Kokkos::deep_copy(radial_inverse, radial);
    band_inverse = DvceArray2D<Real>("boltzmann band weighted inverse", nmu_half, 5);
    auto band = Kokkos::create_mirror_view(band_inverse);
    for (int kh = 0; kh < nmu_half; ++kh) {
      Real c[5];
      if (!am::WeightedInverse(kh, am::BandStencilStart(kh, nmu_half), c))
        throw std::runtime_error("singular band weighted inversion");
      for (int r = 0; r < 5; ++r) band(kh, r) = c[r];
    }
    Kokkos::deep_copy(band_inverse, band);
    // Weighted flux reconstruction: the face value of k = t q with q the quartic fitted to
    // the weighted means of the upwind five-cell stencil, t = rho (signed across the axis,
    // the axis ghosts) and t = xi_h (inside the hemisphere).
    const std::string reconstruction =
        pin->DoesParameterExist("boltzmann", "flux_reconstruction")
            ? pin->GetString("boltzmann", "flux_reconstruction")
            : "weighted";
    if (reconstruction != "plain" && reconstruction != "weighted")
      throw std::invalid_argument("boltzmann/flux_reconstruction must be plain or weighted");
    weighted_reconstruction = reconstruction == "weighted";
    if (weighted_reconstruction) {
      radial_face_weights = DvceArray3D<Real>("boltzmann radial face weights", indices, 2, 5);
      auto faces = Kokkos::create_mirror_view(radial_face_weights);
      Kokkos::deep_copy(faces, 0.);
      for (int face = 1; face < indices; ++face)
        for (int side = 0; side < 2; ++side) {
          Real c[5];
          if (!am::WeightedFace(face, face - 3 + side, c))
            throw std::runtime_error("singular radial weighted face reconstruction");
          for (int r = 0; r < 5; ++r) faces(face, side, r) = c[r];
        }
      Kokkos::deep_copy(radial_face_weights, faces);
      latitude_faces = DvceArray3D<Real>("boltzmann latitude face weights", nmu, 2, 5);
      auto lat = Kokkos::create_mirror_view(latitude_faces);
      Kokkos::deep_copy(lat, 0.);
      for (int b = 0; b < nmu; ++b) {
        const int k = b % nmu_half;
        if (k == 0) continue;  // mu = 0 or a pole: no flux
        const bool reversed = mu_min < 0 && b < nmu_half;  // xi_h decreases with the band
        for (int side = 0; side < 2; ++side) {
          // The transport stencil: bands k + start .. k + start + 4 of the hemisphere.
          const int start = std::max(-k, std::min(side - 3, nmu_half - k - 5));
          Real c[5];
          const bool regular = reversed
              ? am::WeightedFace(nmu_half - k, nmu_half - 1 - (k + start + 4), c)
              : am::WeightedFace(k, k + start, c);
          if (!regular)
            throw std::runtime_error("singular latitude weighted face reconstruction");
          for (int r = 0; r < 5; ++r) lat(b, side, r) = c[reversed ? 4 - r : r];
        }
      }
      Kokkos::deep_copy(latitude_faces, lat);
    }
  }
  face_geometry = DvceArray4D<FaceGeometry>("boltzmann_face_geometry", cap, 2, nj, ni);
  geometry = DvceArray3D<Geometry>("boltzmann_geometry", cap, nj, ni);
  Kokkos::realloc(flux.x1f, cap, nang, 1, nj, ni);
  Kokkos::realloc(flux.x2f, cap, nang, 1, nj, ni);
  if (pp->pmesh->multilevel) {
    coarse = DvceArray5D<Real>("boltzmann_coarse", cap, nang, 1, b.cnx2 + 2 * b.ng,
                               b.cnx1 + 2 * b.ng);
  }
  boundary = new MeshBoundaryValuesCC(pp, pin, false,
                                      transport_order == 4 && pp->pmesh->multilevel);
  boundary->InitializeBuffers(nang);
  refine_energy = pin->GetOrAddReal("boltzmann", "refine_energy", 0.);
  if (refine_energy > 0) {
    refine_deepest = pin->GetInteger("mesh_refinement", "num_levels") - 1;
    refine_alone = !pin->DoesParameterExist("z4c_amr", "method");
    refine_level = pin->GetOrAddInteger("boltzmann", "refine_level", refine_deepest);
    refine_energy_deep = pin->GetOrAddReal("boltzmann", "refine_energy_deep", refine_energy);
    refine_floor_level = pin->GetOrAddInteger("boltzmann", "refine_floor_level", 0);
    refine_floor_radius = pin->GetOrAddReal("boltzmann", "refine_floor_radius", 0.);
    if (refine_level > refine_deepest || refine_floor_level > refine_deepest ||
        refine_energy_deep < refine_energy)
      throw std::invalid_argument("invalid radiation refinement levels or thresholds");
  }
  // Read only when present, so decks without it keep their parameter dump.
  if (pin->DoesParameterExist("boltzmann", "refine_error"))
    refine_error = pin->GetReal("boltzmann", "refine_error");
  if (pin->DoesParameterExist("z4c_amr", "horizon_mask_scale"))
    refine_horizon_scale = pin->GetReal("z4c_amr", "horizon_mask_scale");
  if (pin->DoesParameterExist("boltzmann", "excise_horizon_scale"))
    excise_scale = pin->GetReal("boltzmann", "excise_horizon_scale");
  if (pin->DoesParameterExist("boltzmann", "excise_test_radius"))
    excise_test_radius = pin->GetReal("boltzmann", "excise_test_radius");
  history_centroid = pin->DoesParameterExist("boltzmann", "history_centroid") &&
                     pin->GetBoolean("boltzmann", "history_centroid");
  if (refine_error > 0) {
    const int deepest = pin->GetInteger("mesh_refinement", "num_levels") - 1;
    refine_alone = !pin->DoesParameterExist("z4c_amr", "method");
    refine_error_level = pin->GetOrAddInteger("boltzmann", "refine_error_level", deepest);
    refine_error_length = pin->GetOrAddReal("boltzmann", "refine_error_length", 1.);
    refine_error_floor = pin->GetOrAddReal("boltzmann", "refine_error_floor", 0.01);
    refine_axis_uniform = pin->GetOrAddBoolean("boltzmann", "refine_axis_uniform", true);
    refine_axis_floor =
        pin->GetOrAddReal("boltzmann", "refine_axis_floor", refine_error_floor);
    refine_report = pin->GetOrAddBoolean("boltzmann", "refine_report", false);
    const int current = pin->GetInteger("mesh", "nx1");
    const int reference =
        pin->GetOrAddInteger("boltzmann", "refine_error_reference_nx1", current);
    // A smooth fourth-order error grows by 16 on coarsening: release a block only if its
    // parent would stay below the threshold with the same margin (as chi_truncation).
    refine_error_release = z4c::ChiErrorDerefineFactor(
        pin->GetOrAddReal("boltzmann", "refine_error_derefine_factor", 0.25),
        pin->GetOrAddReal("boltzmann", "refine_error_parent_derefine_factor", 0.25));
    if (reference <= 0 || refine_error_level > deepest || refine_error_level < 0 ||
        !(refine_error_length > 0) || !(refine_error_release > 0) ||
        !(refine_error_release < 1) || !(refine_error_floor >= 0) ||
        !(refine_axis_floor >= 0) || transport_order != 4 || b.nx1 < 7 || b.nx2 < 7)
      throw std::invalid_argument("invalid photon truncation refinement parameters");
    refine_error =
        z4c::ResolutionScaledChiErrorThreshold(refine_error, reference, current);
  }
  if (adaptive) {
    const auto& mesh = pp->pmesh->mesh_size;
    const Real root = (mesh.x1max - mesh.x1min) / pp->pmesh->mesh_indcs.nx1;
    const Real spacing = pin->GetOrAddReal("boltzmann", "map_spacing", b.nx1 * root);
    map_shape.concentration = pin->GetOrAddReal("boltzmann", "map_concentration", 0.8);
    map_shape.edge = pin->GetOrAddReal("boltzmann", "map_edge", 0.5);
    map_shape.coverage = pin->GetOrAddReal("boltzmann", "map_coverage", 3.);
    map_shape.floor = pin->GetOrAddReal("boltzmann", "map_floor", 0.03);
    map_shape.pole = pin->GetOrAddReal("boltzmann", "map_pole", 0.1);
    map_shape.taper = pin->GetOrAddReal("boltzmann", "map_taper", 0.25);
    map_prior = pin->GetOrAddReal("boltzmann", "map_prior", 1e-6);
    adapt_interval = pin->GetOrAddInteger("boltzmann", "map_interval", 32);
    const auto longitude = pin->GetOrAddString("boltzmann", "longitude", "uniform");
    if (longitude != "uniform" && longitude != "adaptive")
      throw std::invalid_argument("boltzmann/longitude must be uniform or adaptive");
    sector_shape.coverage =
        longitude == "adaptive" ? pin->GetOrAddReal("boltzmann", "sector_coverage", 3.) : 0;
    sector_shape.floor = pin->GetOrAddReal("boltzmann", "sector_floor", 0.05);
    sector_shape.taper = pin->GetOrAddReal("boltzmann", "sector_taper", 0.5);
    if (!(sector_shape.coverage >= 0 && sector_shape.floor > 0 && sector_shape.taper >= 0))
      throw std::invalid_argument("invalid adaptive sector map");
    map_lag = pin->GetOrAddReal("boltzmann", "map_lag", 0.5);
    if (mesh.x1min != 0 || !(spacing > 0) ||
        !(map_shape.concentration >= 0 && map_shape.concentration < 1) ||
        !(map_shape.edge > 0 && map_shape.coverage > 0 && map_shape.floor > 0) ||
        !(map_shape.pole > 0) ||
        !(map_prior > 0) || !(map_lag > 0) || adapt_interval < 0)
      throw std::invalid_argument(
          "invalid adaptive latitude map (needs an axis at x1min=0)");
    lattice.nr = std::max(1, static_cast<int>(std::lround(mesh.x1max / spacing)));
    lattice.dr = mesh.x1max / lattice.nr;
    lattice.nz = std::max(1, static_cast<int>(std::lround((mesh.x2max - mesh.x2min) / spacing)));
    lattice.dz = (mesh.x2max - mesh.x2min) / lattice.nz;
    lattice.z0 = mesh.x2min;
    lattice.reflect = pp->pmesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect;
    control = DvceArray3D<Real>("momentum map control", 2 * kControlFields,
                                lattice.nz + 2 * kControlGhost, lattice.nr + 2 * kControlGhost);
    // Until radiation is measured the prior alone gives the base grid.
    auto prior = Kokkos::create_mirror_view(control);
    const Real wide = 2 / map_shape.coverage;
    const Real first[kControlFields] = {1, 0.5, 0.25 + wide * wide, 0, 0};
    for (int k = 0; k < 2 * kControlFields; ++k)
      for (int j = 0; j < prior.extent_int(1); ++j)
        for (int i = 0; i < prior.extent_int(2); ++i) prior(k, j, i) = first[k % kControlFields];
    Kokkos::deep_copy(control, prior);
    control_host = HostArray3D<Real>("momentum map control host", 2 * kControlFields,
                                     prior.extent(1), prior.extent(2));
    Kokkos::deep_copy(control_host, prior);
    map_table = DvceArray5D<Real>("latitude map table", cap, map_slot::count * nmu, 1, nj, ni);
    // xi mean of |mu| / |xi| per band, the angular-momentum weight's smooth factor.
    if (conserve_j) weight_ratio = DvceArray5D<Real>("latitude weight ratio", cap, nmu, 1, nj, ni);
    sector_table =
        DvceArray5D<Real>("sector map table", cap, sector_slot::count * npsi, 1, nj, ni);
    // Latitude (c, D) then sector (a_r, a_i): values, time rates, d/drho, d/dz.
    map_fields = DvceArray4D<Real>("momentum map fields", cap, 16, nj, ni);
  }
  weights = DvceArray2D<Real>("boltzmann_weights", nang, 10);
  auto w = Kokkos::create_mirror_view(weights);
  // Integrate the directional stress of a constant intensity exactly over each bin.
  const auto circle = [](Real x) { return 0.5 * (x * sqrt(fmax(0., 1 - x * x)) + asin(x)); };
  for (int n = 0; n < nang; ++n) {
    Real lo = mu_min + (n / npsi) * dmu, hi = fmin(1., lo + dmu);
    Real a = (n % npsi) * dpsi, bphi = a + dpsi;
    Real mu = (lo + hi) / 2, mu2 = (lo * lo + lo * hi + hi * hi) / 3;
    Real s = (circle(hi) - circle(lo)) / dmu;
    Real smu = (pow(fmax(0., 1 - lo * lo), 1.5) - pow(fmax(0., 1 - hi * hi), 1.5)) / (3 * dmu);
    Real c = (sin(bphi) - sin(a)) / dpsi, sn = (cos(a) - cos(bphi)) / dpsi;
    Real c2 = 0.5 + (sin(2 * bphi) - sin(2 * a)) / (4 * dpsi);
    w(n, 0) = (1 - mu2) * c2;
    w(n, 1) = (1 - mu2) * (cos(2 * a) - cos(2 * bphi)) / (4 * dpsi);
    w(n, 2) = smu * c;
    w(n, 3) = (1 - mu2) * (1 - c2);
    w(n, 4) = smu * sn;
    w(n, 5) = mu2;
    w(n, 6) = 1;
    w(n, 7) = s * c;
    w(n, 8) = s * sn;
    w(n, 9) = mu;
  }
  Kokkos::deep_copy(weights, w);
  if (moment_order == 4) {
    if (nmu_half < 3) throw std::invalid_argument("moment_order=4 needs three cosine bins");
    // Undivided half-differences of the bin-mean weights in mu and psi. Paired
    // with the same differences of the intensity they give the in-bin covariance
    // (h^2/12) f' w' that the product of bin means omits.
    weight_slopes = DvceArray3D<Real>("boltzmann weight slopes", nang, 2, 10);
    auto d = Kokkos::create_mirror_view(weight_slopes);
    for (int n = 0; n < nang; ++n) {
      const int band = n / npsi, sector = n % npsi, k = band % nmu_half;
      const int base = (band - k) * npsi + sector;
      for (int l = 0; l < 10; ++l) {
        auto at = [&](int q) { return w(base + q * npsi, l); };
        d(n, 0, l) = k == 0 ? 0.5 * (-3 * at(0) + 4 * at(1) - at(2))
                     : k == nmu_half - 1
                           ? 0.5 * (3 * at(k) - 4 * at(k - 1) + at(k - 2))
                           : 0.5 * (at(k + 1) - at(k - 1));
        d(n, 1, l) = 0.5 * (w(band * npsi + (sector + 1) % npsi, l) -
                            w(band * npsi + (sector + npsi - 1) % npsi, l));
      }
    }
    Kokkos::deep_copy(weight_slopes, d);
  }
  if (theta_latitude) {
    // Each stress weight is a band function A(mu) times a sector mean B. Its
    // band-mean product with the intensity integrates A against the theta cubic
    // of the four neighbouring band means at the polar Gauss nodes.
    latitude_moments = DvceArray3D<Real>("theta stress weights", nang, 10, 4);
    auto lat = Kokkos::create_mirror_view(latitude_moments);
    for (int n = 0; n < nang; ++n) {
      const auto rule = MakePolarQuadrature(n / npsi, nmu_half, mu_min, dmu);
      const Real a = (n % npsi) * dpsi, bphi = a + dpsi;
      const Real c = (sin(bphi) - sin(a)) / dpsi, sn = (cos(a) - cos(bphi)) / dpsi;
      const Real c2 = 0.5 + (sin(2 * bphi) - sin(2 * a)) / (4 * dpsi);
      const Real cs = (cos(2 * a) - cos(2 * bphi)) / (4 * dpsi);
      const Real sector[10] = {c2, cs, c, 1 - c2, sn, 1, 1, c, sn, 1};
      for (int l = 0; l < 10; ++l)
        for (int s = 0; s < 4; ++s) {
          Real sum = 0;
          for (int q = 0; q < 4; ++q) {
            const Real mu = rule.mu[q], sq = sqrt(fmax(0., 1 - mu * mu));
            const Real band[10] = {sq * sq, sq * sq, mu * sq, sq * sq, mu * sq,
                                   mu * mu, 1,       sq,      sq,      mu};
            sum += rule.weight[q] * rule.basis[q][s] * band[l];
          }
          lat(n, l, s) = sector[l] * sum;
        }
    }
    Kokkos::deep_copy(latitude_moments, lat);
  }
}

Boltzmann::~Boltzmann() { delete boundary; }

TaskStatus Boltzmann::GeometryAndStress(Driver* driver, int stage) {
  if (adaptive) {
    // Time of the state entering each SSPRK(10,4) stage; stage zero and the
    // accepted state after the tenth stage sit on step boundaries.
    constexpr Real fraction[11] = {0, 0, 1. / 6, 1. / 3, 0.5, 2. / 3, 1. / 3, 0.5, 2. / 3,
                                   5. / 6, 1};
    BuildMap(pack->pmesh->time + (stage > 0 ? fraction[stage] * pack->pmesh->dt : 0));
  }
  // The excision mask follows the accepted horizon at step boundaries only.
  if (excise_scale > 0 && stage <= 1 && !accepting_stress) {
    const auto &now = pack->z4c_restart_state.fastflow;
    if (now.converged && now.center_count > 0) {
      kept_surface = {static_cast<double>(now.center_count), now.center_z0, now.center_z1};
      kept_surface.insert(kept_surface.end(), now.coefficients.begin(),
                          now.coefficients.end());
    }
    excision = ExcisionMask();
  }
  if (fixed_metric && speed_cache_valid && stage > 0 && stage < driver->nexp_stages)
    return TaskStatus::complete;
  // The energy the moments read, recovered only if u, its ghosts, the map or the metric
  // changed since the last recovery (EnsureEnergyState). Without back-reaction the
  // moments of the run-task stages feed nothing (outputs, history and refinement read
  // the accepted ones, and Synchronize calls stage 0), so they keep the last recovered
  // energy, on a prescribed or an evolving metric.
  if (backreaction || stage == 0 || accepting_stress) EnsureEnergyState();
  const auto adm = pack->padm->adm;
  const auto b = pack->pmesh->mb_indcs;
  const auto sizes = pack->pmb->mb_size.d_view;
  const auto geo = geometry;
  const auto stress = moments;
  const auto state = Energy();
  const auto w = weights;
  const auto source_means = source_moments;
  const bool project = backreaction && source_order == 4;
  const int count = nang, last = pack->nmb_thispack - 1;
  const bool fourth = transport_order == 4;
  const Real domega = dmu * dpsi;
  const bool covariance = moment_order == 4;
  const auto dw = weight_slopes;
  const int hemisphere = nmu_half, sectors = npsi;
  const bool theta = theta_latitude && (latitude_parts & 8);
  const auto rules = polar_rules;
  const auto lat = latitude_moments;
  const bool mapped = adaptive;
  const auto table = map_table;
  const auto sector_means = sector_table;
  const int bands = nmu;
  const auto cut = excision;
  par_for(
      "boltzmann cell moments", DevExeSpace(), 0, last, b.js - 1, b.je + 1, b.is - 1, b.ie + 1,
      KOKKOS_LAMBDA(int m, int j, int i) {
        const auto& size = sizes(m);
        Real rho = size.x1min + (i - b.is + 0.5) * size.dx1;
        Geometry g{};
        g.Set(adm, m, j, i, rho, size.dx1, size.dx2, fourth,
              cut.Inside(rho, size.x2min + (j - b.js + 0.5) * size.dx2));
        geo(m, j, i) = g;
        Real avg[10]{}, energy_sum = 0, compensation = 0;
        for (int band = 0; mapped && band < bands; ++band) {
          // Band weights are xi means of the direction functions on the map,
          // times the sector means. Their half-differences give the in-bin
          // covariance as on the uniform grid.
          using namespace map_slot;  // NOLINT
          const int k = band % hemisphere;
          auto mean = [&](int slot, int q) {
            return table(m, slot * bands + band - k + q, 0, j, i);
          };
          Real a[4], da[4];
          for (int f = 0; f < 4; ++f) {
            a[f] = mean(mean_s + f, k);
            da[f] = k == 0 ? 0.5 * (-3 * mean(mean_s + f, 0) + 4 * mean(mean_s + f, 1) -
                                    mean(mean_s + f, 2))
                    : k == hemisphere - 1
                          ? 0.5 * (3 * a[f] - 4 * mean(mean_s + f, k - 1) +
                                   mean(mean_s + f, k - 2))
                          : 0.5 * (mean(mean_s + f, k + 1) - mean(mean_s + f, k - 1));
          }
          // Order (s, s mu, mu, mu^2); the stress needs 1 - mu^2 as well.
          const Real band_w[10] = {1 - a[3], 1 - a[3], a[1], 1 - a[3], a[1],
                                   a[3],     1,        a[0], a[0],     a[2]};
          const Real band_d[10] = {-da[3], -da[3], da[1], -da[3], da[1],
                                   da[3],  0,      da[0], da[0],  da[2]};
          const int base = (band - k) * sectors;
          for (int sector = 0; sector < sectors; ++sector) {
            const int n = band * sectors + sector;
            const Real mean_u = state(m, n, 0, j, i);
            const Real value = mean_u * domega / g.frame.volume;
            auto at = [&](int q) { return state(m, base + q * sectors + sector, 0, j, i); };
            const Real slope_mu =
                k == 0 ? 0.5 * (-3 * at(0) + 4 * at(1) - at(2))
                : k == hemisphere - 1 ? 0.5 * (3 * at(k) - 4 * at(k - 1) + at(k - 2))
                                      : 0.5 * (at(k + 1) - at(k - 1));
            const Real slope_psi =
                0.5 * (state(m, band * sectors + (sector + 1) % sectors, 0, j, i) -
                       state(m, band * sectors + (sector + sectors - 1) % sectors, 0, j, i));
            // Eta means of the in-plane direction functions on the sector map
            // and their half-differences.
            const int up = (sector + 1) % sectors, down = (sector + sectors - 1) % sectors;
            auto in_plane = [&](int slot, int k2) {
              return sector_means(m, slot * sectors + k2, 0, j, i);
            };
            auto half = [&](int slot) { return 0.5 * (in_plane(slot, up) - in_plane(slot, down)); };
            const Real c = in_plane(sector_slot::mean_c, sector),
                       sn = in_plane(sector_slot::mean_s, sector),
                       c2 = in_plane(sector_slot::mean_c2, sector),
                       cs = in_plane(sector_slot::mean_cs, sector);
            const Real dc = half(sector_slot::mean_c), dsn = half(sector_slot::mean_s),
                       dc2 = half(sector_slot::mean_c2), dcs = half(sector_slot::mean_cs);
            const Real sec_w[10] = {c2, cs, c, 1 - c2, sn, 1, 1, c, sn, 1};
            const Real sec_d[10] = {dc2, dcs, dc, -dc2, dsn, 0, 0, dc, dsn, 0};
            const Real scale = domega / (12 * g.frame.volume);
            for (int l = 0; l < 10; ++l)
              if (l != 6)
                avg[l] += value * band_w[l] * sec_w[l] +
                          scale * (slope_mu * band_d[l] * sec_w[l] +
                                   slope_psi * band_w[l] * sec_d[l]);
            const Real y = value - compensation, next = energy_sum + y;
            compensation = (next - energy_sum) - y;
            energy_sum = next;
          }
        }
        for (int n = 0; !mapped && n < count; ++n) {
          Real value = state(m, n, 0, j, i) * domega / g.frame.volume;
          for (int l = 0; l < 10; ++l) avg[l] += value * w(n, l);
          if (covariance) {
            const int band = n / sectors, sector = n % sectors, k = band % hemisphere;
            const int base = n - k * sectors;
            auto at = [&](int q) { return state(m, base + q * sectors, 0, j, i); };
            const Real slope_mu =
                k == 0 ? 0.5 * (-3 * at(0) + 4 * at(1) - at(2))
                : k == hemisphere - 1 ? 0.5 * (3 * at(k) - 4 * at(k - 1) + at(k - 2))
                                      : 0.5 * (at(k + 1) - at(k - 1));
            const Real slope_psi =
                0.5 * (state(m, band * sectors + (sector + 1) % sectors, 0, j, i) -
                       state(m, band * sectors + (sector + sectors - 1) % sectors, 0, j, i));
            const Real scale = domega / (12 * g.frame.volume);
            if (theta) {
              // Replace the bin-mean product and its mu covariance by the theta
              // cubic; the energy (l = 6) is the exact sum of bin means.
              const int first = n + rules(band).offset * sectors;
              const Real f[4] = {state(m, first, 0, j, i), state(m, first + sectors, 0, j, i),
                                 state(m, first + 2 * sectors, 0, j, i),
                                 state(m, first + 3 * sectors, 0, j, i)};
              const Real mean = state(m, n, 0, j, i);
              for (int l = 0; l < 10; ++l)
                if (l != 6) {
                  Real product = 0;
                  for (int s = 0; s < 4; ++s) product += lat(n, l, s) * f[s];
                  avg[l] += domega / g.frame.volume * (product - mean * w(n, l)) +
                            scale * slope_psi * dw(n, 1, l);
                }
            } else {
              for (int l = 0; l < 10; ++l)
                if (l != 6)
                  avg[l] += scale * (slope_mu * dw(n, 0, l) + slope_psi * dw(n, 1, l));
            }
          }
          if (fourth) {
            // Broad isotropic populations can occupy thousands of similar bins.
            const Real y = value - compensation, next = energy_sum + y;
            compensation = (next - energy_sum) - y;
            energy_sum = next;
          }
        }
        stress(m, 6, 0, j, i) = fourth ? energy_sum : avg[6];
        if (project && i >= b.is && i <= b.ie && j >= b.js && j <= b.je) {
          const Real cart_volume = g.frame.volume / rho;
          for (int l = 0; l < 10; ++l)
            source_means(m, l, 0, j, i) =
                cart_volume * ((fourth && l == 6) ? energy_sum : avg[l]);
        }
        const int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        for (int a = 0; a < 3; ++a) {
          Real s = 0;
          Real scale_a = a == 2 ? rho : 1;
          for (int p = a; p < 3; ++p) s += g.frame.co[a][p] * avg[7 + p];
          stress(m, 7 + a, 0, j, i) = s / scale_a;
          for (int k = a; k < 3; ++k) {
            Real t = 0;
            for (int p = a; p < 3; ++p)
              for (int q = k; q < 3; ++q)
                t += g.frame.co[a][p] * g.frame.co[k][q] * avg[sym[p][q]];
            stress(m, sym[a][k], 0, j, i) = t / (scale_a * (k == 2 ? rho : 1));
          }
        }
      });
  if (!backreaction) return TaskStatus::complete;
  const auto v = pack->pz4c->layout;
  auto target = pack->ptmunu->u_tmunu;
  if (project) {
    const auto radial = radial_source_weights;
    const auto native = pack->pz4c->u_adm_native;
    par_for(
        "radial source interpolation", DevExeSpace(), 0, last, v.is, v.ie,
        KOKKOS_LAMBDA(int m, int i) {
          radial(m, i) =
              RadialSourceStencil(i, b.is, b.ie, sizes(m).x1min / sizes(m).dx1);
        });
    const bool fallback = source_fallback;
    const bool record_src_diag = accepting_stress || stage == 0 ||
                                 (driver != nullptr && stage == driver->nexp_stages);
    const auto store_vertex = KOKKOS_LAMBDA(int m, int j, int i, Real& lost_out,
                                            Real& total_out) {
      const auto vertical = VerticalSourceStencil(j, b.js, b.je);
      Real src[10];
      const bool ok = ProjectSourceMoments(source_means, m, j, i, radial(m, i),
                                           vertical, src, fallback);
      if (record_src_diag) {
        total_out += fabs(src[6]);
        if (!ok) lost_out += fabs(src[6]);
      }
      constexpr int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
      Real metric[3][3];
      for (int a = 0; a < 3; ++a)
        for (int c = 0; c < 3; ++c)
          metric[a][c] =
              native(m, adm::ADM::I_ADM_GXX + sym[a][c], 0, j, i);
      Frame frame{};
      frame.Set(metric, cut.Inside(sizes(m).x1min + (i - v.is) * sizes(m).dx1,
                                   sizes(m).x2min + (j - v.js) * sizes(m).dx2));
      StoreVertexSource(src, frame, target, m, j, i,
                        sizes(m).x1min == 0 && i == v.is);
    };
#ifdef KOKKOS_ENABLE_CUDA
    const Kokkos::MDRangePolicy<
        DevExeSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>
        v_policy({0, v.js, v.is}, {last + 1, v.je + 1, v.ie + 1}, {1, 4, 32});
#else
    const Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<3>>
        v_policy({0, v.js, v.is}, {last + 1, v.je + 1, v.ie + 1});
#endif
    if (record_src_diag) {
      Real replaced = 0, all = 0;
      Kokkos::parallel_reduce(
          "FV4 native vertex stress", v_policy,
          KOKKOS_LAMBDA(int m, int j, int i, Real& lost, Real& total) {
            store_vertex(m, j, i, lost, total);
          },
          replaced, all);
      fallback_energy = replaced;
      vertex_energy = all;
    } else {
      Kokkos::parallel_for(
          "FV4 native vertex stress", v_policy,
          KOKKOS_LAMBDA(int m, int j, int i) {
            Real unused = 0;
            store_vertex(m, j, i, unused, unused);
          });
    }
  } else {
    par_for(
        "boltzmann vertex source", DevExeSpace(), 0, last, v.js, v.je, v.is,
        v.ie, KOKKOS_LAMBDA(int m, int j, int i) {
          TransferVertex(stress, target, m, j, i,
                         sizes(m).x1min == 0 && i == v.is);
        });
  }
  if (pack->pmesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect) {
    const auto flags = pack->pmb->mb_bcs.d_view;
    par_for("equatorial vertex stress", DevExeSpace(), 0, last, v.is, v.ie,
            KOKKOS_LAMBDA(int m, int i) {
              if (flags(m, BoundaryFace::inner_x2) == BoundaryFlag::reflect) {
                target(m, 1, 0, v.js, i) = 0;
                target(m, 4, 0, v.js, i) = 0;
                target(m, 8, 0, v.js, i) = 0;
              }
            });
  }
  // Coincident coarse and fine vertices must see the same RHS source.
  pack->pz4c->vertex_topology_plan->SynchronizeSharedNodes(target);
  return TaskStatus::complete;
}

void Boltzmann::InitializeRing(ParameterInput* pin) {
  const Real r0 = pin->GetOrAddReal("problem", "ring_radius", 8);
  const Real width = pin->GetOrAddReal("problem", "ring_width", 1);
  const Real tilt = pin->GetOrAddReal("problem", "ring_mu", 0.35);
  const Real spread = pin->GetOrAddReal("problem", "angular_width", 0.2);
  const Real amplitude = pin->GetOrAddReal("problem", "intensity", 0.001);
  if (!(width > 0 && spread > 0 && fabs(tilt) < 1 && amplitude >= 0 && r0 > 0))
    throw std::invalid_argument("invalid ring parameters");
  // The ring's latitude nodes lie on the uniform cosine grid.
  if (conserve_j && adaptive)
    throw std::invalid_argument("angular-momentum ring data needs boltzmann/latitude=mu");
  const auto sizes = pack->pmb->mb_size.d_view;
  const auto b = pack->pmesh->mb_indcs;
  const auto adm = pack->padm->adm;
  const int numpsi = npsi;
  const Real hm = dmu, hp = dpsi, start = mu_min;
  const bool means = transport_order == 4;
  // The angular-momentum state fills u with the weighted profile and energy_state with
  // the energy projection, which the problem generator's consumers read (pinned).
  for (int pass = 0; pass < (conserve_j ? 2 : 1); ++pass) {
    const auto state = pass == 0 ? u : energy_state;
    const bool weight = conserve_j && pass == 0;
    par_for(
        "initialize boltzmann ring", DevExeSpace(), 0, pack->nmb_thispack - 1, 0, nang - 1, b.js,
        b.je, b.is, b.ie, KOKKOS_LAMBDA(int m, int n, int j, int i) {
          const auto& sz = sizes(m);
          Real g[3][3];
          for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) g[a][c] = adm.g_dd(m, a, c, 0, j, i);
          Frame frame{};
          frame.Set(g);
          // Fourth-order transport evolves phase-cell means: average the profile
          // with two Gauss points per dimension instead of sampling the centre.
          const int nq = means ? 2 : 1;
          const Real offset = means ? 0.5 / sqrt(3.) : 0;
          Real sum = 0;
          for (int q = 0; q < nq * nq * nq * nq; ++q) {
            const Real r = sz.x1min + (i - b.is + 0.5 + (2 * (q & 1) - 1) * offset) * sz.dx1;
            const Real z = sz.x2min + (j - b.js + 0.5 + (2 * (q >> 1 & 1) - 1) * offset) * sz.dx2;
            const Real mu = start + (n / numpsi + 0.5 + (2 * (q >> 2 & 1) - 1) * offset) * hm;
            const Real psi = (n % numpsi + 0.5 + (2 * (q >> 3 & 1) - 1) * offset) * hp;
            const Real dot = tilt * mu - sqrt((1 - tilt * tilt) * (1 - mu * mu)) * cos(psi);
            // The angular-momentum state carries |p_phi| / eps = |mu| |rho| sqrt(g_yy).
            const Real factor = weight ? fabs(mu) * fabs(r) * sqrt(g[2][2]) : 1;
            sum += factor * r *
                   exp(-0.5 * ((r - r0) * (r - r0) + z * z) / (width * width) +
                       (dot - 1) / (spread * spread));
          }
          state(m, n, 0, j, i) = amplitude * frame.volume * sum / (nq * nq * nq * nq);
        });
  }
  if (conserve_j) PinEnergyState();
}

void RingHistory(HistoryData* data, Mesh* mesh) {
  auto pack = mesh->pmb_pack;
  const auto b = mesh->mb_indcs;
  const auto sz = pack->pmb->mb_size.d_view;
  const auto matter = pack->pboltzmann;
  const auto moments = matter->moments;
  const auto adm = pack->padm->adm;
  // Integrate outside the last accepted star-shaped m=0 surface(s). FastFlow
  // owns the centers and normalized Y_l0 coefficients, including after restart.
  const auto& h = pack->z4c_restart_state.fastflow;
  int surfaces = h.converged ? h.center_count : 0;
  int modes = surfaces ? static_cast<int>(h.coefficients.size()) / surfaces : 0;
  Real centers[2] = {h.center_z0, h.center_z1};
  DvceArray1D<Real> coeff("boltzmann horizon coefficients", surfaces * modes);
  if (surfaces) {
    auto host = Kokkos::create_mirror_view(coeff);
    for (int n = 0; n < surfaces * modes; ++n) host(n) = h.coefficients[n];
    Kokkos::deep_copy(coeff, host);
  }
  const auto state = matter->u;
  Real minimum;
  Kokkos::parallel_reduce(
      "boltzmann minimum ordinate",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>(
          {0, 0, b.js, b.is}, {pack->nmb_thispack, matter->nang, b.je + 1, b.ie + 1}),
      KOKKOS_LAMBDA(int m, int n, int j, int i, Real& local) {
        local = fmin(local, state(m, n, 0, j, i));
      }, Kokkos::Min<Real>(minimum));
  Real content = 0;
  Kokkos::parallel_reduce(
      "boltzmann total ordinate content",
      Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<4>>(
          {0, 0, b.js, b.is}, {pack->nmb_thispack, matter->nang, b.je + 1, b.ie + 1}),
      KOKKOS_LAMBDA(int m, int n, int j, int i, Real& local) {
        local += state(m, n, 0, j, i);
      }, content);
  data->nhist = matter->step_diagnostic ? 47 : 36;
  if (matter->conserve_j) {
    // Limiter of the last energy recovery (the accepted state), split into the bound clip
    // and the positivity clamp: interior phase cells each changed and the photon energy
    // each added (signed, integrated as photon_E). History labels hold at most ten
    // characters.
    matter->EnsureEnergyState();
    angular_momentum::LimiterTally tally;
    Kokkos::deep_copy(tally, matter->limiter_tally);
    const Real mirrored = mesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect ? 2 : 1;
    const char* const names[4] = {"e_clip_n", "e_clip_dE", "e_pos_n", "e_pos_dE"};
    const Real values[4] = {tally.clip_cells, mirrored * tally.clip_energy, tally.pos_cells,
                            mirrored * tally.pos_energy};
    for (int c = 0; c < 4; ++c) {
      data->label[data->nhist] = names[c];
      data->hdata[data->nhist] = values[c];
      ++data->nhist;
    }
  }
  if (matter->step_diagnostic) {
    const char* const names[11] = {"step_rho", "step_z", "step_mu", "step_psi", "rate_rho",
                                   "rate_z", "rate_mu", "rate_psi", "rate_src", "map_centre",
                                   "map_width"};
    for (int k = 0; k < 11; ++k) {
      data->label[36 + k] = names[k];
      data->hdata[36 + k] = matter->step_limiter[k];
      data->reduction[36 + k] = HistoryData::Reduction::max;
    }
  }
  const char* const place[5] = {"rho", "z", "mu", "psi", "src"};
  for (int k = 0; k < 5; ++k) {
    data->label[26 + 2 * k] = std::string("pole_") + place[k];
    data->hdata[26 + 2 * k] = matter->flux_pole[k];
    data->label[27 + 2 * k] = std::string("axis_") + place[k];
    data->hdata[27 + 2 * k] = matter->flux_axis[k];
  }
  data->label[25] = "content";
  data->hdata[25] = content;
  const char* const cut[5] = {"clip_rho", "clip_z", "clip_mu", "clip_psi", "clip_src"};
  const char* const all[5] = {"flux_rho", "flux_z", "flux_mu", "flux_psi", "flux_src"};
  for (int k = 0; k < 5; ++k) {
    data->label[15 + 2 * k] = cut[k];
    data->hdata[15 + 2 * k] = matter->flux_clipped[k];
    data->label[16 + 2 * k] = all[k];
    data->hdata[16 + 2 * k] = matter->flux_attempted[k];
  }
  data->label[13] = "src_fallback";
  data->hdata[13] = matter->fallback_energy;
  data->label[14] = "src_total";
  data->hdata[14] = matter->vertex_energy;
  // The photon step bound over every bin, the bound actually applied, and the
  // phase cell that sets the former. Ranks that do not own it report lowest().
  data->label[7] = "dt_all_bins";
  data->hdata[7] = matter->dt_all_bins;
  data->reduction[7] = HistoryData::Reduction::min;
  data->label[8] = "dt_occupied";
  data->hdata[8] = matter->dtnew;
  data->reduction[8] = HistoryData::Reduction::min;
  const char* const where[4] = {"limit_rho", "limit_z", "limit_mu", "limit_psi"};
  for (int k = 0; k < 4; ++k) {
    data->label[9 + k] = where[k];
    data->hdata[9 + k] = matter->limiter[k];
    data->reduction[9 + k] = HistoryData::Reduction::max;
  }
  data->label[6] = "min_photon";
  data->hdata[6] = minimum;
  data->reduction[6] = HistoryData::Reduction::min;
  data->label[5] = "photon_Jext";
  data->label[0] = "photon_E";
  data->label[1] = "photon_Jz";
  data->label[2] = "escaped_E";
  data->label[3] = "escaped_Jz";
  data->label[4] = "metric_work";
  const Real copies = mesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::reflect ? 2 : 1;
  // Angular-momentum state: photon_Jz and photon_Jext are the signed state sums
  // 2 pi dxi deta sum dx1 dx2 sum_n sign(mu_n) u_n, exact to rounding.
  const bool exact_j = matter->conserve_j;
  const int bins = matter->nang, sectors = matter->npsi, hemisphere = matter->nmu_half;
  const Real start = matter->mu_min, domega = matter->dmu * matter->dpsi;
  // Frames inside the photon excision region are flat (the horizon may be newer than
  // the mask of the last step).
  const z4c::HorizonMask hole = matter->ExcisionMask();
  for (int k = 0; k < 3; ++k) {
    Real total = 0;
    Kokkos::parallel_reduce(
        "boltzmann history",
        Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<3>>(
            {0, b.js, b.is}, {pack->nmb_thispack, b.je + 1, b.ie + 1}),
        KOKKOS_LAMBDA(int m, int j, int i, Real& sum) {
          Real r = sz(m).x1min + (i - b.is + 0.5) * sz(m).dx1;
          Real g[3][3];
          for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) g[a][c] = adm.g_dd(m, a, c, 0, j, i);
          Frame f{};
          f.Set(g, hole.Inside(r, sz(m).x2min + (j - b.js + 0.5) * sz(m).dx2));
          if (k == 2) {
            Real z = sz(m).x2min + (j - b.js + 0.5) * sz(m).dx2;
            for (int surface = 0; surface < surfaces; ++surface) {
              Real axial = z - centers[surface], rad = sqrt(r * r + axial * axial);
              Real ct = axial / rad, prev = 0, legendre = 1, horizon = 0;
              for (int l = 0; l < modes; ++l) {
                horizon +=
                    coeff(surface * modes + l) * sqrt((2 * l + 1) / (4 * M_PI)) * legendre;
                Real next = ((2 * l + 1) * ct * legendre - l * prev) / (l + 1);
                prev = legendre;
                legendre = next;
              }
              if (rad <= horizon) return;
            }
          }
          if (exact_j && k > 0) {
            Real signed_sum = 0;
            for (int n = 0; n < bins; ++n)
              signed_sum += angular_momentum::BandSign(n / sectors, hemisphere, start) *
                            state(m, n, 0, j, i);
            sum += 2 * M_PI * domega * sz(m).dx1 * sz(m).dx2 * signed_sum;
            return;
          }
          Real density = k == 0 ? moments(m, 6, 0, j, i) : r * moments(m, 9, 0, j, i);
          sum += 2 * M_PI * r * f.volume * sz(m).dx1 * sz(m).dx2 * density;
        },
        total);
    data->hdata[k == 2 ? 5 : k] = copies * total;
  }
  data->hdata[2] = matter->escaped;
  data->hdata[3] = matter->escaped_j;
  data->hdata[4] = matter->work;
  if (matter->history_centroid) {
    // Centroid of the radiation in circumferential radius: sums of E sqrt(g_phiphi),
    // E g_phiphi and E over the proper volume (E = Eulerian energy density, g_phiphi =
    // rho^2 g_yy), over the whole domain (cen_*) and outside the accepted horizon (cex_*).
    const z4c::HorizonMask horizon =
        z4c::BuildHorizonMask(pack->z4c_restart_state.fastflow, 1.0);
    const char* const names[6] = {"cen_R", "cen_g", "cen_E", "cex_R", "cex_g", "cex_E"};
    Real sums[6] = {0, 0, 0, 0, 0, 0};
    Kokkos::parallel_reduce(
        "boltzmann centroid history",
        Kokkos::MDRangePolicy<DevExeSpace, Kokkos::Rank<3>>(
            {0, b.js, b.is}, {pack->nmb_thispack, b.je + 1, b.ie + 1}),
        KOKKOS_LAMBDA(int m, int j, int i, Real& s0, Real& s1, Real& s2, Real& s3,
                      Real& s4, Real& s5) {
          const Real r = sz(m).x1min + (i - b.is + 0.5) * sz(m).dx1;
          const Real z = sz(m).x2min + (j - b.js + 0.5) * sz(m).dx2;
          Real g[3][3];
          for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) g[a][c] = adm.g_dd(m, a, c, 0, j, i);
          Frame f{};
          f.Set(g, hole.Inside(r, z));
          const Real weight = 2 * M_PI * r * f.volume * sz(m).dx1 * sz(m).dx2 *
                              moments(m, 6, 0, j, i);
          const Real gpp = r * r * g[1][1];
          s0 += weight * sqrt(gpp);
          s1 += weight * gpp;
          s2 += weight;
          if (horizon.nsurface > 0 && horizon.Inside(r, z)) return;
          s3 += weight * sqrt(gpp);
          s4 += weight * gpp;
          s5 += weight;
        },
        sums[0], sums[1], sums[2], sums[3], sums[4], sums[5]);
    for (int k = 0; k < 6; ++k) {
      data->label[data->nhist] = names[k];
      data->hdata[data->nhist] = copies * sums[k];
      ++data->nhist;
    }
  }
  if (matter->excise_scale > 0) {
    data->label[data->nhist] = "excised_Jz";
    data->hdata[data->nhist] = matter->excised_j;
    ++data->nhist;
  }
}
void Boltzmann::FlagRefinement() const {
  if (refine_energy > 0) FlagEnergy();
  if (refine_error > 0) FlagTruncation();
}
void Boltzmann::FlagEnergy() const {
  auto* mesh = pack->pmesh;
  auto& flags = mesh->pmr->refine_flag;
  const int nmb = pack->nmb_thispack;
  const int first = mesh->gids_eachrank[global_variable::my_rank];
  const auto& b = mesh->mb_indcs;
  const int is = b.is, ie = b.ie, js = b.js, je = b.je;
  Kokkos::View<Real*> peak("photon energy peak", nmb);
  auto energy = moments;
  Kokkos::parallel_for(
      "photon energy peak", Kokkos::RangePolicy<DevExeSpace>(0, nmb),
      KOKKOS_LAMBDA(int m) {
        Real p = 0;
        for (int j = js; j <= je; ++j)
          for (int i = is; i <= ie; ++i) p = fmax(p, energy(m, 6, 0, j, i));
        peak(m) = p;
      });
  auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), peak);
  auto wanted = [&](Real e) {
    return e > refine_energy_deep ? refine_deepest : e > refine_energy ? refine_level : 0;
  };
  const auto& size = pack->pmb->mb_size.h_view;
  for (int m = 0; m < nmb; ++m) {
    const int level = mesh->lloc_eachmb[m + first].level - mesh->root_level;
    // Nested boxes rho < R, |z| < R / 2: one level coarser per doubling of R.
    const Real x = fmax(size(m).x1min, 0.), y = fmax(size(m).x2min, fmin(0., size(m).x2max));
    const Real reach = fmax(x, 2 * fabs(y));
    int floor = 0;
    if (refine_floor_radius > 0)
      for (floor = refine_floor_level; floor > 0 && reach >= ldexp(refine_floor_radius,
                                                                  refine_floor_level - floor);)
        --floor;
    int& flag = flags.h_view(m + first);
    if (level < std::max(wanted(p(m)), floor)) flag = 1;
    else if (level <= std::max(wanted(4 * p(m)), floor)) flag = std::max(flag, 0);
    else if (refine_alone && flag == 0) flag = -1;
  }
  flags.template modify<HostMemSpace>();
  flags.template sync<DevExeSpace>();
}
void Boltzmann::FlagTruncation() const {
  auto* mesh = pack->pmesh;
  auto& flags = mesh->pmr->refine_flag;
  const int nmb = pack->nmb_thispack;
  const int first = mesh->gids_eachrank[global_variable::my_rank];
  const auto& b = mesh->mb_indcs;
  const int is = b.is, js = b.js, nx1 = b.nx1, nx2 = b.nx2;
  const auto energy = moments;
  const auto sizes = pack->pmb->mb_size.d_view;
  Kokkos::View<Real*> peak("photon energy peak", nmb), error("photon error", nmb);
  // Cells inside the accepted horizon neither set the peak nor ask for refinement.
  const z4c::HorizonMask horizon =
      z4c::BuildHorizonMask(pack->z4c_restart_state.fastflow, refine_horizon_scale);
  Kokkos::parallel_for(
      "photon energy peak", Kokkos::RangePolicy<DevExeSpace>(0, nmb),
      KOKKOS_LAMBDA(int m) {
        Real p = 0;
        for (int j = js; j < js + nx2; ++j)
          for (int i = is; i < is + nx1; ++i) {
            if (horizon.nsurface > 0 &&
                horizon.Inside(sizes(m).x1min + (i - is + 0.5) * sizes(m).dx1,
                               sizes(m).x2min + (j - js + 0.5) * sizes(m).dx2)) continue;
            p = fmax(p, energy(m, 6, 0, j, i));
          }
        peak(m) = p;
      });
  const auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), peak);
  Real top = 0;
  for (int m = 0; m < nmb; ++m) top = fmax(top, p(m));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &top, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  const Real floor = refine_error_floor * top, length = refine_error_length;
  Kokkos::parallel_for(
      "photon truncation error", Kokkos::RangePolicy<DevExeSpace>(0, nmb),
      KOKKOS_LAMBDA(int m) {
        Real worst = 0;
        // Active cells only, as for chi: the stencil slides inside the block.
        for (int dir = 0; dir < 2 && top > 0; ++dir) {
          const int count = dir == 0 ? nx1 : nx2;
          const Real h = dir == 0 ? sizes(m).dx1 : sizes(m).dx2;
          for (int j = 0; j < nx2; ++j)
            for (int i = 0; i < nx1; ++i) {
              if (horizon.nsurface > 0 &&
                  horizon.Inside(sizes(m).x1min + (i + 0.5) * sizes(m).dx1,
                                 sizes(m).x2min + (j + 0.5) * sizes(m).dx2)) continue;
              const int point = dir == 0 ? i : j;
              const int start = point < 3 ? 0 : point + 3 >= count ? count - 7 : point - 3;
              Real sample[7], largest = 0;
              for (int q = 0; q < 7; ++q) {
                const int s = start + q;
                sample[q] = energy(m, 6, 0, js + (dir == 1 ? s : j), is + (dir == 0 ? s : i));
                largest = fmax(largest, sample[q]);
                sample[q] /= top;
              }
              if (largest <= floor) continue;
              worst = fmax(worst, z4c::ChiDerivativeTruncationError(sample, h, length,
                                                                    point - start - 3));
            }
        }
        error(m) = worst;
      });
  const auto e = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), error);
  const auto& size = pack->pmb->mb_size.h_view;
  auto level_of = [&](int m) { return mesh->lloc_eachmb[m + first].level - mesh->root_level; };
  for (int m = 0; m < nmb; ++m) {
    int& flag = flags.h_view(m + first);
    if (e(m) > refine_error && level_of(m) < refine_error_level) flag = 1;
    else if (e(m) > refine_error_release * refine_error &&
             level_of(m) <= refine_error_level) flag = std::max(flag, 0);
    else if (refine_alone && refine_energy <= 0 && flag == 0) flag = -1;
  }
  // The weighted flux does not cover prolongation at level boundaries: the axis blocks
  // that hold radiation follow the finest of them, and are released only together.
  if (refine_axis_uniform) {
    auto lit = [&](int m) {
      return size(m).x1min <= 0 && p(m) > refine_axis_floor * top && top > 0;
    };
    int finest = -1;
    for (int m = 0; m < nmb; ++m)
      if (lit(m)) finest = std::max(finest, level_of(m));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &finest, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    int goal[2] = {finest, 0};  // target level; whether a finest block is kept
    for (int m = 0; m < nmb; ++m)
      if (lit(m) && level_of(m) == finest) {
        const int flag = flags.h_view(m + first);
        if (flag > 0) goal[0] = finest + 1;
        if (flag >= 0) goal[1] = 1;
      }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, goal, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    for (int m = 0; m < nmb; ++m)
      if (lit(m)) {
        int& flag = flags.h_view(m + first);
        if (level_of(m) < goal[0]) flag = 1;
        else if (goal[1]) flag = std::max(flag, 0);
      }
  }
  if (refine_report) {
    const int levels = mesh->max_level - mesh->root_level + 1;
    std::vector<Real> worst(levels, 0.);
    std::vector<int> count(3 * levels, 0);  // blocks, asking to refine, kept
    for (int m = 0; m < nmb; ++m) {
      const int l = level_of(m);
      worst[l] = fmax(worst[l], e(m));
      ++count[3 * l];
      count[3 * l + 1] += e(m) > refine_error;
      count[3 * l + 2] += e(m) > refine_error_release * refine_error;
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, worst.data(), levels, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, count.data(), 3 * levels, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      std::cout << "PHOTON_REFINE time=" << mesh->time << " peak=" << top
                << " threshold=" << refine_error;
      for (int l = 0; l < levels; ++l)
        if (count[3 * l])
          std::cout << " L" << l << "=" << worst[l] << "/" << count[3 * l] << "/"
                    << count[3 * l + 1] << "/" << count[3 * l + 2];
      std::cout << std::endl;
    }
  }
  flags.template modify<HostMemSpace>();
  flags.template sync<DevExeSpace>();
}
}  // namespace boltzmann
