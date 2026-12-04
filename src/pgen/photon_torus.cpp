// IrisK conformally flat, maximal photon data on the native Cartoon vertices.
#include "pgen/photon_torus.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include "boltzmann/boltzmann.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "pgen/z4c_irisk_coordinate_map.hpp"
#include "z4c/tmunu.hpp"
#include "z4c/z4c.hpp"

namespace {
double Bump(double x) { return x < 1 ? std::exp(1 - 1 / (1 - x)) : 0; }

struct Torus {
  int nr, nt;
  double inner, outer, center, width, norm, b = 0, db = 0, nu = 0;
  // V3 appends a counter-rotation flag and the exponent p of the spatial
  // envelope Bump^p. A larger p flattens the edges of the compact support.
  int counter = 0;
  double power = 1;
  // V4 is the smooth ring family: every factor is S(x) = (1 - x^2)^k. The
  // momentum shape is a fixed function of the local frame angles (mu, psi):
  // streams centered on mu = +-mu0 with half-width dmu, weighted (1 +- s)/2,
  // and an in-plane spread of half-width dpsi about psi = pi.
  bool family = false;
  int k = 0;
  double s = 0, mu0 = 0, dmu = 0, dpsi = 0;
  std::vector<double> coeff;
  explicit Torus(const std::string& path) {
    std::ifstream in(path);
    std::string magic;
    bool header = static_cast<bool>(in >> magic >> nr >> nt >> inner >> outer >> center >>
                                    width >> norm);
    family = magic == "IRISK_PHOTON_TORUS_V4";
    if (family) {
      header = header && (in >> k >> s >> mu0 >> dmu >> dpsi);
      header = header && k >= 3 && k <= 7 && std::abs(s) <= 1 && dmu > 0 && mu0 > dmu &&
               mu0 + dmu < 1 && dpsi > 0 && dpsi <= M_PI / 2 * (1 + 1e-14);
    } else {
      header = header && (in >> b >> db >> nu);
      if (magic == "IRISK_PHOTON_TORUS_V2") counter = 1;
      if (magic == "IRISK_PHOTON_TORUS_V3") header = header && (in >> counter >> power);
      header = header &&
               (magic == "IRISK_PHOTON_TORUS_V1" || magic == "IRISK_PHOTON_TORUS_V2" ||
                magic == "IRISK_PHOTON_TORUS_V3") &&
               db > 0 && nu > 0 && nu < 1 && (counter == 0 || counter == 1) && power >= 1 &&
               power <= 64 && (counter || norm == 0 || std::abs(b) > db);
    }
    if (!header || nr < 8 || nr > 512 || nt < 6 || nt > 512 ||
        !(outer > inner && inner > 0 && center > width && width > 0 && norm >= 0))
      throw std::runtime_error("invalid photon torus header: " + path);
    coeff.resize(21 * nr * nt);
    for (auto& v : coeff)
      if (!(in >> v) || !std::isfinite(v))
        throw std::runtime_error("bad torus coefficient");
    if (in >> magic) throw std::runtime_error("trailing torus data");
  }

  double Envelope(double rho, double z) const {
    const double x2 = (std::pow(rho - center, 2) + z * z) / (width * width);
    if (!family) return norm * std::pow(Bump(x2), power);
    return x2 < 1 ? norm * std::pow(1 - x2, k) : 0;
  }

  std::array<double, 7> Eval(double rho, double z) const {
    double r = std::hypot(rho, z), theta = std::atan2(std::abs(rho), z);
    int d = r < inner ? 0 : (r < outer ? 1 : 2);
    double x = d == 0 ? 2 * r / inner - 1
                      : (d == 1 ? 2 * (r - inner) / (outer - inner) - 1
                                : 1 - 2 * outer / r);
    std::vector<double> even(nt), mixed(nt);
    for (int k = 0; k < nt; ++k) {
      even[k] = std::cos(2 * k * theta);
      mixed[k] = std::sin(2 * (k + 1) * theta) * (rho < 0 ? -1 : 1);
    }
    std::array<double, 7> field{};
    for (int f = 0; f < 7; ++f) {
      const auto& angular = (f == 3 || f == 5) ? mixed : even;
      double b1 = 0, b2 = 0;
      for (int n = nr - 1; n >= 0; --n) {
        double value = 0;
        auto row = coeff.data() + ((d * 7 + f) * nr + n) * nt;
        for (int k = 0; k < nt; ++k) value += row[k] * angular[k];
        double next = value + (n ? 2 * x : x) * b1 - b2;
        b2 = b1;
        b1 = next;
      }
      field[f] = b1;
    }
    if (!(field[0] > 0)) throw std::runtime_error("nonpositive imported psi");
    // SO(2) isotropy fixes the tensor limit at the degenerate cylindrical
    // frame.
    if (rho == 0) {
      field[1] = field[4] = 0.5 * (field[1] + field[4]);
      field[2] = field[3] = field[5] = 0;
    }
    return field;
  }
};

// Integral of P(b)P(nu) db dnu over the preimage of one inward sky cell.
// Clip both integrals to the support before applying eight-point Gauss
// quadrature.
constexpr std::array<double, 8> q = {-0.9602898564975363, -0.7966664774136267,
                                     -0.525532409916329,  -0.1834346424956498,
                                     0.1834346424956498,  0.525532409916329,
                                     0.7966664774136267,  0.9602898564975363};
constexpr std::array<double, 8> wt = {0.1012285362903763, 0.2223810344533745,
                                      0.3137066458778873, 0.362683783378362,
                                      0.362683783378362,  0.3137066458778873,
                                      0.2223810344533745, 0.1012285362903763};

// With `weighted` the integrand carries |b| / radius = |mu|, the angular-momentum state's
// weight, so the ratio to the plain mass is the bin mean of |mu| over the launch.
double BinMass(const Torus& t, double radius, double m0, double dm, double a0,
               double da, bool weighted = false) {
  double lo = std::max(t.b - t.db, radius * m0),
         hi = std::min(t.b + t.db, radius * (m0 + dm));
  double a = std::max(M_PI / 2, a0), end = std::min(1.5 * M_PI, a0 + da);
  if (hi <= lo || end <= a) return 0;
  double sum = 0;
  for (int i = 0; i < 8; ++i) {
    double b = (lo + hi + (hi - lo) * q[i]) / 2,
           s = std::sqrt(1 - std::pow(b / radius, 2));
    double v0 = std::max(-t.nu, s * std::sin(end)),
           v1 = std::min(t.nu, s * std::sin(a));
    if (v1 <= v0) continue;
    double vertical = 0;
    for (int j = 0; j < 8; ++j) {
      double v = (v0 + v1 + (v1 - v0) * q[j]) / 2;
      vertical += wt[j] * Bump(std::pow(v / t.nu, 2));
    }
    // Two statements: the plain one must keep its floating-point contraction.
    if (weighted)
      sum += wt[i] * Bump(std::pow((b - t.b) / t.db, 2)) * vertical * (v1 - v0) *
             (std::abs(b) / radius);
    else
      sum += wt[i] * Bump(std::pow((b - t.b) / t.db, 2)) * vertical * (v1 - v0);
  }
  return sum * (hi - lo) / 4;
}

// Integral of (1 - ((x - c) / h)^2)^k over [lo, hi], times |x| when weighted (the
// angular-momentum state's |mu|). Clipped to the support the integrand is a polynomial
// of degree 2k <= 14, or 2k + 1 <= 15 with the weight because the support lies in one
// hemisphere, which eight-point Gauss quadrature integrates exactly.
double ProfileIntegral(double lo, double hi, double c, double h, int k, bool weighted = false) {
  lo = std::max(lo, c - h);
  hi = std::min(hi, c + h);
  if (hi <= lo) return 0;
  double sum = 0;
  for (int i = 0; i < 8; ++i) {
    const double at = (lo + hi + (hi - lo) * q[i]) / 2, x = (at - c) / h;
    const double profile = std::pow(std::max(0., 1 - x * x), k);
    sum += wt[i] * (weighted ? std::abs(at) * profile : profile);
  }
  return sum * (hi - lo) / 2;
}

// Exact bin averages of the family's momentum shape. AthenaK's angular moments
// (moment_order = 4) then match the elliptic solve's moments to fourth order.
// `edges` holds the nmu + 1 band edges in mu and `turns` the npsi + 1 sector
// edges in psi over one turn; empty means the uniform grid. With `weighted` the band
// factors integrate |mu| Phi(mu) (angular-momentum state); the launch check uses the
// unweighted sums either way.
void FamilyBins(const Torus& t, const boltzmann::Boltzmann& p, std::vector<double>& band,
                std::vector<double>& sector, const std::vector<double>& edges = {},
                const std::vector<double>& turns = {}, bool weighted = false) {
  const double total = ProfileIntegral(-1, 1, 0, 1, t.k);
  band.assign(p.nmu, 0);
  sector.assign(p.npsi, 0);
  double sum_band = 0, sum_sector = 0;
  for (int h = 0; h < p.nmu; ++h) {
    const double lo = edges.empty() ? p.mu_min + h * p.dmu : edges[h];
    const double hi = edges.empty() ? lo + p.dmu : edges[h + 1];
    auto share = [&](bool w) {
      return (0.5 * (1 + t.s) * ProfileIntegral(lo, hi, t.mu0, t.dmu, t.k, w) +
              0.5 * (1 - t.s) * ProfileIntegral(lo, hi, -t.mu0, t.dmu, t.k, w)) /
             (t.dmu * total);
    };
    const double plain = share(false);
    band[h] = weighted ? share(true) : plain;
    sum_band += plain;
  }
  for (int n = 0; n < p.npsi; ++n) {
    const double lo = turns.empty() ? n * p.dpsi : turns[n];
    const double hi = turns.empty() ? lo + p.dpsi : turns[n + 1];
    // A mapped turn need not start at zero: add the periodic images.
    for (int image = -1; image <= 1; ++image)
      sector[n] += ProfileIntegral(lo + 2 * M_PI * image, hi + 2 * M_PI * image, M_PI, t.dpsi,
                                   t.k) / (t.dpsi * total);
    sum_sector += sector[n];
  }
  if (std::abs(sum_band - 1) > 1e-12 || std::abs(sum_sector - 1) > 1e-12)
    throw std::runtime_error("Boltzmann hemisphere excludes launch");
}
}  // namespace

namespace {
// Project the torus onto the bins of `target`: the energy state, or with `weighted` the
// angular-momentum state.
void FillPhotons(const Torus& t, MeshBlockPack* pack, bool weighted,
                 DvceArray5D<Real> target);
}  // namespace

void InitializePhotonTorus(MeshBlockPack* pack, ParameterInput* pin) {
  Torus t(pin->GetString("problem", "torus_file"));
  auto* photons = pack->pboltzmann;
  const auto& v = pack->pz4c->layout;
  if (v.centering != z4c::Z4cGridCentering::vertex ||
      z4c_irisk::SelectAdmMap(pack->z4c_symmetry) !=
          z4c_irisk::AdmMap::half_rho_z_suppressed_y_v2)
    throw std::runtime_error("torus requires native vertex Cartoon");
  if (t.norm && !t.family &&
      ((t.b + t.db > 0 && photons->mu_min + photons->nmu * photons->dmu < 0.5) ||
       (t.b - t.db < 0 && photons->mu_min >= 0)))
    throw std::runtime_error("Boltzmann hemisphere excludes launch");
  const auto b = pack->pmesh->mb_indcs;
  pack->pmb->mb_size.sync_host();
  auto size = pack->pmb->mb_size.h_view;
  auto state = create_mirror(pack->pz4c->u0);
  Kokkos::deep_copy(state, 0.);
  for (int m = 0; m < pack->nmb_thispack; ++m) {
    for (int j = 0; j < v.n2; ++j)
      for (int i = 0; i < v.n1; ++i) {
        const auto f = t.Eval(size(m).x1min + (i - v.is) * size(m).dx1,
                              size(m).x2min + (j - v.js) * size(m).dx2);
        const auto a = z4c_irisk::SymmetricTensorFromPhysicalCartesian<
            z4c_irisk::AdmMap::half_rho_z_suppressed_y_v2>(
            std::array<double, 6>{f[1], f[2], f[3], f[4], f[5], f[6]});
        for (int k = 0; k < v.n3; ++k) {
          using Z = z4c::Z4c;
          state(m, Z::I_Z4C_CHI, k, j, i) =
              std::pow(f[0], pack->pz4c->opt.chi_psi_power);
          state(m, Z::I_Z4C_ALPHA, k, j, i) = 1;
          state(m, Z::I_Z4C_GXX, k, j, i) = state(m, Z::I_Z4C_GYY, k, j, i) =
              state(m, Z::I_Z4C_GZZ, k, j, i) = 1;
          for (int n = 0; n < 6; ++n)
            state(m, Z::I_Z4C_AXX + n, k, j, i) = a[n] * std::pow(f[0], -6);
        }
      }
  }
  Kokkos::deep_copy(pack->pz4c->u0, state);
  pack->pz4c->ApplyVertexAxisRegularity(pack->pz4c->u0, 0, "initial_data");
  pack->pz4c->ReconstructAxisParityGhosts();
  pack->pz4c->Z4cToADM(pack);
  // The family is known in closed form, so the map is fitted to its own
  // projection and the projection repeated on the fitted map. The map reads the
  // energy state. The angular-momentum state keeps the energy projection on the final
  // map in its energy array, pinned for the problem generator's consumers, and receives
  // one weighted fill of u on that map.
  const int passes = photons->adaptive ? pin->GetOrAddInteger("boltzmann", "map_passes", 3) : 0;
  const auto energy = photons->Energy();
  FillPhotons(t, pack, false, energy);
  for (int pass = 0; pass < passes; ++pass) {
    photons->BuildMap(pack->pmesh->time);
    photons->AdaptMap(pack->pmesh->time, 0);
    photons->BuildMap(pack->pmesh->time);
    FillPhotons(t, pack, false, energy);
  }
  if (photons->conserve_j) {
    FillPhotons(t, pack, true, photons->u);
    photons->PinEnergyState();
  }
}

namespace {
void FillPhotons(const Torus& t, MeshBlockPack* pack, bool weighted,
                 DvceArray5D<Real> target) {
  auto* photons = pack->pboltzmann;
  const auto b = pack->pmesh->mb_indcs;
  auto size = pack->pmb->mb_size.h_view;
  auto metric = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    pack->padm->u_adm);
  auto u = create_mirror(target);
  Kokkos::deep_copy(u, 0.);
  if (weighted && photons->transport_order != 4)
    throw std::runtime_error("the angular-momentum fill needs FV4");
  std::vector<double> mass(photons->nang), moment(photons->nang), band, sector, edges, turns;
  if (t.family) FamilyBins(t, *photons, band, sector, {}, {}, weighted);
  for (int m = 0; m < pack->nmb_thispack; ++m) {
    for (int j = b.js - 1; j <= b.je + 1; ++j)
      for (int i = b.is - 1; i <= b.ie + 1; ++i) {
        const double rc = size(m).x1min + (i - b.is + 0.5) * size(m).dx1;
        const double zc = size(m).x2min + (j - b.js + 0.5) * size(m).dx2;
        const int nq = photons->transport_order == 4 ? 2 : 1;
        for (int kz = 0; kz < nq; ++kz)
          for (int kr = 0; kr < nq; ++kr) {
            const double rho = rc + (nq == 1 ? 0 : (kr - 0.5) * size(m).dx1 / std::sqrt(3.));
            const double z = zc + (nq == 1 ? 0 : (kz - 0.5) * size(m).dx2 / std::sqrt(3.));
            const double e = t.Envelope(rho, z);
            if (!e) continue;
            double psi4 = nq == 2 ? std::pow(t.Eval(rho, z)[0], 4)
                                  : metric(m, adm::ADM::I_ADM_GZZ, 0, j, i);
            if (t.family) {
              if (photons->adaptive) {
                photons->MapEdges(rho, z, edges);
                photons->SectorEdges(rho, z, turns);
                FamilyBins(t, *photons, band, sector, edges, turns, weighted);
              }
              // Energy: e rho psi^6. Angular momentum: times |xi| = |rho| psi^2,
              // written even in rho, e rho^2 psi^8.
              const double scale =
                  (weighted ? e * rho * rho * psi4 * psi4 : e * rho * std::pow(psi4, 1.5)) /
                  (nq * nq * photons->dmu * photons->dpsi);
              for (int n = 0; n < photons->nang; ++n)
                u(m, n, 0, j, i) +=
                    scale * band[n / photons->npsi] * sector[n % photons->npsi];
              continue;
            }
            double radius = rho * std::sqrt(psi4);
            if (!(std::pow((std::abs(t.b) + t.db) / radius, 2) + t.nu * t.nu < 1))
              throw std::runtime_error("infeasible torus on cell metric");
            // The impact band on the bins of this point: uniform, or the edges of the
            // adaptive map (a mapped turn need not start at zero: add the periodic images).
            const bool mapped = photons->adaptive;
            if (mapped) {
              photons->MapEdges(rho, z, edges);
              photons->SectorEdges(rho, z, turns);
            }
            auto low = [&](int n) {
              return mapped ? edges[n / photons->npsi]
                            : photons->mu_min + n / photons->npsi * photons->dmu;
            };
            auto wide = [&](int n) {
              return mapped ? edges[n / photons->npsi + 1] - edges[n / photons->npsi]
                            : photons->dmu;
            };
            auto share = [&](int n, bool w) {
              if (!mapped)
                return BinMass(t, radius, low(n), photons->dmu, n % photons->npsi * photons->dpsi,
                               photons->dpsi, w);
              const int s = n % photons->npsi;
              double value = 0;
              for (int image = -1; image <= 1; ++image)
                value += BinMass(t, radius, low(n), wide(n), turns[s] + 2 * M_PI * image,
                                 turns[s + 1] - turns[s], w);
              return value;
            };
            double sum = 0, first = 0, second = 0;
            for (int n = 0; n < photons->nang; ++n) {
              double lo = low(n);
              double center = mapped ? radius * (lo + 0.5 * wide(n))
                                     : radius * (lo + 0.5 * photons->dmu);
              mass[n] = share(n, false);
              sum += mass[n];
              first += center * mass[n];
              second += center * center * mass[n];
            }
            if (!(sum > 0 && second / sum > std::pow(first / sum, 2)))
              throw std::runtime_error("unresolved launch impact band");
            double mean = first / sum, slope = (t.b - mean) / (second / sum - mean * mean);
            // Angular momentum: each bin holds its energy times |xi| = rho psi^2 times the
            // launch mean of |mu| over the bin.
            if (weighted)
              for (int n = 0; n < photons->nang; ++n)
                moment[n] = mass[n] > 0 ? radius * share(n, true) / mass[n] : 0;
            for (int n = 0; n < photons->nang; ++n) {
              double impact = mapped ? radius * (low(n) + 0.5 * wide(n))
                                     : radius * (photons->mu_min +
                                                 (n / photons->npsi + 0.5) * photons->dmu);
              double projected = mass[n] * (1 + slope * (impact - mean)) / sum;
              if (projected < 0)
                throw std::runtime_error("negative moment-fit bin; refine the sky");
              if (weighted)
                u(m, n, 0, j, i) += e * rho * std::pow(psi4, 1.5) * projected * moment[n] /
                                    (nq * nq * photons->dmu * photons->dpsi);
              else
                u(m, n, 0, j, i) += e * rho * std::pow(psi4, 1.5) * projected /
                                    (nq * nq * photons->dmu * photons->dpsi);
            }
          }
      }
  }
  Kokkos::deep_copy(target, u);
}
}  // namespace

void AuditPhotonTorus(MeshBlockPack* pack, ParameterInput* pin) {
  std::string prefix = pin->GetOrAddString("problem", "torus_audit_prefix", "");
  if (prefix.empty()) return;
  if (pack->pboltzmann->adaptive)
    throw std::runtime_error("the torus audit integrates uniform cosine bins");
  auto sz = pack->pmb->mb_size.h_view;
  auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                               pack->pz4c->u_adm_native);
  auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                               pack->pz4c->u_con);
  HostArray5D<Real> vertex_source;
  if (pack->ptmunu)
    vertex_source = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                        pack->ptmunu->u_tmunu);
  auto mom = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                 pack->pboltzmann->moments);
  // The energy state (recovered from the angular-momentum state when that is evolved).
  auto u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                               pack->pboltzmann->Energy());
  const auto& v = pack->pz4c->layout;
  const auto& b = pack->pmesh->mb_indcs;
  std::string rank = std::to_string(global_variable::my_rank);
  std::ofstream vertex(prefix + ".vertices." + rank),
      cell(prefix + ".cells." + rank);
  vertex << "# rho z psi4 Krr Krz Krp Kzz Kzp Kpp H M_r M_z M_p Srr Srz Srp "
            "Szz Szp Spp E Sr Sz Sp\n"
         << std::setprecision(17);
  cell << "# rho z E S_r S_z S_p occupied_mu effective_mu S_zz S_pp U_energy "
          "U_spin moment_error\n"
       << std::setprecision(17);
  auto* p = pack->pboltzmann;
  auto cc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                pack->padm->u_adm);
  // Independent sky quadrature in the code frame (rho,z,positive physical Y).
  // Integrate the raw ordinates without using Boltzmann::weights or moments.
  std::vector<std::array<double, 10>> weights(p->nang);
  for (int n = 0; n < p->nang; ++n) {
    for (int l = 0; l < 8; ++l)
      for (int k = 0; k < 8; ++k) {
        double mu = p->mu_min + (n / p->npsi + (1 + q[l]) / 2) * p->dmu;
        double ang = (n % p->npsi + (1 + q[k]) / 2) * p->dpsi;
        double x = std::sqrt(1 - mu * mu) * std::cos(ang),
               z = std::sqrt(1 - mu * mu) * std::sin(ang);
        std::array<double, 10> integrand{x * x,   x * z, x * mu, z * z, z * mu,
                                         mu * mu, 1,     x,      z,     mu};
        for (int a = 0; a < 10; ++a)
          weights[n][a] += wt[k] * wt[l] * integrand[a] * p->dmu * p->dpsi / 4;
      }
  }
  for (int m = 0; m < pack->nmb_thispack; ++m) {
    for (int j = v.js; j <= v.je; ++j)
      for (int i = v.is; i <= v.ie; ++i) {
        vertex << sz(m).x1min + (i - v.is) * sz(m).dx1 << ' '
               << sz(m).x2min + (j - v.js) * sz(m).dx2 << ' '
               << a(m, adm::ADM::I_ADM_PSI4, v.ks, j, i);
        for (int n = 0; n < 6; ++n)
          vertex << ' ' << a(m, adm::ADM::I_ADM_KXX + n, v.ks, j, i);
        vertex << ' ' << c(m, z4c::Z4c::I_CON_H, v.ks, j, i);
        for (int n = 0; n < 3; ++n)
          vertex << ' ' << c(m, z4c::Z4c::I_CON_MX + n, v.ks, j, i);
        for (int l = 0; l < 10; ++l)
          vertex << ' '
                 << (pack->ptmunu ? vertex_source(m, l, v.ks, j, i) : 0.0);
        vertex << '\n';
      }
    for (int j = b.js; j <= b.je; ++j)
      for (int i = b.is; i <= b.ie; ++i) {
        cell << sz(m).x1min + (i - b.is + 0.5) * sz(m).dx1 << ' '
             << sz(m).x2min + (j - b.js + 0.5) * sz(m).dx2;
        for (int n = 6; n < 10; ++n) cell << ' ' << mom(m, n, 0, j, i);
        int occupied = 0;
        double sum = 0, square = 0;
        std::array<double, 10> integrated{};
        for (int h = 0; h < p->nmu; ++h) {
          double band = 0;
          for (int k = 0; k < p->npsi; ++k) {
            int n = h * p->npsi + k;
            double ordinate = u(m, n, 0, j, i);
            band += ordinate;
            if (ordinate != 0)
              for (int a = 0; a < 10; ++a)
                integrated[a] += ordinate * weights[n][a];
          }
          occupied += (band > 0);
          sum += band;
          square += band * band;
        }
        double r = sz(m).x1min + (i - b.is + 0.5) * sz(m).dx1;
        double scale = std::sqrt(cc(m, adm::ADM::I_ADM_GZZ, 0, j, i));
        double err = 0;
        if (integrated[6] > 0)
          for (int l = 0; l < 10; ++l) {
            double tensor_scale = l < 6 ? scale * scale : (l == 6 ? 1 : scale);
            double from_native =
                mom(m, l, 0, j, i) * r * std::pow(scale, 3) / tensor_scale;
            err = std::max(
                err, std::abs(from_native - integrated[l]) / integrated[6]);
          }
        cell << ' ' << occupied << ' ' << (square ? sum * sum / square : 0)
             << ' ' << mom(m, 3, 0, j, i) << ' ' << mom(m, 5, 0, j, i) << ' '
             << integrated[6] << ' ' << r * scale * integrated[9] << ' ' << err
             << '\n';
      }
  }
  if (!vertex || !cell) throw std::runtime_error("writing torus audit failed");
}
