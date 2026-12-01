// Convergence of the K -> E converter of the angular-momentum Boltzmann state
// (src/boltzmann/angular_momentum.hpp; design 2.2, prototype
// docs/design/jcons_verification/kq.py, 'two-step').
//
// Coordinates (rho, z, xi) with cells of width h in all three and one hemisphere
// xi in [0, 1] (N bands, mu = 0 at xi = 0). The state is the cell mean of
// k = |M(xi)| X(rho, z) e with X = rho s(rho, z) > 0 the Killing norm, M the latitude
// map and e the energy density per xi (Jacobian included). Ghost cells across the
// axis hold the even copy, as the code's axis continuation does. The converter uses
// the production helpers: point-to-mean of the smooth factor W_hat from its xi-mean
// at the cell centre (4-point Gauss, as the map table slot), the step-1 quotient, and
// the tabulated weighted quartic inversions in rho and in xi.
//
// Variants: "outflow" ends the data at the last interior cell in rho and at both z ends
// (one-sided step-1 differences, clamped radial stencils with offsets 3 and 4), as at
// outflow mesh boundaries; "retrograde" and "both" lay the same hemisphere out on
// mu_min = -1 grids (mirror-symmetric data), which must reproduce the prograde energy.
// A last check runs the bounded latitude limiter on an under-resolved beam, and the
// axis reconstruction (centred across the axis on the ghost quotients, against the
// previous one-sided one) on rings near the axis.
//
// Build (host only, no Kokkos):
//   c++ -O2 -std=c++17 -I tst/unit/boltzmann/shim -I src \
//       tst/unit/boltzmann/angular_momentum_converter.cpp -o converter && ./converter
// The CMake unit-test build also compiles it against the real athena.hpp.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "boltzmann/angular_momentum.hpp"

namespace {
namespace am = boltzmann::angular_momentum;

constexpr double g5x[5] = {-0.9061798459386640, -0.5384693101056831, 0.0,
                           0.5384693101056831, 0.9061798459386640};
constexpr double g5w[5] = {0.2369268850561891, 0.4786286704993665, 0.5688888888888889,
                           0.4786286704993665, 0.2369268850561891};
constexpr double g4x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563,
                           0.8611363115940526};
constexpr double g4w[4] = {0.3478548451374539, 0.6521451548625461, 0.6521451548625461,
                           0.3478548451374539};

struct Case {
  std::string kind;  // uniform, map (fixed pole cap), map_x (position-dependent map),
                     // beam (uniform map, narrow compact beam in mu around `centre`),
                     // axis_ring (uniform map, ring of radial half-width `width` at
                     // rho = `centre`, near the axis)
  double rotate;     // net rotation term rho mu |rho| (kink in the axis continuation)
  // Part odd under the axis mirror psi -> pi - psi (a net radial momentum), even in signed
  // rho: asym rho^2 h. The test has one sector; its axis ghosts hold the mirrored
  // sector, i.e. the same field with -asym, which K's |E| produces at rho < 0.
  double centre = 0.5;
  double width = 0.05;
  double asym = 0;

  double Pole(double rho, double z) const {
    return kind == "map_x" ? 0.25 + 0.15 * std::sin(2 * z) + 0.1 * rho * rho : 0.25;
  }
  // mu = M(xi) and dM/dxi; the base latitude map of momentum_map.hpp.
  double M(double rho, double z, double xi) const {
    if (kind == "uniform" || kind == "beam" || kind == "axis_ring") return xi;
    const double p = Pole(rho, z), x = 1 - xi;
    return 1 - x * x * std::sqrt((1 + p * p) / (x * x + p * p));
  }
  double Mp(double rho, double z, double xi) const {
    if (kind == "uniform" || kind == "beam" || kind == "axis_ring") return 1;
    const double p = Pole(rho, z), x = 1 - xi, k = 1 + p * p, r2 = x * x + p * p;
    return std::sqrt(k / r2) * x * (r2 + p * p) / r2;
  }
  double S(double rho, double z) const {
    return 1 + 0.3 * rho * rho + 0.2 * std::sin(1.7 * z + 0.3);
  }
  // Energy per mu, odd in signed rho (the stencil's convention), with an optional
  // rotating part.
  double Emu(double rho, double z, double mu) const {
    if (kind == "beam") {
      // Half-width 0.1 in mu, (1 - x^2)^6 (the ring family's profile).
      const double x = (mu - centre) / 0.1, profile = std::fabs(x) < 1 ? 1 - x * x : 0;
      return rho * std::exp(-0.7 * rho * rho) * (1.2 + 0.5 * std::sin(1.3 * z + 0.4)) *
             std::pow(profile, 6);
    }
    if (kind == "axis_ring") {
      const double x = (std::fabs(rho) - centre) / width;
      return rho * std::exp(-x * x) * (1.2 + 0.5 * std::sin(1.3 * z + 0.4)) *
             (1 + 0.6 * mu + 0.4 * mu * mu);
    }
    const double g = (1.2 + 0.5 * std::sin(1.3 * z + 0.4)) *
                     (1 + 0.6 * mu + 0.4 * mu * mu - 0.3 * mu * mu * mu) *
                     std::exp(-0.7 * rho * rho) * (1 + 0.3 * rho * rho * mu);
    const double odd = asym * rho * rho * (1.1 + 0.4 * std::cos(0.9 * z)) *
                       std::exp(-0.5 * rho * rho) * (1 + 0.3 * mu);
    return rho * g * (1 + rotate * mu * std::fabs(rho)) + odd;
  }
  double E(double rho, double z, double xi) const {
    return Emu(rho, z, M(rho, z, xi)) * Mp(rho, z, xi);
  }
  double K(double rho, double z, double xi) const {
    return std::fabs(M(rho, z, xi)) * std::fabs(rho * S(rho, z)) * std::fabs(E(rho, z, xi));
  }
  // The smooth factor of the weight, without sqrt(g_yy)-like factor: |M| / xi_h.
  double Ratio(double rho, double z, double xi) const {
    return std::fabs(M(rho, z, xi)) / xi;
  }
};

struct Errors {
  double deep, axis, axis_rel, cell1, mu0, pole, corner, l1, ends, limited, peak;
  double total, exact_total;     // sums of v and of the exact energy
  double plain_total, plain_l1;  // the same for max(high, 0)
};

// Band layout: one hemisphere of n bands, prograde (mu_min = 0), retrograde (mu_min = -1)
// or both (2n bands, mu_min = -1). Data are mirror-symmetric in mu.
struct Layout {
  int hemispheres;
  double mu_min;
};

// n cells of width h = 1 / n in rho and z (n / 2 in z), `bands` bands of width 1 / bands
// per hemisphere (default n). energy receives v (rho, z, band) when given.
// Radial inversion next to the axis: centred across it on the step-1 quotients of the
// axis ghost columns (symmetric, production) or one-sided over cells 0-4 (the previous
// treatment, kept as the reference).
Errors Run(const Case& c, int n, bool outflow = false, Layout layout = {1, 0},
           std::vector<double>* energy = nullptr, int bands = 0, bool symmetric = true) {
  const int g = 3, nz = n / 2 > 4 ? n / 2 : 4;
  const int nb = bands > 0 ? bands : n;
  const int ni = n + 2 * g, nj = nz + 2 * g;
  const double h = 1.0 / n, hx = 1.0 / nb;
  // A beam has kinks: integrate it on sub-intervals in xi.
  const int pieces = c.kind == "beam" ? 16 : 1;
  auto at = [&](int i, int j, int b) { return (static_cast<size_t>(i) * nj + j) * nb + b; };
  auto rho_lo = [&](int i) { return h * (i - g); };
  auto z_lo = [&](int j) { return 0.1 + h * (j - g); };
  std::vector<double> u(ni * nj * nb), exact(ni * nj * nb);
  for (int i = 0; i < ni; ++i)
    for (int j = 0; j < nj; ++j)
      for (int b = 0; b < nb; ++b) {
        double sk = 0, se = 0;
        for (int a = 0; a < 5; ++a)
          for (int q = 0; q < 5; ++q)
            for (int piece = 0; piece < pieces; ++piece)
              for (int r = 0; r < 5; ++r) {
                const double rho = rho_lo(i) + 0.5 * h * (1 + g5x[a]);
                const double z = z_lo(j) + 0.5 * h * (1 + g5x[q]);
                const double xi = hx * (b + (piece + 0.5 * (1 + g5x[r])) / pieces);
                const double w = g5w[a] * g5w[q] * g5w[r] / (8 * pieces);
                sk += w * c.K(rho, z, xi);
                se += w * c.E(rho, z, xi);
              }
        u[at(i, j, b)] = sk;
        exact[at(i, j, b)] = se;
      }
  // W_hat point value: xi-mean of |M| / xi_h at the cell centre (4-point Gauss, the
  // map slot) times the smooth spatial factor s (sqrt(g_yy) in the code).
  std::vector<double> point(ni * nj * nb), what(ni * nj * nb, 1.0);
  for (int i = 0; i < ni; ++i)
    for (int j = 0; j < nj; ++j)
      for (int b = 0; b < nb; ++b) {
        const double rho = rho_lo(i) + 0.5 * h, z = z_lo(j) + 0.5 * h;
        double mean = 0;
        for (int q = 0; q < 4; ++q)
          mean += 0.5 * g4w[q] * c.Ratio(rho, z, hx * b + 0.5 * hx * (1 + g4x[q]));
        point[at(i, j, b)] = mean * c.S(rho, z);
      }
  // Every radial column, as the code: the outermost ones use the second difference one
  // cell inward.
  for (int i = 0; i < ni; ++i)
    for (int j = 1; j < nj - 1; ++j)
      for (int b = 0; b < nb; ++b) {
        const int ic = i < 1 ? 1 : (i > ni - 2 ? ni - 2 : i);
        const double radial2 =
            point[at(ic - 1, j, b)] - 2 * point[at(ic, j, b)] + point[at(ic + 1, j, b)];
        what[at(i, j, b)] = am::PointToMean(point[at(i, j, b)], point[at(i, j, b)] + radial2 / 2,
                                            point[at(i, j, b)] + radial2 / 2,
                                            point[at(i, j - 1, b)], point[at(i, j + 1, b)]);
      }
  // The full band layout: band B holds the data of band position FromEquator(B).
  const int hemi = nb, nfull = layout.hemispheres * nb;
  auto position = [&](int band) { return am::FromEquator(band, hemi, layout.mu_min); };
  auto U = [&](int i, int j, int band) { return u[at(i, j, position(band))]; };
  auto What = [&](int i, int j, int band) { return what[at(i, j, position(band))]; };
  // Data ranges: all cells, or (outflow) the interior in rho beyond the axis and in z.
  const int rho_hi = outflow ? g + n - 1 : ni - 2, z_first = outflow ? g : 1,
            z_last = outflow ? g + nz - 1 : nj - 2;
  // Step 1 (the axis cell uses the even ghost; latitude differences per hemisphere in
  // band order, as the code).
  std::vector<double> weighted(static_cast<size_t>(ni) * nj * nfull, 0.0);
  auto wat = [&](int i, int j, int band) { return (static_cast<size_t>(i) * nj + j) * nfull + band; };
  auto p0 = [&](int i, int j, int band) { return U(i, j, band) / What(i, j, band); };
  // From the second axis ghost column (global -2), which the symmetric stencil reads.
  for (int i = 1; i <= rho_hi; ++i)
    for (int j = z_first; j <= z_last; ++j)
      for (int band = 0; band < nfull; ++band) {
        const int k = band % hemi;
        const bool rho_end = i + 1 > rho_hi, z_low = j - 1 < z_first, z_high = j + 1 > z_last;
        const double dw[3] = {
            am::EndAwareDifference([&](int o) { return What(i + o, j, band); }, false, rho_end),
            am::EndAwareDifference([&](int o) { return What(i, j + o, band); }, z_low, z_high),
            am::EndAwareDifference([&](int o) { return What(i, j, band + o); }, k == 0,
                                   k == hemi - 1)};
        const double dp[3] = {
            am::EndAwareDifference([&](int o) { return p0(i + o, j, band); }, false, rho_end),
            am::EndAwareDifference([&](int o) { return p0(i, j + o, band); }, z_low, z_high),
            am::EndAwareDifference([&](int o) { return p0(i, j, band + o); }, k == 0,
                                   k == hemi - 1)};
        weighted[wat(i, j, band)] = am::SmoothQuotient(U(i, j, band), What(i, j, band), dw, dp);
      }
  // Step 2: tabulated weighted inversions, rho (one-sided or centred across the axis, and
  // one-sided at the outer end) then xi (one hemisphere, mu = 0 at band 0). Stencils may
  // start up to two cells across the axis (signed positions).
  std::vector<double> radial(5 * 5 * n), band_c(5 * nb);
  for (int cell = 0; cell < n; ++cell)
    for (int o = 0; o < 5; ++o)
      if (cell - o >= -2) am::WeightedInverse(cell, cell - o, &radial[(cell * 5 + o) * 5]);
  for (int k = 0; k < nb; ++k)
    am::WeightedInverse(k, am::BandStencilStart(k, nb), &band_c[5 * k]);
  Errors e{};
  double scale_axis = 0;
  long limited = 0;
  if (energy) energy->assign(static_cast<size_t>(n) * nz * nfull, 0.0);
  for (int i = g; i < g + n; ++i)
    for (int j = g; j < g + nz; ++j)
      for (int band = 0; band < nfull; ++band) {
        const int global = i - g;
        // Radial data: ghosts (rho_hi + 1 = ni - 1) or the interior only (outflow).
        const int first = am::RadialStencilStart(i, global, symmetric ? g - 2 : g,
                                                 outflow ? g + n - 1 : ni - 1, symmetric);
        const double* cr = &radial[(global * 5 + (i - first)) * 5];
        const int b = position(band);
        auto quotient = [&](int p, int ii) {
          return weighted[wat(ii, j, am::BandFromEquator(band, p, hemi, layout.mu_min))];
        };
        double high, bounded;
        const double v = am::RecoverEnergy(quotient, cr, first, &band_c[5 * b], b, hemi, h, hx,
                                           high, bounded);
        const bool clipped = v != high;
        // The unlimited value, clipped at zero only (the previous positivity blend).
        const double plain = std::fmax(high, 0.0);
        e.plain_total += plain * h * h * hx;
        e.plain_l1 += std::fabs(plain - exact[at(i, j, b)]) * h * h * hx / layout.hemispheres;
        limited += clipped;
        if (energy) (*energy)[(static_cast<size_t>(i - g) * nz + (j - g)) * nfull + band] = v;
        const double err = std::fabs(v - exact[at(i, j, b)]);
        const int ri = i - g;
        e.l1 += err * h * h * hx / layout.hemispheres;
        e.total += v * h * h * hx;
        e.exact_total += exact[at(i, j, b)] * h * h * hx;
        e.peak = std::fmax(e.peak, std::fabs(exact[at(i, j, b)]));
        if (ri >= n / 4 && ri < 3 * n / 4 && b >= nb / 4 && b < 3 * nb / 4)
          e.deep = std::fmax(e.deep, err);
        if (ri == 0 && b >= 3 && b < nb - 3) {
          e.axis = std::fmax(e.axis, err);
          scale_axis = std::fmax(scale_axis, std::fabs(exact[at(i, j, b)]));
        }
        if (ri == 1 && b >= 3 && b < nb - 3) e.cell1 = std::fmax(e.cell1, err);
        if (ri >= n / 4 && ri < 3 * n / 4 && b == 0) e.mu0 = std::fmax(e.mu0, err);
        if (ri >= n / 4 && ri < 3 * n / 4 && b == nb - 1) e.pole = std::fmax(e.pole, err);
        if (ri == 0 && b == 0) e.corner = std::fmax(e.corner, err);
        // Outer radial column and z end rows (away from the axis and the latitude ends).
        if ((ri == n - 1 || j == g || j == g + nz - 1) && ri >= 2 && b >= nb / 4 &&
            b < 3 * nb / 4)
          e.ends = std::fmax(e.ends, err);
      }
  e.axis_rel = e.axis / scale_axis;
  e.limited = static_cast<double>(limited);
  return e;
}
}  // namespace

int main(int argc, char** argv) {
  // Optional argument "one-sided": run the order and layout checks with the previous
  // one-sided axis inversion (reference); default the production symmetric one.
  const bool mode = !(argc > 1 && std::string(argv[1]) == "one-sided");
  std::printf("axis treatment for the order checks: %s\n", mode ? "symmetric" : "one-sided");
  const int sizes[4] = {16, 32, 64, 128};
  Case asym_plus{"uniform", 0}, asym_minus{"uniform", 0}, asym_map{"map_x", 1};
  asym_plus.asym = 0.5;
  asym_minus.asym = -0.5;
  asym_map.asym = 0.5;
  const Case cases[7] = {{"uniform", 0}, {"uniform", 1}, {"map", 0}, {"map_x", 0},
                         asym_plus,      asym_minus,     asym_map};
  const char* labels[7] = {"uniform", "uniform+rot", "map",          "map_x",
                           "uniform+asym", "uniform-asym", "map_x+rot+asym"};
  // Minimum order over the last refinement each region must reach. The axis cell
  // carries O(h^3) (step-1 O(h^4) divided by rho ~ h); its mean energy is itself O(h),
  // so the relative error there converges at second order. With a mapped latitude the
  // mu = 0 band is third order (the one-sided xi difference of W_hat in step 1 leaves
  // O(h^4), divided by xi_h ~ h in step 2).
  struct Region {
    const char* name;
    double Errors::*field;
    double required;
  };
  const Region regions[9] = {{"interior", &Errors::deep, 3.6},
                             {"axis cell", &Errors::axis, 2.7},
                             {"cell i=1", &Errors::cell1, 2.6},
                             {"mu=0 band", &Errors::mu0, 2.7},
                             {"pole band", &Errors::pole, 3.5},
                             {"axis&mu0", &Errors::corner, 2.7},
                             {"data ends", &Errors::ends, 2.7},
                             {"L1", &Errors::l1, 3.6},
                             {"axis rel", &Errors::axis_rel, 1.8}};
  // A net rotation (Case::rotate) continues across the axis as rho |rho| within a band (the
  // band label is the physical p_phi, the convention of the axis ghosts), a kink that the
  // centred stencil sees: the axis cell and cell 1 drop to second order (first relative),
  // L1 to third. The one-sided stencil never crosses the axis and keeps the orders above.
  const Region rotating[4] = {{"axis cell", &Errors::axis, 1.8},
                              {"cell i=1", &Errors::cell1, 1.8},
                              {"L1", &Errors::l1, 2.9},
                              {"axis rel", &Errors::axis_rel, 0.9}};
  bool ok = true;
  auto orders = [&](const char* label, const Errors (&e)[4], bool rot = false) {
    std::printf("case %s  N = 16 32 64 128\n", label);
    for (const auto& r : regions) {
      std::printf("  %-10s", r.name);
      for (int k = 0; k < 4; ++k) std::printf(" %9.2e", e[k].*r.field);
      std::printf("  order");
      double last = 0;
      for (int k = 0; k < 3; ++k) {
        last = std::log2(e[k].*r.field / (e[k + 1].*r.field));
        std::printf(" %5.2f", last);
      }
      double required = r.required;
      if (rot && mode)
        for (const auto& q : rotating)
          if (q.field == r.field) required = q.required;
      const bool pass = last >= required;
      ok = ok && pass;
      std::printf("%s\n", pass ? "" : "  FAIL");
    }
    std::printf("  limited bins %g %g %g %g\n", e[0].limited, e[1].limited, e[2].limited,
                e[3].limited);
  };
  for (int c = 0; c < 7; ++c) {
    Errors e[4];
    for (int k = 0; k < 4; ++k) e[k] = Run(cases[c], sizes[k], false, {1, 0}, nullptr, 0, mode);
    orders(labels[c], e, cases[c].rotate != 0);
  }
  // Outflow-ended data: one-sided step-1 differences at the outer rho column and both z
  // rows, clamped radial stencils (offsets 3 and 4).
  for (int c : {1, 3, 6}) {
    Errors e[4];
    for (int k = 0; k < 4; ++k) e[k] = Run(cases[c], sizes[k], true, {1, 0}, nullptr, 0, mode);
    orders((std::string(labels[c]) + " outflow").c_str(), e, cases[c].rotate != 0);
  }
  // Retrograde and two-hemisphere layouts of the same (mirror-symmetric) data must give
  // the prograde energy band by band (FromEquator, BandFromEquator, stencils per
  // hemisphere). The step-1 latitude differences change sign together, so the
  // agreement is to rounding.
  for (int c : {1, 3}) {
    const int n = 32;
    std::vector<double> pro, retro, both;
    Run(cases[c], n, true, {1, 0}, &pro, 0, mode);
    Run(cases[c], n, true, {1, -1}, &retro, 0, mode);
    Run(cases[c], n, true, {2, -1}, &both, 0, mode);
    double worst = 0, scale = 0;
    const size_t cells = pro.size() / n;
    for (size_t cell = 0; cell < cells; ++cell)
      for (int band = 0; band < n; ++band) {
        const double p = pro[cell * n + band];
        scale = std::fmax(scale, std::fabs(p));
        // Retrograde band B holds position n - 1 - B; both: bands n.. are prograde.
        worst = std::fmax(worst, std::fabs(retro[cell * n + (n - 1 - band)] - p));
        worst = std::fmax(worst, std::fabs(both[cell * 2 * n + (n - 1 - band)] - p));
        worst = std::fmax(worst, std::fabs(both[cell * 2 * n + n + band] - p));
      }
    const bool pass = worst <= 1e-12 * scale;
    ok = ok && pass;
    std::printf("case %s layouts: max |v - v_prograde| / max|v| = %.2e (retrograde, both)%s\n",
                labels[c], worst / scale, pass ? "" : "  FAIL");
  }
  // Under-resolved beam (half-width 0.1 in mu): the bounded limiter keeps the band sum
  // near the exact energy where the unlimited quartic overshoots; resolved bands are
  // left alone.
  for (double centre : {0.2, 0.5, 0.85})
    for (int bands : {6, 12, 24, 48}) {
      const Errors e = Run({"beam", 0, centre}, 16, true, {1, 0}, nullptr, bands, mode);
      const double bounded = e.total / e.exact_total - 1, plain = e.plain_total / e.exact_total - 1;
      const double l1 = e.l1 / e.exact_total, plain_l1 = e.plain_l1 / e.exact_total;
      // Thresholds from the 1D analysis of the same beam: within 30% at 6 bands (the
      // beam at mu0 = 0.2 straddles two bands), 10% at 12 and 1% from 24 bands on; the
      // L1 error never much above the unlimited one.
      const double bound = bands == 6 ? 0.3 : (bands == 12 ? 0.1 : 0.01);
      const bool pass = std::fabs(bounded) < bound && l1 <= 1.2 * plain_l1;
      ok = ok && pass;
      std::printf("beam mu0 %.2f bands %2d: energy %+.4f (unlimited %+.4f)  L1 %.4f "
                  "(unlimited %.4f)  limited %g%s\n",
                  centre, bands, bounded, plain, l1, plain_l1, e.limited, pass ? "" : "  FAIL");
    }
  // Rings near the axis, symmetric against one-sided: under-resolved in rho 1.6-3.2 cells
  // off the axis (half-width 0.05 = 0.8 cells at N = 16, 1.6 at N = 32), where the
  // one-sided quartic of the axis cell extrapolates from cells 1-4 and overshoots; and
  // profiles peaking 0-1 cells off the axis (centre and width in cells; centred on the
  // axis they are smooth, off it the test profile has a kink at the axis). Errors: max
  // |v - exact| over the axis cell and over cell 1 (bands 3 .. N - 4) relative to the
  // peak, and L1. Checks: the symmetric axis-cell error stays below 0.11 of the peak in
  // every case (one-sided: up to 0.44), the axis-cell and L1 errors are below the
  // one-sided ones on the under-resolved rings (N = 16) and the narrow axis-centred one,
  // and the L1 errors summed over all rings are below the one-sided sum.
  struct Ring { double centre, width; bool cells, under; };
  const Ring rings[] = {{0.1, 0.05, false, true}, {0.15, 0.05, false, true},
                        {0.2, 0.05, false, true}, {0, 0.8, true, true},
                        {0, 1.41, true, false},   {0, 1.6, true, false},
                        {1.0, 0.8, true, false},  {0.75, 0.8, true, false},
                        {0.5, 1.2, true, false}};
  std::printf("axis rings: axis-cell / cell-1 error over the peak, L1; symmetric | one-sided\n");
  double l1_sym = 0, l1_one = 0;
  for (const auto& r : rings)
    for (int n : {16, 32}) {
      const double unit = r.cells ? 1.0 / n : 1.0;
      Case c{"axis_ring", 0, r.centre * unit};
      c.width = r.width * unit;
      const Errors s = Run(c, n, true), o = Run(c, n, true, {1, 0}, nullptr, 0, false);
      l1_sym += s.l1;
      l1_one += o.l1;
      bool pass = s.axis <= 0.11 * s.peak;
      // Under-resolved: the physical-width rings at N = 16 (0.8 cells across), the narrow
      // axis-centred ring at every N.
      const bool under = r.under && (r.cells || n == 16);
      if (under) pass = pass && s.axis <= o.axis * (1 + 1e-12) && s.l1 <= o.l1 * (1 + 1e-12);
      ok = ok && pass;
      std::printf("  rho0 %.2f%s w %.2f%s N %2d:  %.4f / %.4f / %.2e  |  %.4f / %.4f / %.2e%s\n",
                  r.centre, r.cells ? "h" : "", r.width, r.cells ? "h" : "", n, s.axis / s.peak,
                  s.cell1 / s.peak, s.l1, o.axis / o.peak, o.cell1 / o.peak, o.l1,
                  pass ? "" : "  FAIL");
    }
  const bool sum_pass = l1_sym <= l1_one;
  ok = ok && sum_pass;
  std::printf("axis rings: summed L1 %.3e (one-sided %.3e)%s\n", l1_sym, l1_one,
              sum_pass ? "" : "  FAIL");
  // Weighted flux reconstruction (WeightedFace): the face value of k = t q from the five
  // weighted means of the transport's upwind stencils (cells face - 3 + side .. + 4, across
  // the axis for face <= 2 + side). Checks: exact for every quartic q (so for every
  // quintic k that vanishes at t = 0), including the stencils across the axis; the weights
  // tend to the plain FV4 ones (the integral-constrained quartic of k) far from the zero,
  // where the difference falls off as 1 / face.
  {
    const double plain[2][5] = {{2, -13, 47, 27, -3}, {-3, 27, 47, -13, 2}};
    double exact = 0, far[3] = {0, 0, 0};
    const int probes[3] = {16, 64, 256};
    for (int face = 1; face <= 256; ++face)
      for (int side = 0; side < 2; ++side) {
        const int first = face - 3 + side;
        Real c[5];
        if (!am::WeightedFace(face, first, c)) {
          ok = false;
          continue;
        }
        for (int l = 0; l < 5; ++l) {
          // q = (t - face + 0.3)^l; <t q> over [s, s + 1] by its antiderivative.
          const double shift = face - 0.3;
          auto moment = [&](double a) {  // integral of t (t - shift)^l dt at a
            const double x = a - shift;
            return std::pow(x, l + 2) / (l + 2) + shift * std::pow(x, l + 1) / (l + 1);
          };
          double value = 0, scale = 0;
          for (int r = 0; r < 5; ++r) {
            const double mean = moment(first + r + 1.) - moment(first + r);
            value += c[r] * mean;
            scale += std::fabs(c[r] * mean);
          }
          exact = std::max(exact, std::fabs(value - face * std::pow(0.3, l)) / scale);
        }
        for (int q = 0; q < 3; ++q)
          if (face == probes[q])
            for (int r = 0; r < 5; ++r)
              far[q] = std::max(far[q], std::fabs(c[r] - plain[side][r] / 60));
        if (face <= 3)
          std::printf("  face %d side %d: %9.5f %9.5f %9.5f %9.5f %9.5f\n", face, side, c[0], c[1],
                      c[2], c[3], c[4]);
      }
    const bool pass = exact < 1e-11 && far[0] < 0.04 && far[1] < far[0] / 3.5 &&
                      far[2] < far[1] / 3.5;
    ok = ok && pass;
    std::printf("weighted face reconstruction: quartic residual %.1e; |c - plain| at face 16 / 64 "
                "/ 256: %.2e %.2e %.2e%s\n", exact, far[0], far[1], far[2], pass ? "" : "  FAIL");
  }
  std::printf(ok ? "converter orders: PASS\n" : "converter orders: FAIL\n");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
