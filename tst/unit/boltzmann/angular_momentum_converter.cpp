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
// A last check runs the bounded latitude limiter on an under-resolved beam.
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
  double centre = 0.5;
  double width = 0.05;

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
    return rho * g * (1 + rotate * mu * std::fabs(rho));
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
Errors Run(const Case& c, int n, bool outflow = false, Layout layout = {1, 0},
           std::vector<double>* energy = nullptr, int bands = 0, bool radial_bound = true) {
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
  for (int i = 2; i <= rho_hi; ++i)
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
  // Step 2: tabulated weighted inversions, rho (interior data only, one-sided at the
  // axis and at the outer end) then xi (one hemisphere, mu = 0 at band 0).
  std::vector<double> radial(5 * 5 * n), band_c(5 * nb);
  for (int cell = 0; cell < n; ++cell)
    for (int o = 0; o < 5; ++o)
      if (cell - o >= 0) am::WeightedInverse(cell, cell - o, &radial[(cell * 5 + o) * 5]);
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
        const int first = am::RadialStencilStart(i, global, g, outflow ? g + n - 1 : ni - 1);
        const double* cr = &radial[(global * 5 + (i - first)) * 5];
        const int b = position(band);
        auto quotient = [&](int p, int ii) {
          return weighted[wat(ii, j, am::BandFromEquator(band, p, hemi, layout.mu_min))];
        };
        double high, bounded;
        // The radial bound next to the axis applies where the stencil starts at the axis.
        const int axis_cell = radial_bound && first == g ? global : -1;
        const double v = am::RecoverEnergy(quotient, cr, first, &band_c[5 * b], b, hemi, h, hx,
                                           high, bounded, axis_cell);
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

int main() {
  const int sizes[4] = {16, 32, 64, 128};
  const Case cases[4] = {{"uniform", 0}, {"uniform", 1}, {"map", 0}, {"map_x", 0}};
  const char* labels[4] = {"uniform", "uniform+rot", "map", "map_x"};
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
  bool ok = true;
  auto orders = [&](const char* label, const Errors (&e)[4]) {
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
      const bool pass = last >= r.required;
      ok = ok && pass;
      std::printf("%s\n", pass ? "" : "  FAIL");
    }
    std::printf("  limited bins %g %g %g %g\n", e[0].limited, e[1].limited, e[2].limited,
                e[3].limited);
  };
  for (int c = 0; c < 4; ++c) {
    Errors e[4];
    for (int k = 0; k < 4; ++k) e[k] = Run(cases[c], sizes[k]);
    orders(labels[c], e);
  }
  // Outflow-ended data: one-sided step-1 differences at the outer rho column and both z
  // rows, clamped radial stencils (offsets 3 and 4).
  for (int c : {1, 3}) {
    Errors e[4];
    for (int k = 0; k < 4; ++k) e[k] = Run(cases[c], sizes[k], true);
    orders((std::string(labels[c]) + " outflow").c_str(), e);
  }
  // Retrograde and two-hemisphere layouts of the same (mirror-symmetric) data must give
  // the prograde energy band by band (FromEquator, BandFromEquator, stencils per
  // hemisphere). The step-1 latitude differences change sign together, so the
  // agreement is to rounding.
  for (int c : {1, 3}) {
    const int n = 32;
    std::vector<double> pro, retro, both;
    Run(cases[c], n, true, {1, 0}, &pro);
    Run(cases[c], n, true, {1, -1}, &retro);
    Run(cases[c], n, true, {2, -1}, &both);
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
      const Errors e = Run({"beam", 0, centre}, 16, true, {1, 0}, nullptr, bands);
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
  // Rings near the axis (RecoverEnergy, axis_cell). Under-resolved in rho, 1.6-3.2 cells
  // off the axis (half-width 0.05 = 0.8 cells at N = 16): the one-sided radial quartic
  // of the axis cell overshoots and the radial bound caps it. Resolved profiles peaking
  // 0-2 cells off the axis (width in cells, as rings centred on it or 1 cell off): the
  // bound must leave them alone. In every case the axis-cell, cell-1 and L1 errors are
  // never above those without the bound.
  struct Ring { double centre, width; bool cells; };
  const Ring rings[] = {{0.1, 0.05, false}, {0.15, 0.05, false}, {0.2, 0.05, false},
                        {0, 0.8, true},     {0, 1.41, true},     {0, 1.6, true},
                        {1.0, 0.8, true},   {0.75, 0.8, true},   {0.5, 1.2, true}};
  for (const auto& r : rings)
    for (int n : {16, 32}) {
      const double unit = r.cells ? 1.0 / n : 1.0;
      Case c{"axis_ring", 0, r.centre * unit};
      c.width = r.width * unit;
      const Errors on = Run(c, n, true), off = Run(c, n, true, {1, 0}, nullptr, 0, false);
      const double tol = 1 + 1e-12;
      const bool pass = on.axis <= off.axis * tol && on.cell1 <= off.cell1 * tol &&
                        on.l1 <= off.l1 * tol;
      ok = ok && pass;
      std::printf("axis ring rho0 %.2f%s width %.2f%s N %3d: axis-cell error / peak %.4f "
                  "(no radial bound %.4f)  cell 1 %.4f (%.4f)  L1 %.3e (%.3e)%s\n",
                  r.centre, r.cells ? "h" : "", r.width, r.cells ? "h" : "", n, on.axis / on.peak,
                  off.axis / off.peak, on.cell1 / on.peak, off.cell1 / off.peak, on.l1, off.l1,
                  pass ? "" : "  FAIL");
    }
  std::printf(ok ? "converter orders: PASS\n" : "converter orders: FAIL\n");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
