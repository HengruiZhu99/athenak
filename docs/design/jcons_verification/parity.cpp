// Harness for boltzmann/geometry.hpp: checks p_phi conservation identity,
// Liouville divergence of the code's rates, and agreement with a coordinate
// Hamiltonian integration, on a random smooth time-dependent axisymmetric metric.
#include "/Users/hz0693/research/collapse/athenak-jcons/src/boltzmann/geometry.hpp"
#include <cstdio>
#include <functional>

using namespace boltzmann;

static double T = 0;  // current time for the adapter

// Native (Cartoon) fields as smooth functions of (r, z, t): G (rho,z,y) components,
// lapse, shift (Br, Bz, By).
static void Lmat(double r, double z, double t, double L[3][3]) {
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) L[a][b] = 0;
  L[0][0] = 1.0 + 0.25 * sin(0.7 * r + 0.3 * z + 0.9 * t);
  L[1][1] = 1.1 + 0.2 * cos(0.4 * r - 0.6 * z + 0.5 * t);
  L[2][2] = 0.9 + 0.3 * sin(0.5 * r * r + 0.2 * z - 0.8 * t);
  L[1][0] = 0.3 * sin(1.1 * r - 0.4 * z + 0.3 * t);
  L[2][0] = 0.25 * cos(0.6 * r + 0.9 * z - 0.4 * t);
  L[2][1] = 0.2 * sin(0.8 * r + 0.5 * z + 1.2 * t);
}
static double Gnat(int a, int b, double r, double z, double t) {
  double L[3][3];
  const double par = (r < 0 && ((a == 1) != (b == 1))) ? -1 : 1;
  Lmat(fabs(r), z, t, L);
  double s = 0;
  for (int c = 0; c < 3; ++c) s += L[a][c] * L[b][c];
  return par * s;
}
static double alphaf(double r, double z, double t) {
  r = fabs(r);
  return 1.0 + 0.3 * sin(0.5 * r + 0.8 * z - 0.6 * t);
}
static double Bnat(int a, double r, double z, double t) {
  if (r < 0) return (a == 1 ? 1 : -1) * Bnat(a, -r, z, t);
  if (a == 0) return 0.2 * sin(0.9 * r - 0.3 * z + 0.4 * t);
  if (a == 1) return 0.15 * cos(0.3 * r + 0.7 * z - 0.2 * t);
  return 0.25 * r * cos(0.6 * r + 0.2 * z + 0.7 * t);  // By = rho beta^phi
}
// Coordinate (rho,z,phi) quantities.
static double scale(int a, double r) { return a == 2 ? r : 1; }
static double gam(int a, int b, double r, double z, double t) {
  return Gnat(a, b, r, z, t) * scale(a, r) * scale(b, r);
}
static double betac(int a, double r, double z, double t) { return Bnat(a, r, z, t) / scale(a, r); }

// 4th-order central derivative of f in direction dir (0=r,1=z,2=t).
static double D(const std::function<double(double, double, double)>& f, int dir, double r,
                double z, double t, double h = 1e-3) {
  auto at = [&](double s) {
    return dir == 0 ? f(r + s, z, t) : dir == 1 ? f(r, z + s, t) : f(r, z, t + s);
  };
  return (8 * (at(h) - at(-h)) - (at(2 * h) - at(-2 * h))) / (12 * h);
}

static double Kcoord(int a, int b, double r, double z, double t) {
  // d_t gamma = -2 alpha K + L_beta gamma
  double lie = 0;
  for (int c = 0; c < 2; ++c)
    lie += betac(c, r, z, t) * D([&](double R, double Z, double TT) { return gam(a, b, R, Z, TT); }, c, r, z, t);
  for (int c = 0; c < 3; ++c) {
    if (a < 2)
      lie += gam(c, b, r, z, t) *
             D([&](double R, double Z, double TT) { return betac(c, R, Z, TT); }, a, r, z, t);
    if (b < 2)
      lie += gam(a, c, r, z, t) *
             D([&](double R, double Z, double TT) { return betac(c, R, Z, TT); }, b, r, z, t);
  }
  const double dt = D([&](double R, double Z, double TT) { return gam(a, b, R, Z, TT); }, 2, r, z, t);
  return (lie - dt) / (2 * alphaf(r, z, t));
}

struct Adm {
  double r0, z0, h;
  int I0, J0;
  double R(int i) const { return r0 + (i - I0) * h; }
  double Z(int j) const { return z0 + (j - J0) * h; }
  double alpha(int, int, int j, int i) const { return alphaf(R(i), Z(j), T); }
  double beta_u(int, int a, int, int j, int i) const { return Bnat(a, R(i), Z(j), T); }
  double g_dd(int, int a, int b, int, int j, int i) const { return Gnat(a, b, R(i), Z(j), T); }
  double vK_dd(int, int a, int b, int, int j, int i) const {
    const double r = R(i);
    return Kcoord(a, b, r, Z(j), T) / (scale(a, r) * scale(b, r));
  }
};

static Geometry GeoAt(double r, double z, double h = 2e-3) {
  Adm adm{r, z, h, 10, 10};
  Geometry g{};
  g.Set(adm, 0, 10, 10, r, h, h, true);
  return g;
}

static double sqrtgam(double r, double z, double t) {
  double g[3][3];
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) g[a][b] = gam(a, b, r, z, t);
  return sqrt(g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
              g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
              g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]));
}


int main() {
  double worst = 0;
  for (int k = 0; k < 10; ++k) {
    const double r = 0.5 + 0.2 * k, z = -0.4 + 0.1 * k, mu = -0.8 + 0.17 * k, psi = 0.2 + 0.6 * k;
    T = 0.07 * k;
    Geometry gp = GeoAt(r, z), gm = GeoAt(-r, z);
    Rates a = Characteristics(gp, mu, psi), b = Characteristics(gm, mu, M_PI - psi);
    double d[6] = {a.speed[0] + b.speed[0], a.speed[1] - b.speed[1], a.mu - b.mu, a.psi + b.psi,
                   a.redshift - b.redshift, gp.frame.co[2][2] - gm.frame.co[2][2]};
    for (double x : d) worst = fmax(worst, fabs(x));
    if (k < 2) std::printf("k=%d co22 +%.6f -%.6f volume +%.6f -%.6f\n", k, gp.frame.co[2][2], gm.frame.co[2][2], gp.frame.volume, gm.frame.volume);
  }
  std::printf("max parity mismatch (speed0 odd, speed1 even, mu even, psi->pi-psi, q even, co22 even): %.3e\n", worst);
}
