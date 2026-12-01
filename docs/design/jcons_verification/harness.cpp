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
  Lmat(r, z, t, L);
  double s = 0;
  for (int c = 0; c < 3; ++c) s += L[a][c] * L[b][c];
  return s;
}
static double alphaf(double r, double z, double t) {
  return 1.0 + 0.3 * sin(0.5 * r + 0.8 * z - 0.6 * t);
}
static double Bnat(int a, double r, double z, double t) {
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
  // --- Test A: identity r.mu = -mu (q + Gamma) ---
  std::printf("Test A: mu_dot + mu (q + Gamma)\n");
  double worst_disc = 0, worst_true = 0;
  for (int k = 0; k < 20; ++k) {
    const double r = 0.4 + 0.15 * k, z = -0.7 + 0.11 * k;
    T = 0.05 * k;
    const double mu = -0.9 + 0.09 * k, psi = 0.3 + 0.31 * k;
    Geometry g = GeoAt(r, z);
    Rates rt = Characteristics(g, mu, psi);
    const double gdisc = g.connection[2][2][2] + rt.speed[0] * g.connection[0][2][2] +
                         rt.speed[1] * g.connection[1][2][2];
    auto lnxi = [](double R, double Z, double TT) { return 0.5 * log(gam(2, 2, R, Z, TT)); };
    const double gtrue = D(lnxi, 2, r, z, T) + rt.speed[0] * D(lnxi, 0, r, z, T) +
                         rt.speed[1] * D(lnxi, 1, r, z, T);
    const double scaleq = fabs(mu) * (fabs(rt.redshift) + fabs(gdisc)) + 1e-300;
    worst_disc = fmax(worst_disc, fabs(rt.mu + mu * (rt.redshift + gdisc)) / scaleq);
    worst_true = fmax(worst_true, fabs(rt.mu + mu * (rt.redshift + gtrue)) / scaleq);
    // co[2][2] check
    const double xi = sqrt(gam(2, 2, r, z, T));
    if (fabs(g.frame.co[2][2] - xi) > 1e-14 * xi) std::printf("  co22 mismatch at k=%d\n", k);
    // mu = 0 exactly
    Rates r0 = Characteristics(g, 0.0, psi);
    if (r0.mu != 0) std::printf("  mu_dot(mu=0) = %g\n", r0.mu);
  }
  std::printf("  rel residual with discrete Gamma: %.3e\n", worst_disc);
  std::printf("  rel residual with exact Gamma   : %.3e (FD truncation)\n", worst_true);

  // --- Test C: Liouville divergence of the code's rates ---
  std::printf("Test C: phase-space divergence (should be ~0)\n");
  for (int k = 0; k < 6; ++k) {
    const double r = 0.6 + 0.3 * k, z = -0.3 + 0.2 * k, t0 = 0.1 * k;
    const double mu = -0.7 + 0.27 * k, psi = 0.5 + 0.9 * k;
    const double H = 2e-3;
    auto rates = [&](double R, double Z, double TT, double M, double P) {
      T = TT;
      Geometry g = GeoAt(R, Z);
      return Characteristics(g, M, P);
    };
    auto flux_r = [&](double R, double Z, double TT) {
      return sqrtgam(R, Z, TT) * rates(R, Z, TT, mu, psi).speed[0];
    };
    auto flux_z = [&](double R, double Z, double TT) {
      return sqrtgam(R, Z, TT) * rates(R, Z, TT, mu, psi).speed[1];
    };
    const double sg = sqrtgam(r, z, t0);
    const double dts = D(sqrtgam, 2, r, z, t0, H) / sg;
    const double dr = D(flux_r, 0, r, z, t0, H) / sg;
    const double dz = D(flux_z, 1, r, z, t0, H) / sg;
    auto dang = [&](int which) {
      auto f = [&](double s) {
        Rates q = which == 0 ? rates(r, z, t0, mu + s, psi) : rates(r, z, t0, mu, psi + s);
        return which == 0 ? q.mu : q.psi;
      };
      return (8 * (f(H) - f(-H)) - (f(2 * H) - f(-2 * H))) / (12 * H);
    };
    const double dmu = dang(0), dpsi = dang(1);
    const double q = rates(r, z, t0, mu, psi).redshift;
    const double div = dts + dr + dz + dmu + dpsi + 3 * q;
    std::printf("  k=%d terms: dt %.3e dr %.3e dz %.3e dmu %.3e dpsi %.3e 3q %.3e -> sum %.3e\n", k,
                dts, dr, dz, dmu, dpsi, 3 * q, div);
  }

  // --- Test D: compare to coordinate Hamiltonian integration ---
  std::printf("Test D: Characteristics ODE vs Hamiltonian geodesic\n");
  auto inv3 = [](const double g[3][3], double gi[3][3]) {
    const double det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
                       g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
                       g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
    gi[0][0] = (g[1][1] * g[2][2] - g[1][2] * g[2][1]) / det;
    gi[0][1] = (g[0][2] * g[2][1] - g[0][1] * g[2][2]) / det;
    gi[0][2] = (g[0][1] * g[1][2] - g[0][2] * g[1][1]) / det;
    gi[1][0] = gi[0][1];
    gi[1][1] = (g[0][0] * g[2][2] - g[0][2] * g[2][0]) / det;
    gi[1][2] = (g[0][2] * g[1][0] - g[0][0] * g[1][2]) / det;
    gi[2][0] = gi[0][2];
    gi[2][1] = gi[1][2];
    gi[2][2] = (g[0][0] * g[1][1] - g[0][1] * g[1][0]) / det;
  };
  auto Ham = [&](double r, double z, double t, const double p[3]) {
    double g[3][3], gi[3][3];
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) g[a][b] = gam(a, b, r, z, t);
    inv3(g, gi);
    double e2 = 0, bp = 0;
    for (int a = 0; a < 3; ++a) {
      bp += betac(a, r, z, t) * p[a];
      for (int b = 0; b < 3; ++b) e2 += gi[a][b] * p[a] * p[b];
    }
    return alphaf(r, z, t) * sqrt(e2) - bp;
  };
  // Hamiltonian state y = (r, z, p_r, p_z, p_phi); Characteristics state (r, z, mu, psi, ln eps)
  auto rhsH = [&](double t, const double y[5], double dy[5]) {
    const double p[3] = {y[2], y[3], y[4]};
    double g[3][3], gi[3][3];
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) g[a][b] = gam(a, b, y[0], y[1], t);
    inv3(g, gi);
    double e2 = 0;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) e2 += gi[a][b] * p[a] * p[b];
    const double eps = sqrt(e2), al = alphaf(y[0], y[1], t);
    for (int a = 0; a < 2; ++a) {
      double up = 0;
      for (int b = 0; b < 3; ++b) up += gi[a][b] * p[b];
      dy[a] = al * up / eps - betac(a, y[0], y[1], t);
    }
    auto Hr = [&](double R, double Z, double TT) { return Ham(R, Z, TT, p); };
    dy[2] = -D(Hr, 0, y[0], y[1], t, 1e-4);
    dy[3] = -D(Hr, 1, y[0], y[1], t, 1e-4);
    dy[4] = 0;
  };
  auto rhsC = [&](double t, const double y[5], double dy[5]) {
    T = t;
    Geometry g = GeoAt(y[0], y[1], 1e-3);
    Rates q = Characteristics(g, y[2], y[3]);
    dy[0] = q.speed[0];
    dy[1] = q.speed[1];
    dy[2] = q.mu;
    dy[3] = q.psi;
    dy[4] = q.redshift;
  };
  auto rk4 = [](auto& f, double t, double y[5], double dt) {
    double k1[5], k2[5], k3[5], k4[5], yt[5];
    f(t, y, k1);
    for (int i = 0; i < 5; ++i) yt[i] = y[i] + 0.5 * dt * k1[i];
    f(t + 0.5 * dt, yt, k2);
    for (int i = 0; i < 5; ++i) yt[i] = y[i] + 0.5 * dt * k2[i];
    f(t + 0.5 * dt, yt, k3);
    for (int i = 0; i < 5; ++i) yt[i] = y[i] + dt * k3[i];
    f(t + dt, yt, k4);
    for (int i = 0; i < 5; ++i) y[i] += dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  };
  for (int c = 0; c < 3; ++c) {
    const double r0 = 1.5 + 0.4 * c, z0 = 0.2 - 0.3 * c, mu0 = 0.6 - 0.5 * c, psi0 = 0.4 + 2.0 * c;
    T = 0;
    Geometry g0 = GeoAt(r0, z0);
    const double s = sqrt(1 - mu0 * mu0), n[3] = {s * cos(psi0), s * sin(psi0), mu0};
    double yH[5] = {r0, z0, 0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      double pa = 0;
      for (int b = a; b < 3; ++b) pa += g0.frame.co[a][b] * n[b];
      if (a < 2) yH[2 + a] = pa; else yH[4] = pa;
    }
    double yC[5] = {r0, z0, mu0, psi0, 0};
    const double tend = 0.8;
    const int N = 400;
    const double dt = tend / N;
    double drift = 0;
    for (int it = 0; it < N; ++it) {
      rk4(rhsH, it * dt, yH, dt);
      rk4(rhsC, it * dt, yC, dt);
      T = (it + 1) * dt;
      Geometry gc = GeoAt(yC[0], yC[1]);
      const double pphi = exp(yC[4]) * yC[2] * gc.frame.co[2][2];
      drift = fmax(drift, fabs(pphi - yH[4]) / fabs(yH[4]));
    }
    // Hamiltonian end state -> (mu, psi, eps)
    T = tend;
    Geometry ge = GeoAt(yH[0], yH[1]);
    double p[3] = {yH[2], yH[3], yH[4]}, nn[3];
    for (int a = 0; a < 3; ++a) {
      nn[a] = 0;
      for (int b = a; b < 3; ++b) nn[a] += ge.frame.inverse[a][b] * p[b];
    }
    const double eps = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
    const double muH = nn[2] / eps, psiH = atan2(nn[1], nn[0]);
    double dpsi = yC[3] - psiH;
    dpsi = remainder(dpsi, 2 * M_PI);
    std::printf("  case %d: dr %.2e dz %.2e dmu %.2e dpsi %.2e dlneps %.2e (lneps %.3f) pphi drift %.2e\n", c,
                yC[0] - yH[0], yC[1] - yH[1], yC[2] - muH, dpsi, yC[4] - log(eps), log(eps), drift);
  }
  return 0;
}
