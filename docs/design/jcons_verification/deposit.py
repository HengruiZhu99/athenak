"""Check the proposed K deposit of photon_torus FamilyBins/ProfileIntegral."""
import numpy as np
from fractions import Fraction
import sympy as sp

q = [-0.9602898564975363, -0.7966664774136267, -0.525532409916329, -0.1834346424956498,
     0.1834346424956498, 0.525532409916329, 0.7966664774136267, 0.9602898564975363]
wt = [0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.362683783378362,
      0.362683783378362, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763]


def profile(lo, hi, c, h, k, weighted):
    lo, hi = max(lo, c - h), min(hi, c + h)
    if hi <= lo:
        return 0.0
    s = 0.0
    for qi, wi in zip(q, wt):
        mu = (lo + hi + (hi - lo) * qi) / 2
        x = (mu - c) / h
        f = max(0.0, 1 - x * x) ** k
        s += wi * f * (abs(mu) if weighted else 1)
    return s * (hi - lo) / 2


m = sp.symbols('m')


def exact(lo, hi, c, h, k, weighted):
    lo, hi = max(lo, c - h), min(hi, c + h)
    if hi <= lo:
        return 0.0
    f = (1 - ((m - sp.Rational(c) ) / sp.Rational(h)) ** 2) ** k * (sp.Abs(m) if weighted else 1)
    # sign of mu constant on the clipped interval
    sgn = 1 if lo + hi > 0 else -1
    f = (1 - ((m - sp.nsimplify(c)) / sp.nsimplify(h)) ** 2) ** k * (sgn * m if weighted else 1)
    return float(sp.integrate(sp.expand(f), (m, sp.nsimplify(lo), sp.nsimplify(hi))))


worst = 0
rng = np.random.default_rng(1)
for k in range(3, 8):
    for trial in range(6):
        mu0 = rng.uniform(0.3, 0.7)
        dmu = rng.uniform(0.05, min(mu0, 1 - mu0) * 0.95)
        nmu_half = 7
        edges = np.linspace(-1, 1, 2 * nmu_half + 1)
        # random monotone mapped edges inside each hemisphere, keeping 0 fixed
        inner = np.sort(rng.uniform(-1, 0, nmu_half - 1))
        inner2 = np.sort(rng.uniform(0, 1, nmu_half - 1))
        edges = np.concatenate([[-1], inner, [0], inner2, [1]])
        for c in (mu0, -mu0):
            for weighted in (False, True):
                for b in range(len(edges) - 1):
                    lo, hi = round(edges[b], 6), round(edges[b + 1], 6)
                    cc, hh = round(c, 6), round(dmu, 6)
                    g = profile(lo, hi, cc, hh, k, weighted)
                    e = exact(lo, hi, cc, hh, k, weighted)
                    worst = max(worst, abs(g - e) / max(1e-300, abs(e) + 1e-14))
print("max rel error 8-pt Gauss vs exact (k=3..7, weighted |mu| and unweighted):", worst)

# Sum of |mu|-weighted bands over the hemisphere grid equals mu0 * total
for k in range(3, 8):
    mu0, dmu = 0.5, 0.2
    total = profile(-1, 1, 0, 1, k, False)
    edges = np.linspace(-1, 1, 15)
    for s in (1.0, 0.3):
        band = [(0.5 * (1 + s) * profile(edges[b], edges[b + 1], mu0, dmu, k, True) +
                 0.5 * (1 - s) * profile(edges[b], edges[b + 1], -mu0, dmu, k, True)) / (dmu * total)
                for b in range(14)]
        print(f"k={k} s={s}: sum of |mu|-weighted bands = {sum(band):.15f} (mu0={mu0}); "
              f"existing check |sum-1|>1e-12 -> {'throws' if abs(sum(band)-1)>1e-12 else 'passes'}")
