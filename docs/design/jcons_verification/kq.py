"""Convergence test of the K->E quotient (2.2) of the angular-momentum design.

Coordinates (rho, z, xi), uniform cells of width h in all three; one hemisphere xi in [0,1].
mu = M(xi; rho, z). State u = cell x band mean of k = |M| X e, X = rho s(rho^2, z) signed.
Target: cell x band mean of e (the xi-density, Jacobian dM/dxi included).
"""
import sys
import numpy as np

GN = 5
gx, gw = np.polynomial.legendre.leggauss(GN)
gx = 0.5 * gx
gw = 0.5 * gw


def base_map(xi, pole):
    # code: 1 - |mu| = B(1 - g), B(x) = x^2 sqrt((1+x0^2)/(x^2+x0^2)); here g = xi
    x = 1 - xi
    return 1 - x * x * np.sqrt((1 + pole ** 2) / (x * x + pole ** 2))


def base_map_d(xi, pole):
    x = 1 - xi
    k = 1 + pole ** 2
    r2 = x * x + pole ** 2
    return np.sqrt(k / r2) * x * (r2 + pole ** 2) / r2


class Case:
    def __init__(self, kind="uniform", rotate=0.0):
        self.kind = kind
        self.rotate = rotate  # coefficient of the rho*mu (angular momentum) term

    def pole(self, rho, z):
        if self.kind == "map_x":
            return 0.25 + 0.15 * np.sin(2 * z) + 0.1 * rho * rho
        return 0.25 + 0 * rho + 0 * z

    def M(self, rho, z, xi):
        if self.kind == "uniform":
            return xi + 0 * rho + 0 * z
        return base_map(xi, self.pole(rho, z))

    def Mp(self, rho, z, xi):
        if self.kind == "uniform":
            return 1 + 0 * xi + 0 * rho + 0 * z
        return base_map_d(xi, self.pole(rho, z))

    def s(self, rho, z):
        return 1 + 0.3 * rho * rho + 0.2 * np.sin(1.7 * z + 0.3)

    def X(self, rho, z):
        return rho * self.s(rho, z)

    def emu(self, rho, z, mu):
        # energy density per mu, odd in signed rho (rho * g(rho^2,z,mu)) when rotate=0.
        # rotate != 0 adds the generic angular-momentum term rho*mu*|rho| that the code's
        # same-band axis continuation turns into |rho| (see report).
        g = (1.2 + 0.5 * np.sin(1.3 * z + 0.4)) * (1 + 0.6 * mu + 0.4 * mu * mu - 0.3 * mu ** 3) \
            * np.exp(-0.7 * rho * rho) * (1 + 0.3 * rho * rho * mu)
        return rho * g * (1 + self.rotate * mu * np.abs(rho))

    def e(self, rho, z, xi):
        mu = self.M(rho, z, xi)
        return self.emu(rho, z, mu) * self.Mp(rho, z, xi)

    def k(self, rho, z, xi):
        # the transported state: |M| |xi| e with |xi| = |X|; ghost cells hold the even copy
        return np.abs(self.M(rho, z, xi)) * np.abs(self.X(rho, z)) * np.abs(self.e(rho, z, xi)) * 1.0

    def what(self, rho, z, xi):
        # smooth nonvanishing factor of w = rho * xi * what (signed rho)
        return self.s(rho, z) * self.M(rho, z, xi) / xi


def cell_means(f, ri, zi, bi, h):
    """means over [r0,r0+h]x[z0,z0+h]x[x0,x0+h] for 1D arrays of lower edges."""
    R = (ri[:, None] + h * (0.5 + gx[None, :]))  # (I,q)
    Z = (zi[:, None] + h * (0.5 + gx[None, :]))
    B = (bi[:, None] + h * (0.5 + gx[None, :]))
    out = np.zeros((len(ri), len(zi), len(bi)))
    for j in range(len(zi)):
        vals = f(R[:, :, None, None, None], Z[j][None, None, :, None, None],
                 B[None, None, None, :, :])  # (I,q,qz,B,qb)
        out[:, j, :] = np.einsum('iqpbr,q,p,r->ib', vals, gw, gw, gw)
    return out


def xi_mean_point(f, rc, zc, bi, h):
    """point value in (rho,z) at centres, xi-mean over bands."""
    B = (bi[:, None] + h * (0.5 + gx[None, :]))
    vals = f(rc[:, None, None, None], zc[None, :, None, None], B[None, None, :, :])
    return np.einsum('ijbq,q->ijb', vals, gw)


def dxi(A, axis=2):
    """undivided centred difference, one-sided 2nd order at both ends (hemisphere ends)."""
    A = np.moveaxis(A, axis, -1)
    D = np.empty_like(A)
    D[..., 1:-1] = A[..., 2:] - A[..., :-2]
    D[..., 0] = -3 * A[..., 0] + 4 * A[..., 1] - A[..., 2]
    D[..., -1] = 3 * A[..., -1] - 4 * A[..., -2] + A[..., -3]
    return np.moveaxis(D, -1, axis)


def dc(A, axis):
    """centred undivided difference; edges -> nan (need ghosts)."""
    A = np.moveaxis(A, axis, 0)
    D = np.full_like(A, np.nan)
    D[1:-1] = A[2:] - A[:-2]
    return np.moveaxis(D, 0, axis)


def fill(D, A, axis):
    """replace nan edge entries of an undivided centred difference by one-sided 2nd order."""
    A = np.moveaxis(A, axis, 0); D = np.moveaxis(D.copy(), axis, 0)
    D[0] = -3 * A[0] + 4 * A[1] - A[2]
    D[-1] = 3 * A[-1] - 4 * A[-2] + A[-3]
    return np.moveaxis(D, 0, axis)


def d2(A, axis):
    A = np.moveaxis(A, axis, 0)
    D = np.full_like(A, np.nan)
    D[1:-1] = A[2:] - 2 * A[1:-1] + A[:-2]
    return np.moveaxis(D, 0, axis)


def weighted_inverse_1d(P, h, axis):
    """Given P_i = <t q>_i on cells [i h,(i+1) h], i = 0..n-1 (t vanishes at 0), return <q>_i.
    Quartic fit over 5 cells (centred, shifted at the ends)."""
    P = np.moveaxis(P, axis, -1)
    n = P.shape[-1]
    out = np.empty_like(P)
    # exact moments: <t^(l+1)>_s and <t^l>_s in units of h (scale-free)
    def mom(a, p):
        return ((a + 1) ** (p + 1) - a ** (p + 1)) / (p + 1)
    for i in range(n):
        first = min(max(i - 2, 0), n - 5)
        S = list(range(first, first + 5))
        # local variable tau = t/h - (i+0.5); q = sum c_l tau^l. t = h (tau + i + 0.5)
        A = np.zeros((5, 5))
        for r, s in enumerate(S):
            a = s - (i + 0.5)
            for l in range(5):
                # <(tau + i + 0.5) tau^l> over [a,a+1]
                A[r, l] = mom(a, l + 1) + (i + 0.5) * mom(a, l)
        bvec = np.array([mom(-0.5, l) for l in range(5)])  # <tau^l> over own cell
        coef = np.linalg.solve(A.T, bvec)  # v_i = coef . (P_S / h)
        out[..., i] = sum(coef[r] * P[..., S[r]] for r in range(5)) / h
    return np.moveaxis(out, -1, axis)


def run(case, N, Nz=None):
    h = 1.0 / N
    Nz = Nz or max(N // 2, 4)
    ri = h * np.arange(-3, N + 3)      # i = -3 .. N+2 (index offset 3)
    zi = 0.1 + h * np.arange(-3, Nz + 3)
    bi = h * np.arange(0, N)
    rc, zc = ri + h / 2, zi + h / 2
    U = cell_means(case.k, ri, zi, bi, h)
    Etrue = cell_means(case.e, ri, zi, bi, h)  # signed e (odd copy in ghosts)
    # point X at centres (signed) and the spec's Mbar (point in x, xi-mean)
    Xc = case.X(rc[:, None], zc[None, :])
    Xbar = Xc + (d2(Xc, 0) + d2(Xc, 1)) / 24
    Mbar = xi_mean_point(lambda r, z, x: np.abs(case.M(r, z, x)), rc, zc, bi, h)
    Xb3 = Xbar[:, :, None]
    W = Mbar * Xb3 + (dc(Mbar, 0) * dc(Xb3, 0) + dc(Mbar, 1) * dc(Xb3, 1)) / 48
    # W from point-to-mean of P = Mbar X (correct for x-dependent maps)
    Pt = Mbar * Xc[:, :, None]
    W2 = Pt + (d2(Pt, 0) + d2(Pt, 1)) / 24
    Wexact = cell_means(lambda r, z, x: np.abs(case.M(r, z, x)) * case.X(r, z), ri, zi, bi, h)

    def spec(Wuse, iters=1, parity=False):
        Wf = np.nan_to_num(Wuse, nan=1.0)
        v = U / Wf
        for _ in range(iters):
            corr = fill(dc(Wf, 0), Wf, 0) * fill(dc(v, 0), v, 0) + fill(dc(Wf, 1), Wf, 1) * fill(dc(v, 1), v, 1) + dxi(Wf) * dxi(v)
            v = (U - corr / 48) / Wf
            if parity:
                for g in range(3):
                    v[g] = -v[5 - g]
        return v

    res = {}
    res["spec(2.2)"] = spec(W)
    res["spec, W=pt->mean(MX)"] = spec(W2)
    res["spec, W exact"] = spec(Wexact)
    res["2 iterations"] = spec(W2, 2, True)
    res["fixed point (60 it)"] = spec(W2, 60, True)
    # structure-aware: u -> P = <rho xi e> by FV4 quotient with smooth What; then 1D inversions
    Wh_pt = xi_mean_point(case.what, rc, zc, bi, h) * (rc[:, None, None] * 0 + 1)
    Wh = Wh_pt + (d2(Wh_pt, 0) + d2(Wh_pt, 1)) / 24
    p0 = U / Wh
    # rho*xi*e is even-smooth across the axis for this case's ghosts? use interior-only rho
    corr = dc(Wh, 0) * dc(p0, 0) + dc(Wh, 1) * dc(p0, 1) + dxi(Wh) * dxi(p0)
    P = (U - corr / 48) / Wh
    # axis: rho-difference at cell 0 needs the ghost; P = <rho xi e> is even there (u even, Wh even)
    Pin = P[3:3 + N]  # interior rho cells 0..N-1
    Q = weighted_inverse_1d(Pin, h, 0)
    Q = weighted_inverse_1d(Q, h, 2)
    full = np.full_like(U, np.nan)
    full[3:3 + N] = Q
    res["two-step (FV4 by What, weighted quartic)"] = full

    # F6: point-value route. k_c = u - sum d2 u/24 ; e_c = k_c / (|M(xi_c)| X_c) ; v = e_c + sum d2 e_c/24
    bc = bi + h / 2
    Mc = np.abs(case.M(rc[:, None, None], zc[None, :, None], bc[None, None, :]))
    wc = Mc * Xc[:, :, None]

    def d2one(A, axis, ends):
        """second difference; one-sided 4-point at the listed ends ('lo','hi') of the axis."""
        A = np.moveaxis(A, axis, 0)
        D = np.full_like(A, np.nan)
        D[1:-1] = A[2:] - 2 * A[1:-1] + A[:-2]
        return A, D

    def lap(A, axis_one_sided_lo):
        out = np.zeros_like(A)
        for ax in range(3):
            B = np.moveaxis(A, ax, 0)
            D = np.full_like(B, np.nan)
            D[1:-1] = B[2:] - 2 * B[1:-1] + B[:-2]
            if ax == 2:
                D[0] = 2 * B[0] - 5 * B[1] + 4 * B[2] - B[3]
                D[-1] = 2 * B[-1] - 5 * B[-2] + 4 * B[-3] - B[-4]
            if ax == 0 and axis_one_sided_lo:
                k0 = 3  # axis cell index
                D[k0] = 2 * B[k0] - 5 * B[k0 + 1] + 4 * B[k0 + 2] - B[k0 + 3]
            out += np.moveaxis(D, 0, ax)
        return out

    for one in (False, True):
        kc = U - lap(U, one) / 24
        ec = kc / wc
        if one:
            for g in range(3):
                ec[g] = -ec[5 - g]  # not used by the one-sided stencil at the axis cell
        v = ec + lap(ec, one) / 24
        res["point route" + (" (one-sided at axis)" if one else " (ghost)")] = v

    # regions (interior z only)
    J = slice(3, 3 + Nz)
    I0 = 3  # axis cell index
    Iint = slice(I0 + 3, I0 + N - 3)
    regions = {
        "deep int": (slice(I0 + N // 4, I0 + 3 * N // 4), J, slice(N // 4, 3 * N // 4)),
        "i>=3,b>=3": (Iint, J, slice(3, N - 3)),
        "axis cell": (slice(I0, I0 + 1), J, slice(3, N - 3)),
        "cell i=1": (slice(I0 + 1, I0 + 2), J, slice(3, N - 3)),
        "ghost col": (slice(I0 - 1, I0), J, slice(3, N - 3)),
        "mu=0 band": (slice(I0 + N // 4, I0 + 3 * N // 4), J, slice(0, 1)),
        "band 1": (slice(I0 + N // 4, I0 + 3 * N // 4), J, slice(1, 2)),
        "band 2": (slice(I0 + N // 4, I0 + 3 * N // 4), J, slice(2, 3)),
        "pole band": (slice(I0 + N // 4, I0 + 3 * N // 4), J, slice(N - 1, N)),
        "pole-1": (slice(I0 + N // 4, I0 + 3 * N // 4), J, slice(N - 2, N - 1)),
        "axis&mu0": (slice(I0, I0 + 1), J, slice(0, 1)),
    }
    out = {}
    for name, v in res.items():
        err = np.abs(v - Etrue)
        out[name] = {r: np.nanmax(err[s]) if np.isfinite(err[s]).any() else np.nan
                     for r, s in regions.items()}
        out[name]["L1 (all)"] = np.sum(err[I0:I0 + N, J, :]) * h ** 3
    werr = {r: np.nanmax(np.abs(W - Wexact)[s]) for r, s in regions.items()}
    w2err = {r: np.nanmax(np.abs(W2 - Wexact)[s]) for r, s in regions.items()}
    werr["L1 (all)"] = np.nan; w2err["L1 (all)"] = np.nan
    out["|W-<w>| spec"] = werr
    out["|W-<w>| pt->mean"] = w2err
    scale = {r: np.nanmax(np.abs(Etrue[s])) for r, s in regions.items()}
    scale["L1 (all)"] = np.sum(np.abs(Etrue[I0:I0 + N, J, :])) * h ** 3
    out["(scale |<e>|)"] = scale
    return out


def table(case, Ns):
    rs = [run(case, N) for N in Ns]
    names = list(rs[0].keys())
    regs = list(rs[0][names[0]].keys())
    for nm in names:
        print(f"  {nm}")
        for r in regs:
            errs = [x[nm][r] for x in rs]
            orders = [np.log2(errs[a] / errs[a + 1]) if errs[a + 1] > 0 else np.nan
                      for a in range(len(errs) - 1)]
            print(f"    {r:10s} " + " ".join(f"{e:9.2e}" for e in errs) + "  order " +
                  " ".join(f"{o:5.2f}" for o in orders))


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[2:]] or [16, 32, 64]
    kind = sys.argv[1] if len(sys.argv) > 1 else "uniform"
    rot = 0.0
    if kind.endswith("+rot"):
        kind = kind[:-4]
        rot = 1.0
    print(f"case {kind} rotate={rot} N={Ns}")
    table(Case(kind, rot), Ns)
