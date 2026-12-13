# -*- coding: utf-8 -*-
"""V6.6 additions: H-restricted safe certificate Q_H, corrected
bounded-H class sampler, and low-rank exact TR cache.

Q_H (Proposition, proved in the paper): for alpha > 0, H_max >= a and a
nonempty restricted class, with
    U = sqrt(H_max^2 - a^2),  delta = sqrt(beta0^2 - alpha^2),
    c = p - gamma alpha^2,
    J_max = sqrt(I0^2 - max(0, alpha a - delta U)^2),
    Q_H(r) = min_{0<=x<=r} min_{|a-x|<=zeta<=a+x}
        { c zeta^2 - 2 gamma alpha delta (U+y) zeta
          - gamma delta^2 (U+y)^2 - gamma [J_max + beta y]^2 - gamma s2 },
inner minimum analytic (c>0: zeta* = clip(gamma alpha delta (U+y)/c,
|a-x|, a+x); c<=0: zeta* = a+x).

Safety proof (sketch): T = C^H, d = Tv, d_hat = d/alpha, B = TP;
TT^H = dd^H + BB^H <= beta0^2 I gives ||B^H d_hat||^2 <= beta0^2 - alpha^2
= delta^2.  Writing h = s v + u (|s|=a, ||u||<=U) and e = t v + w
(|t|=x, ||w||<=y), zeta=|s+t|:
    ||T(h+e)|| <= [alpha zeta + delta (U+y)] + [J_max + beta y],
the bracketed terms being the d_hat-direction and orthogonal components;
the nominal parallel amplitude is at least max(0, alpha a - delta U), so
the nominal orthogonal amplitude is at most J_max.  Hence
    q(e) >= p zeta^2 - gamma([..]^2 + [..]^2) - gamma s2,
and minimizing the relaxation over (x, zeta) gives Q_H <= q*(X) for every
restricted-class instance X, i.e. Q_H <= B_H*.

Certified evaluation: interval lower bound via a theta-cell partition
with conservative cell bounds (enlarged zeta interval, y at the cell
maximum).  Valid in real arithmetic; the float implementation uses
engineering safeguards, not directed rounding.

Edge cases: alpha = 0 (no d_hat anchor -> Q_H falls back to Q_G with a
note, improvement open); r = 0 (singleton ball, exact pa^2 - g I0^2 -
g s2); c = 0 handled by the c<=0 branch; H_max = a (U = 0); beta0 = alpha
(delta = 0); H_max < a or I0 < max(0, alpha a - delta U) beyond
tolerance -> input rejected (empty/incompatible restricted class), never
silently clipped into a certificate.
"""
from __future__ import annotations

import numpy as np

import core

_TOL_REL = 1e-10          # tolerance for tiny negative J^2 before refusal


def q_h_params(p, a, I0, alpha, beta, beta0, gamma, noise, H_max):
    """Common quantities; raises on incompatible/empty restricted input."""
    if alpha <= 0:
        raise ValueError("Q_H requires alpha > 0 (alpha=0 handled by "
                         "caller: fall back to Q_G)")
    if H_max < a - 1e-12 * max(1.0, a):
        raise ValueError("H_max < a: restricted class is empty")
    if H_max < a:
        H_max = a                            # clip up within tolerance
    U = np.sqrt(max(H_max ** 2 - a ** 2, 0.0))
    delta = np.sqrt(max(beta0 ** 2 - alpha ** 2, 0.0))
    par_min = max(0.0, alpha * a - delta * U)
    J2 = I0 ** 2 - par_min ** 2
    if J2 < -_TOL_REL * max(1.0, I0 ** 2):
        raise ValueError("incompatible summaries: I0 < alpha a - delta U")
    J2 = max(J2, 0.0)
    return dict(U=U, delta=delta, J_max=np.sqrt(J2), c=p - gamma * alpha ** 2)


def q_h_approx(p, a, I0, alpha, beta, beta0, gamma, noise, r, H_max):
    """1-D diagnostic value of Q_H (upper estimate of the relaxation
    minimum; NOT for acceptance)."""
    q = q_h_params(p, a, I0, alpha, beta, beta0, gamma, noise, H_max)
    if r <= 0:
        return p * a * a - gamma * I0 ** 2 - gamma * noise
    xs = np.linspace(0.0, r, 4097)
    y = np.sqrt(np.maximum(r * r - xs * xs, 0.0))
    eta = q["delta"] * (q["U"] + y)
    zlo = np.abs(a - xs)
    zhi = a + xs
    if q["c"] > 0:
        z = np.clip(gamma * alpha * eta / q["c"], zlo, zhi)
    else:
        z = zhi
    val = (q["c"] * z ** 2 - 2 * gamma * alpha * eta * z
           - gamma * eta ** 2 - gamma * (q["J_max"] + beta * y) ** 2
           - gamma * noise)
    return float(np.min(val))


def q_h_lower_bound(p, a, I0, alpha, beta, beta0, gamma, noise, r, H_max,
                    cells=4096):
    """Certified interval lower bound on Q_H (theta-cell partition with
    conservative cell bounds).  Acceptable for numerical certification."""
    q = q_h_params(p, a, I0, alpha, beta, beta0, gamma, noise, H_max)
    if r <= 0:
        return p * a * a - gamma * I0 ** 2 - gamma * noise
    theta = np.linspace(0.0, np.pi / 2, cells + 1)
    x_lo = r * np.sin(theta[:-1])
    x_hi = r * np.sin(theta[1:])
    y_hi = r * np.cos(theta[:-1])            # max y on the cell
    eta = q["delta"] * (q["U"] + y_hi)
    z_lo = np.maximum(np.maximum(x_lo - a, a - x_hi), 0.0)
    z_hi = a + x_hi
    if q["c"] > 0:
        z = np.clip(gamma * alpha * eta / q["c"], z_lo, z_hi)
    else:
        z = z_hi
    val = (q["c"] * z ** 2 - 2 * gamma * alpha * eta * z
           - gamma * eta ** 2 - gamma * (q["J_max"] + beta * y_hi) ** 2
           - gamma * noise)
    return float(np.min(val))


def q_h_full(scal, gamma, noise, r, H_max):
    """Dispatch with Q_G fallback for alpha = 0. Returns (value, kind)."""
    p, a, I0, alpha, beta, beta0 = scal["p"], scal["a"], scal["I0"], \
        scal["alpha"], scal["beta"], scal["beta0"]
    if alpha <= 0:
        # no d_hat anchor: the H-bound derivation does not apply; fall
        # back to the unrestricted-safe Q_G envelope (improvement open)
        return core.interval_lower_bound(scal, r, gamma, noise, 256, "G"), \
            "fallback_Q_G"
    return q_h_lower_bound(p, a, I0, alpha, beta, beta0, gamma, noise, r,
                           H_max), "Q_H"


# ---------------------------------------------------------------------------
# corrected bounded-H class sampler
# ---------------------------------------------------------------------------
def _haar(rng, k):
    z = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
    qm, rm = np.linalg.qr(z)
    return qm @ np.diag(np.diag(rm) / np.abs(np.diag(rm)))


def build_random_operator(rng, alpha, beta, beta0, n, m):
    """Random operator T (m x n) with EXACT summaries (alpha, beta, beta0)
    and varied internal Gram geometry.  Base rows (before rotations):
        row1 = (alpha, a12, 0), row2 = (0, a22, 0), row3 = (0, 0, beta)
    with |a12|^2 + |a22|^2 = beta^2 and theta chosen by bisection so that
    lambda_max of the (1,2)-block equals beta0^2.  theta=0 reproduces the
    collinear Gram geometry; theta>0 gives genuinely different geometry.
    Then T = Qm T_base Qn with Qn fixing e1 and Qm Haar."""
    def lam_block(theta):
        mu2 = beta ** 2
        a12_2 = (1.0 - theta) * mu2
        a22_2 = theta * mu2
        tr = alpha ** 2 + mu2
        det = alpha ** 2 * a22_2
        disc = max(tr * tr / 4.0 - det, 0.0)
        return tr / 2.0 + np.sqrt(disc)

    target = beta0 ** 2
    lo, hi = 0.0, 1.0
    if lam_block(1.0) > target + 1e-12 * max(1.0, target):
        raise ValueError("beta0 below achievable range")
    # lam_block is DECREASING in theta, so when lam(mid) > target the
    # crossing lies to the right of mid
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if lam_block(mid) > target:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    mu = beta
    a12 = np.sqrt((1.0 - theta)) * mu * np.exp(1j * rng.uniform(0, 2 * np.pi))
    a22 = np.sqrt(theta) * mu
    T_base = np.zeros((m, n), dtype=complex)
    T_base[0, 0], T_base[0, 1] = alpha, a12
    T_base[1, 1] = a22
    T_base[2, 2] = beta if n > 2 and m > 2 else 0.0
    if m > 2 and n <= 2:
        raise ValueError("need n >= 3 for the beta direction")
    Qn = np.eye(n, dtype=complex)
    Qn[1:, 1:] = _haar(rng, n - 1)              # fixes e1
    Qm = _haar(rng, m)
    return Qm @ T_base @ Qn


def sample_class_instance(rng, six, r, gamma, noise, H_max, n, m):
    """Random restricted-class instance with EXACT six summaries and
    ||h|| <= H_max, using a COMMON GLOBAL PHASE (fixes the I0 constraint
    the V6.5 sampler broke) and varied operator Gram geometry.
    Returns (b, h, C, hnorm) or None."""
    p, a, I0, alpha, beta, beta0 = six
    if alpha <= 0:
        return None
    try:
        T = build_random_operator(rng, alpha, beta, beta0, n, m)
    except ValueError:
        return None
    U = np.sqrt(max(H_max ** 2 - a ** 2, 0.0))
    t = (rng.normal(size=n) + 1j * rng.normal(size=n))
    t[0] = 0.0
    t /= np.linalg.norm(t)
    d1 = T[:, 0]                                  # = alpha * Qm e1
    Ct = T @ t.reshape(-1, 1)
    # solve || a d1 + rho Ct || = I0 for rho >= 0 (common phase factors out)
    w = float(np.vdot(Ct, Ct).real)
    gg = float(np.real(np.vdot(Ct, d1)))
    v0 = a * a * float(np.vdot(d1, d1).real) - I0 * I0
    disc = (2.0 * a * gg) ** 2 - 4.0 * w * v0
    rho = None
    if w > 1e-14 and disc >= 0:
        sq = np.sqrt(disc)
        for cand in ((-2.0 * a * gg + sq) / (2 * w),
                     (-2.0 * a * gg - sq) / (2 * w)):
            if cand >= 0 and (rho is None or cand < rho):
                rho = cand
    elif w <= 1e-14 and abs(2.0 * a * gg) > 1e-14:
        cand = -v0 / (2.0 * a * gg)
        if cand >= 0:
            rho = cand
    if rho is None:
        return None
    if a * a + rho * rho > H_max * H_max + 1e-12:
        return None
    phi = rng.uniform(0, 2 * np.pi)
    h = np.exp(1j * phi) * (a * np.eye(n, 1, dtype=complex)
                            + rho * t.reshape(-1, 1))
    b = np.zeros((n, 1), dtype=complex)
    b[0, 0] = np.sqrt(p)
    return b, h, T.conj().T, float(np.sqrt(a * a + rho * rho))


# ---------------------------------------------------------------------------
# low-rank exact TR cache (rank <= m+1)
# ---------------------------------------------------------------------------
def build_lowrank_cache(b, h, C, gamma, noise):
    """A = b b^H - gamma C C^H has rank <= m+1; project onto span[b, C]
    via a thin QR.  Cache keeps only (lam, w, c, scale)."""
    b = np.asarray(b, complex).reshape(-1, 1)
    h = np.asarray(h, complex).reshape(-1, 1)
    C = np.asarray(C, complex)
    n, m = C.shape
    F = np.hstack([b, C])
    Q, R = np.linalg.qr(F)                        # n x (m+1), R upper
    D = np.diag(np.concatenate([[1.0], np.full(m, -gamma)]))
    A_Q = R @ D @ R.conj().T                      # (m+1) x (m+1)
    h_Q = Q.conj().T @ h
    g_Q = A_Q @ h_Q
    c = float(np.real(h_Q.conj().T @ A_Q @ h_Q)) - gamma * noise
    lam, Uq = np.linalg.eigh(A_Q)
    w = np.abs(Uq.conj().T @ g_Q).ravel() ** 2
    scale = max(1.0, float(np.abs(lam).max()), float(np.linalg.norm(g_Q)))
    return dict(lam=lam, w=w, c=c, scale=scale)


def lowrank_cache_bytes(cache):
    return int(cache["lam"].nbytes) + int(cache["w"].nbytes) + 8 + 8
