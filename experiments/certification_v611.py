"""V6.11 scalar certificates and cached trust-region queries.

The frozen V6.10 implementations are retained unchanged.  These interfaces
avoid forming the ambient-space projector and quadratic matrix, reuse a thin
QR across SINR targets, and stop a trust-region decision once two-sided bounds
settle it.  Positive weights are never thresholded to zero.  All numerical
bounds use guarded float64 arithmetic, not directed-rounding certificates.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from summary_clients import tau_summary
from h_certificate import q_h_params

EPS = np.finfo(float).eps
SIX_KEYS = ("p", "a", "I0", "alpha", "beta", "beta0")


def _inputs(b, h, C):
    b = np.asarray(b, dtype=complex).reshape(-1, 1)
    h = np.asarray(h, dtype=complex).reshape(-1, 1)
    C = np.asarray(C, dtype=complex)
    if C.ndim != 2 or h.shape != b.shape or C.shape[0] != b.shape[0]:
        raise ValueError("b, h and the rows of C must have matching dimensions")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(h))
            and np.all(np.isfinite(C))) or np.linalg.norm(b) == 0:
        raise ValueError("finite inputs and a nonzero desired beam are required")
    return b, h, C


def _largest_psd_eigenvalue(M):
    if M.size == 0:
        return 0.0
    vals = np.linalg.eigvalsh((M + M.conj().T) * 0.5)
    return max(0.0, float(vals[-1]))


def minimal_threshold(b, h, C):
    """Return just (p,a,I0,beta0), enough for the common scalar threshold."""
    b, h, C = _inputs(b, h, C)
    p = float(np.vdot(b, b).real)
    a = float(abs(np.vdot(b, h)) / np.sqrt(p))
    I0 = float(np.linalg.norm(C.conj().T @ h))
    beta0 = float(np.sqrt(_largest_psd_eigenvalue(C.conj().T @ C)))
    return p, a, I0, beta0


def fast_six(b, h, C):
    """Six summaries using m-by-m Gram matrices; no n-by-n P or A."""
    b, h, C = _inputs(b, h, C)
    p = float(np.vdot(b, b).real)
    v = b / np.sqrt(p)
    d = C.conj().T @ v
    gram = C.conj().T @ C
    alpha = float(np.linalg.norm(d))
    beta2 = _largest_psd_eigenvalue(gram - d @ d.conj().T)
    # The downdate loses relative accuracy when C is almost parallel to v.
    # A residual with n-by-m storage avoids forming P and avoids sqrt(eps)
    # artificial orthogonal gains at the zero-gain boundary.
    if beta2 <= 1024*EPS*max(1., float(np.linalg.norm(gram, 2))):
        residual = C - v @ d.conj().T
        beta2 = _largest_psd_eigenvalue(residual.conj().T @ residual)
    beta = float(np.sqrt(beta2))
    beta0 = float(np.sqrt(_largest_psd_eigenvalue(gram)))
    return (p, float(abs(np.vdot(v, h))), float(np.linalg.norm(C.conj().T @ h)),
            alpha, beta, beta0)


def kappa_value(b, h, C, gamma):
    b, h, C = _inputs(b, h, C)
    return float(np.linalg.norm(b * np.vdot(b, h) - gamma * C @ (C.conj().T @ h)))


def prepare_geometry(b, h, C):
    """Target-independent QR for one fixed (b,h,C).

    The returned object may be reused across gamma, but must not be supplied
    for different geometry.  No QR column is discarded using a rank tolerance.
    """
    b, h, C = _inputs(b, h, C)
    Q, R = np.linalg.qr(np.column_stack((b, C)), mode="reduced")
    return dict(R=R, h_Q=Q.conj().T @ h,
                desired_nominal=float(abs(np.vdot(b, h)) ** 2),
                interference_nominal=float(np.linalg.norm(C.conj().T @ h) ** 2),
                n=b.shape[0], m=C.shape[1])


def cache_from_geometry(geometry, gamma, noise):
    if gamma <= 0 or noise < 0:
        raise ValueError("gamma must be positive and noise power nonnegative")
    R, h_Q = geometry["R"], geometry["h_Q"]
    signs = np.r_[1.0, np.full(geometry["m"], -float(gamma))]
    A_Q = (R * signs[None, :]) @ R.conj().T
    A_Q = (A_Q + A_Q.conj().T) * 0.5
    g_Q = A_Q @ h_Q
    lam, U = np.linalg.eigh(A_Q)
    w = np.abs(U.conj().T @ g_Q).ravel() ** 2
    c = (geometry["desired_nominal"] - gamma * geometry["interference_nominal"]
         - gamma * noise)
    return dict(lam=lam, w=w, c=float(c),
                scale=max(1.0, float(np.max(np.abs(lam))), float(np.linalg.norm(g_Q))))


def build_lowrank_cache(b, h, C, gamma, noise, geometry=None):
    return cache_from_geometry(prepare_geometry(b, h, C) if geometry is None else geometry,
                               gamma, noise)


def cache_bytes(cache):
    return int(cache["lam"].nbytes + cache["w"].nbytes + 16)


def tr_bounds(cache, r, rel_tol=1e-12, max_iters=200, accept_tau=None,
              reject_tau=None):
    """Dual lower and feasible-point upper bounds for the ball quadratic.

    With ``accept_tau``/``reject_tau`` supplied, stop when lower>accept_tau
    or upper<reject_tau.  Otherwise use the value-gap tolerance.  ``r`` is an
    absolute radius.  Exact zero weights alone are omitted from denominators.
    """
    lam, weights = np.asarray(cache["lam"], float), np.asarray(cache["w"], float)
    c = float(cache["c"])
    r = float(r)
    if (lam.ndim != 1 or lam.size == 0 or weights.shape != lam.shape
            or not np.all(np.isfinite(lam)) or not np.all(np.isfinite(weights))
            or not np.isfinite(c) or np.any(weights < 0) or not np.isfinite(r)
            or r < 0 or np.any(np.diff(lam) < 0) or rel_tol <= 0 or max_iters < 1):
        raise ValueError("invalid radius, tolerance or sorted spectral cache")
    scale = max(1.0, abs(c), r*r*float(np.max(np.abs(lam))),
                2*r*float(np.sqrt(np.sum(weights))))
    guard = 64 * EPS * scale

    def finish(lower, upper, mode, iterations):
        lo, hi = float(lower) - guard, float(upper) + guard
        valid = bool(np.isfinite(lo) and np.isfinite(hi) and lo <= hi)
        dec = "unresolved"
        if valid and accept_tau is not None and lo > accept_tau:
            dec = "accepted"
        elif valid and reject_tau is not None and hi < reject_tau:
            dec = "rejected"
        return dict(lower=lo, upper=hi, q=0.5*(lo+hi), gap=hi-lo,
                    valid=valid, mode=mode, iterations=iterations, decision=dec)

    def settled(lower, upper):
        return ((accept_tau is not None and lower - guard > accept_tau)
                or (reject_tau is not None and upper + guard < reject_tau))

    if r == 0:
        return finish(c, c, "r_zero", 0)
    active = weights > 0.0
    amin, aw = lam[active], weights[active]
    mu0 = max(0.0, -float(lam[0]))

    def norm2(mu):
        den = amin + mu
        if np.any(den <= 0):
            return np.inf
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            return float(np.sum(aw / den**2))

    def values(mu, complete=False):
        den = amin + mu
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            z2 = aw / den**2
            g_dot = float(np.sum(aw / den))
            dual = c - mu*r*r - g_dot
            znorm2 = float(np.sum(z2))
            factor = min(1.0, r / np.sqrt(znorm2)) if znorm2 > 0 else 1.0
            upper = c + factor*factor*float(np.sum(amin*z2)) - 2*factor*g_dot
        if complete:
            upper += float(lam[0]) * max(0.0, r*r - znorm2)
        return dual, min(c, upper)

    if norm2(mu0) <= r*r:
        lower, upper = values(mu0, complete=mu0 > 0)
        return finish(lower, upper, "hard_case" if mu0 > 0 else "interior_psd", 0)
    lo = mu0
    hi = mu0 + max(1.0, float(cache["scale"]), float(np.sqrt(np.sum(weights))) / r)
    for _ in range(1000):
        if norm2(hi) <= r*r:
            break
        hi = mu0 + 2*(hi-mu0)
    else:
        raise ArithmeticError("unable to bracket TR multiplier")
    best_lower, best_upper = -np.inf, c
    for iterations in range(1, max_iters+1):
        lower, upper = values(hi)
        best_lower, best_upper = max(best_lower, lower), min(best_upper, upper)
        if settled(best_lower, best_upper) or best_upper-best_lower <= rel_tol*scale:
            break
        mid = lo + (hi-lo)/2
        if mid == lo or mid == hi:
            break
        if norm2(mid) > r*r:
            lo = mid
        else:
            hi = mid
    return finish(best_lower, best_upper, "boundary", iterations)


def tr_decide(cache, r, tau, rel_tol=1e-12, max_iters=200, reject_tau=None):
    """Common-threshold accept/reject; a negative scalar LB cannot reject."""
    return tr_bounds(cache, r, rel_tol, max_iters, accept_tau=float(tau),
                     reject_tau=-float(tau) if reject_tau is None else float(reject_tau))


@lru_cache(maxsize=16)
def _theta(cells):
    if int(cells) != cells or cells < 1:
        raise ValueError("cells must be a positive integer")
    th = np.linspace(0.0, np.pi/2, int(cells)+1)
    lo, hi = th[:-1], th[1:]
    mid = (lo+hi)*0.5
    data = (np.sin(lo), np.sin(hi), np.cos(lo), np.sin(mid), np.cos(mid), hi-lo)
    for a in data:
        a.setflags(write=False)
    return data


def _r_envelope(x, y, alpha, beta, beta0):
    delta = np.sqrt(max(0.0, beta0*beta0-alpha*alpha))
    nu = np.sqrt(max(0.0, beta0*beta0-beta*beta))
    s1 = np.sqrt(np.maximum(0., alpha*alpha*x*x + beta*beta*y*y + 2*delta*nu*x*y))
    s2 = beta0*np.hypot(x, y)
    s3 = alpha*x+delta*y
    return np.where(delta*x <= nu*y, s1, np.where(delta*x >= alpha*y, s3, s2))


def _guard(six, r, gamma, noise):
    p, a, I0, alpha, beta, beta0 = six
    cq = p*a*a-gamma*I0*I0-gamma*noise
    return 64*EPS*max(1.0, abs(cq), 2*r*(p*a+gamma*beta0*I0),
                      r*r*(p+gamma*beta0*beta0))


def qg_lb(six, r, gamma, noise, J=1024):
    if r < 0:
        raise ValueError("radius must be nonnegative")
    p, a, I0, alpha, beta, beta0 = six
    if r == 0:
        return p*a*a-gamma*I0*I0-gamma*noise-_guard(six, r, gamma, noise)
    sl, sh, cl, sm, cm, width = _theta(J)
    xlo, xhi, xm, ym = r*sl, r*sh, r*sm, r*cm
    ru = np.minimum(beta0*r, _r_envelope(xm, ym, alpha, beta, beta0)
                    + r*(alpha+beta)*width/2)
    dist = np.maximum(np.maximum(xlo-a, a-xhi), 0.0)
    return float(np.min(p*dist*dist-gamma*(I0+ru)**2-gamma*noise)
                 -_guard(six, r, gamma, noise))


def lquad_lb(six, kappa, r, gamma, noise):
    p, a, I0, alpha, beta, beta0 = six
    return float(p*a*a-gamma*I0*I0-gamma*noise-2*r*kappa
                 -gamma*beta0*beta0*r*r-_guard(six, r, gamma, noise))


def interval_profiles(six, H, kappa, gamma, noise, rhos, cells=1024):
    """Six profiles and monotone closure for sorted nonnegative radii.

    H-restricted safety assumes a nonempty class.  The necessary tests in
    q_h_params are NOT a complete nonemptiness characterization.  Experiments
    obtain the inputs from one common physical instance with norm at most H.
    A grid need not start at zero; singleton treatment uses rhos==0 explicitly.
    """
    rhos = np.asarray(rhos, dtype=float)
    if (rhos.ndim != 1 or rhos.size == 0 or not np.all(np.isfinite(rhos))
            or np.any(rhos < 0) or np.any(np.diff(rhos) <= 0) or H < 0):
        raise ValueError("rhos must be finite, nonnegative and strictly increasing")
    p, a, I0, alpha, beta, beta0 = six
    sl, sh, cl, sm, cm, width = _theta(cells)
    rad = rhos*H
    rr = rad[:, None]
    xlo, xhi, xm, ym = rr*sl, rr*sh, rr*sm, rr*cm
    signal = p*np.maximum(np.maximum(xlo-a, a-xhi), 0.0)**2
    increment, cap = rr*(alpha+beta)*width/2, beta0*rr
    old = np.minimum(cap, alpha*xm+beta*ym)
    new = _r_envelope(xm, ym, alpha, beta, beta0)
    qold = np.min(signal-gamma*(I0+np.minimum(cap, old+increment))**2-gamma*noise, axis=1)
    qg = np.min(signal-gamma*(I0+np.minimum(cap, new+increment))**2-gamma*noise, axis=1)
    cq = p*a*a-gamma*I0*I0-gamma*noise
    if alpha > 0:
        hp = q_h_params(p, a, I0, alpha, beta, beta0, gamma, noise, H)
        eta = hp["delta"]*(hp["U"]+rr*cl)
        zlo, zhi = np.maximum(np.maximum(xlo-a, a-xhi), 0.0), a+xhi
        z = np.clip(gamma*alpha*eta/hp["c"], zlo, zhi) if hp["c"] > 0 else zhi
        qh = np.min(hp["c"]*z*z-2*gamma*alpha*eta*z-gamma*eta*eta
                    -gamma*(hp["J_max"]+beta*rr*cl)**2-gamma*noise, axis=1)
    else:
        qh = qg.copy()
    lq = cq-2*rad*kappa-gamma*beta0*beta0*rad*rad
    singleton = rad == 0
    for bound in (qold, qg, qh, lq):
        bound[singleton] = cq
    guard = np.array([_guard(six, float(r), gamma, noise) for r in rad])
    qold, qg, qh, lq = [v-guard for v in (qold, qg, qh, lq)]
    raw = dict(Q_old=qold, Q_G=qg, Q_GH=np.maximum(qg, qh), L_quad=lq,
               Q_GK=np.maximum(qg, lq), Q_GHK=np.maximum.reduce([qg, qh, lq]))
    closed = {m: np.maximum.accumulate(v[::-1])[::-1] for m, v in raw.items()}
    taus = np.array([tau_summary(p, a, I0, beta0, gamma, noise, float(r)) for r in rad])
    return raw, closed, qh, taus


def exact_radius(cache, six, H, gamma, noise, cfg):
    """Safe/violating reference radius bracket reusable for later queries.

    The lower endpoint satisfies q*>tau; the upper has a negative feasible
    witness.  The returned width is explicit; width_met=False is not silently
    presented as a requested-accuracy bracket.  No sign is forced in the band.
    """
    calls = 0
    tol = float(cfg["exact_rho_bracket_tolerance"])
    rmax = float(cfg.get("rho_max", 1.0))
    rel = float(cfg.get("exact_multiplier_relative_tolerance", 1e-12))

    def evaluate(rho):
        nonlocal calls
        calls += 1
        r = float(rho*H)
        tau = tau_summary(six[0], six[1], six[2], six[5], gamma, noise, r)
        result = tr_decide(cache, r, tau, rel_tol=rel, reject_tau=0.0)
        if not result["valid"]:
            raise ArithmeticError("invalid TR interval during root search")
        return result, tau

    zero, ztau = evaluate(0.0)
    if zero["upper"] < 0:
        return dict(lower=0., upper=0., status="nominal_infeasible", calls=calls,
                    lower_margin=zero["lower"]-ztau, upper_margin=zero["upper"], width_met=True)
    if zero["lower"] <= ztau:
        return dict(lower=0., upper=rmax, status="nominal_ambiguous", calls=calls,
                    lower_margin=zero["lower"]-ztau, upper_margin=None, width_met=False)
    lo, hi, low, lotau = 0., rmax, zero, ztau
    high, _ = evaluate(hi)
    if high["upper"] >= 0:
        # A finite user-specified cap need not be a violating endpoint.
        return dict(lower=hi if high["lower"] > tau_summary(six[0], six[1], six[2], six[5], gamma, noise, hi*H) else lo,
                    upper=hi, status="right_censored", calls=calls,
                    lower_margin=high["lower"], upper_margin=high["upper"], width_met=False)
    for _ in range(100):
        if hi-lo <= tol:
            break
        mid = (lo+hi)/2
        out, tau = evaluate(mid)
        if out["lower"] > tau:
            lo, low, lotau = mid, out, tau
        elif out["upper"] < 0:
            hi, high = mid, out
        else:
            left, right = max(lo, mid-tol/4), min(hi, mid+tol/4)
            ol, tl = evaluate(left)
            oh, _ = evaluate(right)
            changed = False
            if ol["lower"] > tl:
                lo, low, lotau, changed = left, ol, tl, True
            if oh["upper"] < 0:
                hi, high, changed = right, oh, True
            if not changed:
                break
    return dict(lower=float(lo), upper=float(hi), status="bracketed", calls=calls,
                lower_margin=float(low["lower"]-lotau), upper_margin=float(high["upper"]),
                width_met=bool(hi-lo <= tol))


def construct_middle_attainer(p, a, I0, alpha, beta, beta0, x, y):
    """Finite six-summary attainment for a STRICT middle-branch direction.

    This constructs a directional equality instance; equality with Q_G follows
    when that direction is a minimizer of its shared-budget envelope.
    """
    delta = np.sqrt(beta0*beta0-alpha*alpha)
    nu = np.sqrt(max(0., beta0*beta0-beta*beta))
    if not (p > 0 and alpha > 0 and beta > 0 and beta0 > alpha
            and y > 0 and nu*y < delta*x < alpha*y):
        raise ValueError("a strict middle-branch direction is required")
    k = delta*x/y
    d = np.array([alpha, 0., 0.], complex)
    ell = np.array([delta*k/alpha, beta0*np.sqrt(1-k*k/(alpha*alpha)), 0.], complex)
    S = np.outer(d[:2], d[:2].conj())+np.outer(ell[:2], ell[:2].conj())
    vals, vectors = np.linalg.eigh(S)
    ht = np.r_[vectors[:, 0], 0.]
    t = 0.5*min(beta*beta-float(np.vdot(ell, ell).real), beta0*beta0-float(vals[0]))
    if t <= 0:
        raise ArithmeticError("middle-branch completion is not positive")
    B = np.column_stack((ell, np.sqrt(t)*ht, np.array([0., 0., beta])))
    T = np.column_stack((d, B))
    u = -x*d-y*ell
    z = I0*u/np.linalg.norm(u)
    h = np.r_[a, np.linalg.solve(B, z-a*d)].reshape(-1, 1)
    b = np.array([np.sqrt(p), 0., 0., 0.], complex).reshape(-1, 1)
    e = np.array([-x, -y, 0., 0.], complex).reshape(-1, 1)
    # Four inputs already suffice; pad to the n>=5 theorem convention.
    return dict(b=np.vstack((b, [[0.]])), h=np.vstack((h, [[0.]])),
                C=np.vstack((T.conj().T, np.zeros((1, 3)))),
                e=np.vstack((e, [[0.]])), t=float(t), rank_B=int(np.linalg.matrix_rank(B)))
