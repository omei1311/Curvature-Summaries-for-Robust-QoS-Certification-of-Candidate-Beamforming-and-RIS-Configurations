"""Directional joint lower bound, corrected implementation (V6.20).

Corrections relative to results_v619_directional (see DIFF_LOG.md):
  * eta_interval: no midpoint on rounding conflicts.  A tiny conflict
    (lo > hi within 1e-9*max(1,kappa)) falls back to the fully
    conservative interval [0, kappa]--always valid because
    eta in [0,kappa]--and the fallback is COUNTED; a gross conflict
    raises (input inconsistent with the derivation).
  * The cross-term coefficient is alpha*delta*U, PERIOD: the spectral
    compatibility of the three gains gives beta0^2 <= alpha^2 + beta^2
    (proof: with C = v d^H + C_perp and v^H C_perp = 0 one has
    C^H C = d d^H + C_perp^H C_perp, so beta0^2 = lambda_max <= alpha^2
    + beta^2), hence delta = sqrt(beta0^2-alpha^2) <= beta ALWAYS and
    alpha*min(beta,delta) = alpha*delta identically.  The earlier
    "tighter future option" remark is withdrawn.
  * Function semantics: l_dir_lb returns the guarded lower bound with
    NO acceptance threshold subtracted; the decision layer subtracts
    tau exactly once.  (The V6.19 runner subtracted tau twice for the
    directional components.)

The mathematical derivation is unchanged and re-verified by
verify_phase_a_v2.py; see the V6.19 module docstring for the full
proof sketch, with the cross-term correction above.
"""
from __future__ import annotations

import numpy as np

import certification_v611 as cert

FALLBACKS = {"eta_interval": 0}


def eta_interval(six, H, kappa, gamma, noise=None):
    """Admissible interval of eta = |v^H g| (conservative alpha*delta form).

    Returns (eta_L, eta_U).  Semantics:
      - exact arithmetic: never empty (the true eta satisfies all six
        inequalities);
      - rounding-level conflict (lo > hi by <= 1e-9*max(1,kappa)):
        fall back to [0, kappa], count the trigger;
      - gross conflict: raise ValueError (inconsistent input).
    """
    p, a, I0, alpha, beta, beta0 = six
    U = np.sqrt(max(0.0, H * H - a * a))
    delta = np.sqrt(max(0.0, beta0 * beta0 - alpha * alpha))
    c = p - gamma * alpha * alpha
    x = alpha * delta  # spectral compatibility gives delta <= beta
    lo = max(0.0, p * a - gamma * alpha * I0, abs(c) * a - gamma * x * U)
    hi = min(kappa, p * a + gamma * alpha * I0, abs(c) * a + gamma * x * U)
    if lo > hi:
        if lo - hi <= 1e-9 * max(1.0, kappa):
            FALLBACKS["eta_interval"] += 1
            return 0.0, float(kappa)
        raise ValueError(f"eta interval grossly empty: L={lo!r} > U={hi!r} "
                         f"(six={six}, H={H}, kappa={kappa})")
    return float(lo), float(hi)


def d_value(x, y, kappa, eta_L, eta_U):
    """D(x,y) = max over admissible eta of eta*x + sqrt(kappa^2-eta^2)*y."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if kappa <= 0.0 or eta_L == eta_U:
        eta = eta_L
        return eta * x + np.sqrt(max(0.0, kappa * kappa - eta * eta)) * y
    n = np.hypot(x, y)
    eta_star = np.where(n > 0, kappa * x / np.where(n > 0, n, 1.0), eta_L)
    eta = np.clip(eta_star, eta_L, eta_U)
    return eta * x + np.sqrt(np.maximum(0.0, kappa * kappa - eta * eta)) * y


def _r_sep_unit(sm, cm, alpha, beta, beta0):
    return np.minimum(beta0, alpha * sm + beta * cm)


def _r_joint_unit(sm, cm, alpha, beta, beta0):
    return cert._r_envelope(sm, cm, alpha, beta, beta0)


def l_dir_lb(six, H, kappa, r, gamma, noise, cells=1024, envelope="joint"):
    """Guarded certified lower bound L_dir[R](r); NO threshold subtracted."""
    if r < 0:
        raise ValueError("radius must be nonnegative")
    p, a, I0, alpha, beta, beta0 = six
    if r == 0.0:
        return (p * a * a - gamma * I0 * I0 - gamma * noise
                - cert._guard(six, 0.0, gamma, noise))
    eta_L, eta_U = eta_interval(six, H, kappa, gamma)
    th = np.linspace(0.0, np.pi / 2, int(cells) + 1)
    lo, hi = th[:-1], th[1:]
    mid = 0.5 * (lo + hi)
    width = hi - lo
    sm, cm = np.sin(mid), np.cos(mid)
    if envelope == "joint":
        r_unit = _r_joint_unit(sm, cm, alpha, beta, beta0)
    elif envelope == "sep":
        r_unit = _r_sep_unit(sm, cm, alpha, beta, beta0)
    else:
        raise ValueError(envelope)
    R_U = np.minimum(beta0, r_unit + (alpha + beta) * width / 2.0)
    d_m = d_value(sm, cm, kappa, eta_L, eta_U)
    D_U = np.minimum(kappa, d_m + kappa * width / 2.0)
    a_L = p * np.sin(lo) ** 2 - gamma * R_U ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t_star = np.where(a_L > 0.0,
                          np.clip(D_U / np.where(a_L > 0.0, a_L, 1.0), 0.0, r),
                          r)
    vals = a_L * t_star * t_star - 2.0 * D_U * t_star
    c_q = p * a * a - gamma * I0 * I0 - gamma * noise
    return float(np.min(vals)) + c_q - cert._guard(six, float(r), gamma, noise)
