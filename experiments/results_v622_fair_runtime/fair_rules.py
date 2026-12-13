"""V6.22 fair rules: per-method lazy precomputation, corrected contexts.

Corrections relative to V6.21 (optimized_rules.py):
  * The joint unit envelope and the separate unit envelope are built by
    SEPARATE lazy steps; SQ_old/SQ_dir never build the joint envelope or
    the joint a_L, GK_old never builds the separate envelope, GK_dir
    never builds the separate directional branch.  Build counters per
    kind are recorded so regression can verify these conditions.
  * Contexts accept PRECOMPUTED descriptors (solver_only inputs:
    six/H/kappa already provided, fast_six NOT called inside the timed
    solver region) or raw geometry (raw perspective, descriptors inside
    the caller's timing region, computed once).
  * The exact reference context uses only minimal_threshold (p, a, I0,
    beta0) -- it does not compute kappa or any directional array.
  * Fixed-radius exact decision uses the SAME tau_summary acceptance
    threshold as the summary rules: accept iff guarded lower > tau,
    explicit reject_tau = 0.0 with tr_decide's early stopping;
    upper < 0 is an actual violation; everything else stays unresolved
    (never reported as infeasible).

Mathematics unchanged: same component formulas, guards, tau subtraction
(once, in the decision layer), r = rho*H, 1024 cells, grid 0.005.
"""
from __future__ import annotations

import numpy as np

import certification_v611 as cert
from summary_clients import tau_summary

EPS = np.finfo(float).eps
GRID = np.linspace(0.0, 1.0, 201)
BUILDS = {"sep_unit": 0, "joint_unit": 0, "dir_shared": 0,
          "ldir_joint": 0, "ldir_sep": 0, "ctx_summary": 0, "ctx_exact": 0}
COUNTERS = {
    "lq_short_circuit": 0, "envelope_short_circuit": 0,
    "ldir_evaluations": 0, "component_evals": 0,
}
METHOD_ORDER = {
    "SQ_old": ("lq", "qold"),
    "GK_old": ("lq", "qg"),
    "SQ_dir": ("lq", "qold", "ldirs"),
    "GK_dir": ("lq", "qg", "ldirj"),
}

_THETA = {}


def theta_tables(cells=1024):
    if cells not in _THETA:
        th = np.linspace(0.0, np.pi / 2, cells + 1)
        lo, hi = th[:-1], th[1:]
        mid = 0.5 * (lo + hi)
        _THETA[cells] = (np.sin(lo), np.sin(hi), np.sin(mid), np.cos(mid),
                         hi - lo)
    return _THETA[cells]


# --------------------------------------------------------------- contexts
def ctx_summary(six, H, kappa, gamma, noise):
    """Summary-method context from PRECOMPUTED inputs (solver_only)."""
    p, a, I0, alpha, beta, beta0 = six
    c_q = p * a * a - gamma * I0 * I0 - gamma * noise
    ctx = dict(kind="summary", six=six, H=H, kappa=kappa, gamma=gamma,
               noise=noise, p=p, a=a, I0=I0, alpha=alpha, beta=beta,
               beta0=beta0, c_q=c_q,
               g1=p * a + gamma * beta0 * I0, a1=p + gamma * beta0 * beta0,
               c_up=p * a * a + gamma * I0 * I0 + gamma * noise,
               g_up=p * a + gamma * beta0 * I0,
               A_up=p + gamma * beta0 * beta0,
               sep_unit=None, joint_unit=None, dir_shared=None,
               ldir_joint=None, ldir_sep=None)
    BUILDS["ctx_summary"] += 1
    return ctx


def ctx_summary_raw(b, h, C, gamma, noise):
    """Summary context including descriptor computation (raw perspective)."""
    six = cert.fast_six(b, h, C)
    H = float(np.linalg.norm(h))
    kappa = cert.kappa_value(b, h, C, gamma)
    return ctx_summary(six, H, kappa, gamma, noise)


def ctx_exact(b, h, C, gamma, noise):
    """Exact-reference context: only the four threshold scalars + geometry
    cache; no kappa, no directional arrays."""
    p, a, I0, beta0 = cert.minimal_threshold(b, h, C)
    H = float(np.linalg.norm(h))
    ctx = dict(kind="exact", six=(p, a, I0, 0.0, 0.0, beta0), H=H,
               gamma=gamma, noise=noise, p=p, a=a, I0=I0, beta0=beta0,
               cache=None)
    BUILDS["ctx_exact"] += 1
    return ctx


# ---------------------------------------------------- lazy per-method arrays
def _ensure_sep(ctx):
    if ctx["sep_unit"] is None:
        sl, sh, sm, cm, width = theta_tables()
        alpha, beta, beta0 = ctx["alpha"], ctx["beta"], ctx["beta0"]
        cw = (alpha + beta) * width / 2.0
        ctx["cw"] = cw
        ctx["sl"], ctx["sh"] = sl, sh
        ctx["sep_unit"] = np.minimum(beta0, alpha * sm + beta * cm + cw)
        BUILDS["sep_unit"] += 1


def _ensure_joint(ctx):
    if ctx["joint_unit"] is None:
        sl, sh, sm, cm, width = theta_tables()
        alpha, beta, beta0 = ctx["alpha"], ctx["beta"], ctx["beta0"]
        cw = (alpha + beta) * width / 2.0
        ctx["cw"] = cw
        ctx["sl"], ctx["sh"] = sl, sh
        ctx["joint_unit"] = np.minimum(
            beta0, cert._r_envelope(sm, cm, alpha, beta, beta0) + cw)
        BUILDS["joint_unit"] += 1


def _ensure_dir_shared(ctx):
    """eta interval and D_U, shared by both directional branches."""
    if ctx["dir_shared"] is None:
        import directional_bound_v2 as db
        from directional_bound_v2 import d_value
        sl, sh, sm, cm, width = theta_tables()
        ctx.setdefault("sl", sl)
        ctx.setdefault("sh", sh)
        eta_L, eta_U = db.eta_interval(ctx["six"], ctx["H"], ctx["kappa"],
                                       ctx["gamma"])
        d_m = d_value(sm, cm, ctx["kappa"], eta_L, eta_U)
        D_U = np.minimum(ctx["kappa"], d_m + ctx["kappa"] * width / 2.0)
        ctx["dir_shared"] = dict(eta=(eta_L, eta_U), D_U=D_U)
        BUILDS["dir_shared"] += 1


def _ensure_ldir_joint(ctx):
    if ctx["ldir_joint"] is None:
        _ensure_joint(ctx)
        _ensure_dir_shared(ctx)
        a_L = ctx["p"] * ctx["sl"] ** 2 - ctx["gamma"] * ctx["joint_unit"] ** 2
        ctx["ldir_joint"] = dict(a_L=a_L, D_U=ctx["dir_shared"]["D_U"],
                                 c_q=ctx["c_q"])
        BUILDS["ldir_joint"] += 1


def _ensure_ldir_sep(ctx):
    if ctx["ldir_sep"] is None:
        _ensure_sep(ctx)
        _ensure_dir_shared(ctx)
        a_L = ctx["p"] * ctx["sl"] ** 2 - ctx["gamma"] * ctx["sep_unit"] ** 2
        ctx["ldir_sep"] = dict(a_L=a_L, D_U=ctx["dir_shared"]["D_U"],
                               c_q=ctx["c_q"])
        BUILDS["ldir_sep"] += 1


def _guard_from(ctx, r):
    return 64 * EPS * max(1.0, abs(ctx["c_q"]), 2 * r * ctx["g1"],
                          r * r * ctx["a1"])


def _tau_from(ctx, r):
    return 1e-8 * max(1.0, ctx["c_up"], 2.0 * r * ctx["g_up"],
                      r * r * ctx["A_up"])


def component_margin(ctx, comp, rho):
    r = float(rho) * ctx["H"]
    tau = _tau_from(ctx, r)
    COUNTERS["component_evals"] += 1
    if r == 0.0:
        return ctx["c_q"] - _guard_from(ctx, 0.0) - tau
    if comp == "lq":
        return (ctx["c_q"] - 2 * r * ctx["kappa"]
                - ctx["gamma"] * ctx["beta0"] * ctx["beta0"] * r * r
                - _guard_from(ctx, r)) - tau
    if comp == "qold":
        _ensure_sep(ctx)
        dist = np.maximum(np.maximum(r * ctx["sl"] - ctx["a"],
                                     ctx["a"] - r * ctx["sh"]), 0.0)
        val = float(np.min(ctx["p"] * dist * dist
                           - ctx["gamma"] * (ctx["I0"]
                                             + r * ctx["sep_unit"]) ** 2
                           - ctx["gamma"] * ctx["noise"]))
        return val - _guard_from(ctx, r) - tau
    if comp == "qg":
        _ensure_joint(ctx)
        dist = np.maximum(np.maximum(r * ctx["sl"] - ctx["a"],
                                     ctx["a"] - r * ctx["sh"]), 0.0)
        val = float(np.min(ctx["p"] * dist * dist
                           - ctx["gamma"] * (ctx["I0"]
                                             + r * ctx["joint_unit"]) ** 2
                           - ctx["gamma"] * ctx["noise"]))
        return val - _guard_from(ctx, r) - tau
    if comp == "ldirj":
        COUNTERS["ldir_evaluations"] += 1
        _ensure_ldir_joint(ctx)
        d = ctx["ldir_joint"]
        a_L, D_U = d["a_L"], d["D_U"]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_star = np.where(a_L > 0.0,
                              np.clip(D_U / np.where(a_L > 0.0, a_L, 1.0),
                                      0.0, r), r)
        vals = a_L * t_star * t_star - 2.0 * D_U * t_star
        return float(np.min(vals)) + d["c_q"] - _guard_from(ctx, r) - tau
    if comp == "ldirs":
        COUNTERS["ldir_evaluations"] += 1
        _ensure_ldir_sep(ctx)
        d = ctx["ldir_sep"]
        a_L, D_U = d["a_L"], d["D_U"]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_star = np.where(a_L > 0.0,
                              np.clip(D_U / np.where(a_L > 0.0, a_L, 1.0),
                                      0.0, r), r)
        vals = a_L * t_star * t_star - 2.0 * D_U * t_star
        return float(np.min(vals)) + d["c_q"] - _guard_from(ctx, r) - tau
    raise KeyError(comp)


def is_certified(ctx, method, rho):
    for comp in METHOD_ORDER[method]:
        if component_margin(ctx, comp, rho) > 0.0:
            if comp == "lq":
                COUNTERS["lq_short_circuit"] += 1
            else:
                COUNTERS["envelope_short_circuit"] += 1
            return True
    return False


def full_margin(ctx, method, rho):
    return max(component_margin(ctx, c, rho) for c in METHOD_ORDER[method])


def grid_endpoint(ctx, method):
    if full_margin(ctx, method, 0.0) <= 0.0:
        return -1
    if is_certified(ctx, method, 1.0):
        return 200
    lo, hi = 0, 200
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if is_certified(ctx, method, float(GRID[mid])):
            lo = mid
        else:
            hi = mid - 1
    return lo


def continuous_endpoint(ctx, method, tol=1e-7):
    if full_margin(ctx, method, 0.0) <= 0.0:
        return 0.0, False
    if is_certified(ctx, method, 1.0):
        return 1.0, True
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if is_certified(ctx, method, mid):
            lo = mid
        else:
            hi = mid
    return lo, True


# --------------------------------------------------------- exact reference
def _ensure_exact_cache(ctx, b, h, C):
    if ctx["cache"] is None:
        ctx["cache"] = cert.build_lowrank_cache(b, h, C, ctx["gamma"],
                                                ctx["noise"])


def exact_decision_tau(ctx, b, h, C, rho):
    """Fixed-radius exact decision under the SAME tau threshold.

    Returns 'certified' (guarded lower > tau), 'violation' (upper < 0),
    or 'unresolved'.  tr_decide's accept/reject early stopping is used
    with reject_tau = 0.0; unresolved is never reported as infeasible.
    """
    _ensure_exact_cache(ctx, b, h, C)
    r = float(rho) * ctx["H"]
    tau = tau_summary(ctx["p"], ctx["a"], ctx["I0"], ctx["beta0"],
                      ctx["gamma"], ctx["noise"], r)
    res = cert.tr_decide(ctx["cache"], r, tau, rel_tol=1e-12,
                         reject_tau=0.0)
    if res["decision"] == "accepted":
        return "certified"
    if res["upper"] < 0.0:
        return "violation"
    return "unresolved"


def exact_endpoint_lower(ctx, b, h, C):
    """Exact root bracket lower endpoint (reference quality)."""
    _ensure_exact_cache(ctx, b, h, C)
    root = cert.exact_radius(ctx["cache"], ctx["six"], ctx["H"],
                             ctx["gamma"], ctx["noise"],
                             dict(rho_max=1.0,
                                  exact_rho_bracket_tolerance=1e-5,
                                  exact_multiplier_relative_tolerance=1e-12))
    return root["lower"]
