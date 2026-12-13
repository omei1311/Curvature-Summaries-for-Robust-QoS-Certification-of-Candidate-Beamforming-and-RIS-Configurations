"""Two-moment lower certificate for a fixed QoS error ball.

The shifted resolvent bound is exact-arithmetic safe. The online NumPy path
uses forward-error bounds scaled by uncancelled input norms and automatically
falls back to exact Q(i) rational witness verification whenever severe
cancellation or floating-point range limits prevent a decisive float bound.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
import math

import numpy as np

import certification_v611 as cert
from summary_clients import tau_summary
import witness_audit


GRID_POINTS = 200
NODE_COUNT = 33
EPS = np.finfo(float).eps
NODE_EXPONENTS = np.linspace(1.0, 0.0, NODE_COUNT)
FLOAT_SCALE_MIN = 2.0**-64
FLOAT_SCALE_MAX = 2.0**64
MIN_POSITIVE_RADIUS = 2.0**-256
MAX_MOMENT_POINT = 2.0**256


@dataclass(frozen=True, slots=True)
class Context:
    six: tuple
    H: float
    gamma: float
    noise: float
    c: float
    shift: float
    kappa_upper: float
    point: float
    mass: float
    scaled_nodes: np.ndarray
    linear_costs: np.ndarray
    eta_b: float = 0.0
    c_abs_up: float = 0.0
    s_up: float = 0.0
    I0_up: float = 0.0
    beta0_up: float = 0.0
    c_band: float = 0.0
    fallback: tuple | None = None


def guarded_inputs(b, h, C, gamma, noise):
    """Validate the inputs and check the aggregate scales before operator products."""
    b = np.asarray(b, dtype=complex).reshape(-1, 1)
    h = np.asarray(h, dtype=complex).reshape(-1, 1)
    C = np.asarray(C, dtype=complex)
    if C.ndim != 2 or h.shape != b.shape or C.shape[0] != b.shape[0]:
        raise ValueError("b, h and the rows of C must have matching dimensions")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(h)) and np.all(np.isfinite(C))):
        raise ValueError("finite arrays are required")
    gamma, noise = float(gamma), float(noise)
    if not (math.isfinite(gamma) and gamma > 0 and math.isfinite(noise) and noise >= 0):
        raise ValueError("gamma must be positive and noise finite and nonnegative")

    n, m = C.shape
    eta_b = 64.0 * EPS * (n + m + 1)
    try:
        p = float(np.vdot(b[:, 0], b[:, 0]).real)
        if p == 0 and not np.any(b):
            raise ValueError("a nonzero desired beam is required")
        H = float(np.linalg.norm(h[:, 0]))
        c_frob_sq = float(np.vdot(C, C).real) if m else 0.0
    except (FloatingPointError, OverflowError):
        return b, h, C, gamma, noise, None

    # Norm reductions may return zero even when the data are nonzero.
    # Force exact evaluation in that case, before assembling a float Gram matrix.
    if not (FLOAT_SCALE_MIN <= p <= FLOAT_SCALE_MAX
            and (FLOAT_SCALE_MIN <= H <= FLOAT_SCALE_MAX or (H == 0 and not np.any(h)))
            and (FLOAT_SCALE_MIN <= c_frob_sq <= FLOAT_SCALE_MAX
                 or (c_frob_sq == 0 and not np.any(C)))
            and FLOAT_SCALE_MIN <= gamma <= FLOAT_SCALE_MAX
            and (noise == 0 or FLOAT_SCALE_MIN <= noise <= FLOAT_SCALE_MAX)
            and eta_b < 1e-3):
        return b, h, C, gamma, noise, None
    return b, h, C, gamma, noise, (p, H, c_frob_sq, eta_b)


def fallback_context(b, h, C, gamma, noise, is_cm1, shift=0.0):
    """Retain a snapshot of the arrays only in states requiring exact evaluation."""
    shift = shift if math.isfinite(shift) and shift >= 0 else 0.0
    return Context(
        (0.0,) * 6, 0.0, gamma, noise, -1.0, shift,
        0.0, 0.0, 0.0, np.empty(0), np.empty(0),
        fallback=(b.copy(), h.copy(), C.copy(), is_cm1),
    )


def _safe_float(val):
    try:
        return float(val)
    except OverflowError:
        return float("inf") if val > 0 else float("-inf")


def _trial_sqrt_upper(value):
    """Use relative dyadic resolution for square roots in multiplier proposals."""
    exponent = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scale = Fraction(2) ** exponent
    return scale * witness_audit._sqrt_upper(value / (scale * scale))


def _exact_fallback_witness(fallback, gamma, noise, rho, proposed_shift):
    """Exact Q(i) rational decision and witness for cancelled or extreme inputs."""
    b, h, C, is_cm1 = fallback
    rho_q = witness_audit._real(rho)
    if rho_q < 0:
        raise ValueError("relative radius must be finite and nonnegative")
    wctx = None
    if math.isfinite(proposed_shift) and proposed_shift >= 0.0:
        try:
            wctx = witness_audit.prepare_witness(b, h, C, gamma, noise, proposed_shift)
        except (witness_audit.ShiftNotValidated, ValueError):
            wctx = None
    if wctx is None:
        cols = [[witness_audit._complex(v) for v in col] for col in C.T]
        c_frob_sq = sum((witness_audit._norm_sq(col) for col in cols), witness_audit.ZERO)
        exact_shift = witness_audit._real(gamma) * c_frob_sq
        wctx = witness_audit.prepare_witness(b, h, C, gamma, noise, exact_shift)
    if is_cm1:
        cap_q = wctx.beam_norm_sq + wctx.shift
        wctx_eval = replace(wctx, m2=wctx.m1 * cap_q)
    else:
        wctx_eval = wctx

    r2_q = rho_q * rho_q * wctx_eval.channel_norm_sq
    if not r2_q or not wctx_eval.m0:
        res = witness_audit.verify_witness(wctx_eval, rho_q, witness_audit.ONE)
        return res["verified"], res["slack"], 0.0

    r_up_q = _trial_sqrt_upper(r2_q)
    kappa_q = _trial_sqrt_upper(wctx_eval.m0)
    if not wctx_eval.m1 or not wctx_eval.m2:
        s_q = kappa_q / r_up_q
        if s_q <= 0:
            s_q = Fraction(1, 1 << 50)
        res = witness_audit.verify_witness(wctx_eval, rho_q, s_q)
        return res["verified"], res["slack"], _safe_float(s_q)

    w_q = (wctx_eval.m1 * wctx_eval.m1) / wctx_eval.m2
    d_rem_q = max(witness_audit.ZERO, wctx_eval.m0 - w_q)
    ratio_f = _safe_float(d_rem_q / wctx_eval.m0) if d_rem_q > 0 else 0.0
    left = max(math.sqrt(max(0.0, min(1.0, ratio_f))), 2.0**-20)
    best_slack = None
    best_s = 0.0
    for exp in NODE_EXPONENTS:
        frac_q = Fraction.from_float(math.exp(math.log(left) * float(exp)))
        d_q = kappa_q * frac_q
        s_q = d_q / r_up_q
        if s_q <= 0:
            s_q = Fraction(1, 1 << 50)
        res = witness_audit.verify_witness(wctx_eval, rho_q, s_q)
        if res["verified"]:
            return True, res["slack"], _safe_float(s_q)
        if best_slack is None or res["slack"] > best_slack:
            best_slack = res["slack"]
            best_s = _safe_float(s_q)
    return False, _safe_float(best_slack), best_s


def ctx_raw(b, h, C, gamma, noise):
    """Build the scalar descriptor from b, h, C using two operator products."""
    b, h, C, gamma, noise, scales = guarded_inputs(b, h, C, gamma, noise)
    if scales is None:
        return fallback_context(b, h, C, gamma, noise, False)
    p, H, c_frob_sq, eta_b = scales
    b1, h1 = b[:, 0], h[:, 0]
    C_h = C.conj().T

    signal = np.vdot(b1, h1)
    interference = C_h @ h1
    s_abs = float(abs(signal))
    I0 = float(np.linalg.norm(interference))
    try:
        beta0 = math.sqrt(cert._largest_psd_eigenvalue(C_h @ C)) if c_frob_sq else 0.0
    except np.linalg.LinAlgError:
        return fallback_context(b, h, C, gamma, noise, False)
    if not math.isfinite(s_abs + I0 + beta0):
        return fallback_context(b, h, C, gamma, noise, False)

    p_root = math.sqrt(p)
    c_frob = math.sqrt(max(0.0, c_frob_sq))
    a = s_abs / p_root
    delta_s = eta_b * p_root * H
    delta_I = eta_b * c_frob * H
    s_lo = max(0.0, s_abs - delta_s)
    s_up = s_abs + delta_s
    I0_up = I0 * (1.0 + eta_b) + delta_I
    I0_lo = max(0.0, I0 * (1.0 - eta_b) - delta_I)
    c_lo_pos = s_lo * s_lo
    c_lo_neg = gamma * I0_up * I0_up + gamma * noise
    c = c_lo_pos - c_lo_neg - 8.0 * EPS * (c_lo_pos + c_lo_neg)
    c_hi_pos = s_up * s_up
    c_hi_neg = gamma * I0_lo * I0_lo + gamma * noise
    c_hi = c_hi_pos - c_hi_neg + 8.0 * EPS * (c_hi_pos + c_hi_neg)
    c_abs_up = c_hi_pos + c_lo_neg
    c_band = max(0.0, c_hi - c)

    base_shift = gamma * beta0 * beta0
    frob_shift = gamma * c_frob_sq
    shift = base_shift + eta_b * max(1.0, p, frob_shift)
    beta0_up = math.sqrt(shift / gamma)
    if (not math.isfinite(c + c_hi + c_abs_up + shift)
            or c_band > 1e-6 * max(abs(c), gamma * noise, 1e-9)):
        return fallback_context(b, h, C, gamma, noise, False, shift)

    g = b1 * signal - gamma * (C @ interference)
    Bg = b1 * np.vdot(b1, g) - gamma * (C @ (C_h @ g)) + shift * g
    G = float(np.vdot(g, g).real)
    q = float(np.vdot(g, Bg).real)
    q2 = float(np.vdot(Bg, Bg).real)
    product_scale = (p + frob_shift) * H
    grad_scale = max(math.sqrt(max(0.0, G)), product_scale) if math.isfinite(G) else product_scale
    curv_scale = p + frob_shift + shift
    G_upper = G + 3.0 * eta_b * grad_scale**2
    q_lower = max(0.0, q - 3.0 * eta_b * grad_scale**2 * curv_scale)
    q2_upper = q2 + 3.0 * eta_b * grad_scale**2 * curv_scale**2

    if not math.isfinite(G_upper + q + q_lower + q2_upper):
        return fallback_context(b, h, C, gamma, noise, False, shift)

    kappa = math.sqrt(G_upper)
    point, mass = 0.0, 0.0
    if q_lower > 0 and q2_upper > 0:
        possible_point = q2_upper / q_lower
        possible_mass = q_lower / possible_point if possible_point > 0 else math.inf
        if 0 < possible_point <= MAX_MOMENT_POINT and 0 < possible_mass <= G_upper:
            point, mass = possible_point, possible_mass
    if kappa == 0:
        scaled, linear = np.empty(0), np.empty(0)
    else:
        residual = max(0.0, G_upper - mass)
        if mass == 0:
            scaled = np.array([kappa])
        else:
            left = max(math.sqrt(residual / G_upper), 2.0**-20)
            scaled = kappa * np.exp(math.log(left) * NODE_EXPONENTS)
        linear = scaled + residual / scaled
    six = (p, a, I0, 0.0, 0.0, beta0)
    return Context(
        six, H, gamma, noise, c, shift, kappa, point, mass, scaled, linear,
        eta_b, c_abs_up, s_up, I0_up, beta0_up, c_band,
    )


def threshold_and_guard(ctx, r):
    p, a, I0, _, _, beta0 = ctx.six
    r_up = r * (1.0 + ctx.eta_b)
    tau = tau_summary(p, a, I0, beta0, ctx.gamma, ctx.noise, r_up)
    lin_up = 2.0 * r_up * (math.sqrt(p) * ctx.s_up + ctx.gamma * ctx.beta0_up * ctx.I0_up)
    quad_up = r_up * r_up * (p + ctx.shift)
    guard = 64.0 * EPS * max(1.0, ctx.c_abs_up, lin_up, quad_up) + 1e-8 * ctx.c_band
    return tau, guard


def _bound_and_scaled_shift(ctx, r):
    r_up = r * (1.0 + ctx.eta_b)
    base = ctx.c - ctx.shift * r_up * r_up
    if r_up == 0 or ctx.kappa_upper == 0:
        return base, 0.0
    costs = ctx.linear_costs + ctx.mass / (ctx.scaled_nodes + ctx.point * r_up)
    idx = int(np.argmin(costs))
    return base - r_up * float(costs[idx]), float(ctx.scaled_nodes[idx])


def _query_radius(H, rho):
    if H == 0 or rho == 0:
        return 0.0
    return max(H * rho, MIN_POSITIVE_RADIUS)


def witness(ctx, rho):
    """Return the guarded net margin and the trial multiplier for display."""
    rho = float(rho)
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("relative radius must be finite and nonnegative")
    if rho >= 1:
        return -math.inf, 0.0
    if ctx.fallback is not None:
        _, slack, s_val = _exact_fallback_witness(
            ctx.fallback, ctx.gamma, ctx.noise, rho, ctx.shift
        )
        return slack, s_val
    r = _query_radius(ctx.H, rho)
    bound, scaled_shift = _bound_and_scaled_shift(ctx, r)
    tau, guard = threshold_and_guard(ctx, r)
    r_up = r * (1.0 + ctx.eta_b)
    return bound - tau - guard, scaled_shift / r_up if r_up else 0.0


def is_certified(ctx, rho):
    """True means the guarded lower bound (or exact fallback) exceeds threshold."""
    rho = float(rho)
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("relative radius must be finite and nonnegative")
    # The error can cancel the entire nominal channel at this radius.
    if rho >= 1:
        return False
    if ctx.fallback is not None:
        ok, _, _ = _exact_fallback_witness(
            ctx.fallback, ctx.gamma, ctx.noise, rho, ctx.shift
        )
        return ok
    r = _query_radius(ctx.H, rho)
    r_up = r * (1.0 + ctx.eta_b)
    tau, guard = threshold_and_guard(ctx, r)
    if ctx.c - (ctx.shift * r_up + 2.0 * ctx.kappa_upper) * r_up - tau - guard > 0:
        return True
    bound, _ = _bound_and_scaled_shift(ctx, r)
    return bound - tau - guard > 0


def grid_endpoint(ctx):
    """Largest certified index on the frozen relative-radius grid."""
    if not is_certified(ctx, 0.0):
        return -1
    lo, hi = 0, GRID_POINTS
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if is_certified(ctx, mid / GRID_POINTS):
            lo = mid
        else:
            hi = mid - 1
    return lo
