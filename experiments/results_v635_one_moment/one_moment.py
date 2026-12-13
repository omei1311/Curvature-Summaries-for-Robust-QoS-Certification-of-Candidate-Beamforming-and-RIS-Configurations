"""Guarded one-moment secant certificate with forward bounds and rational fallback."""

from dataclasses import replace
import math

import numpy as np

import certification_v611 as cert
from curvature import Context, EPS, NODE_EXPONENTS, fallback_context, guarded_inputs
from witness_audit import verify_witness


def prepare_raw(b, h, C, gamma, noise):
    """Build the one-moment descriptor without evaluating a second moment."""
    b, h, C, gamma, noise, scales = guarded_inputs(b, h, C, gamma, noise)
    if scales is None:
        return fallback_context(b, h, C, gamma, noise, True)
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
        return fallback_context(b, h, C, gamma, noise, True)
    if not math.isfinite(s_abs + I0 + beta0):
        return fallback_context(b, h, C, gamma, noise, True)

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
        return fallback_context(b, h, C, gamma, noise, True, shift)

    g = b1 * signal - gamma * (C @ interference)
    G = float(np.vdot(g, g).real)
    desired_g = np.vdot(b1, g)
    interference_g = C_h @ g
    m1 = (float(abs(desired_g)**2)
          - gamma * float(np.vdot(interference_g, interference_g).real) + shift * G)
    product_scale = (p + frob_shift) * H
    grad_scale = max(math.sqrt(max(0.0, G)), product_scale) if math.isfinite(G) else product_scale
    G_upper = G + 3.0 * eta_b * grad_scale**2
    m1_lower = max(0.0, m1 - 3.0 * eta_b * grad_scale**2 * (p + frob_shift + shift))
    cap = p + shift + eta_b * max(1.0, p, shift)

    if not math.isfinite(G_upper + m1 + m1_lower + cap):
        return fallback_context(b, h, C, gamma, noise, True, shift)

    kappa = math.sqrt(G_upper)
    secant_mass = m1_lower / cap
    mass = secant_mass if 0.0 < secant_mass <= G_upper else 0.0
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
    return Context(
        (p, a, I0, 0.0, 0.0, beta0), H, gamma, noise, c, shift,
        kappa, cap, mass, scaled, linear,
        eta_b, c_abs_up, s_up, I0_up, beta0_up, c_band,
    )


def audit_secant(ctx, rho, s):
    """Audit the exact secant at the proposed multiplier and stored inputs."""
    cap = ctx.beam_norm_sq + ctx.shift
    return verify_witness(replace(ctx, m2=ctx.m1 * cap), rho, s)
