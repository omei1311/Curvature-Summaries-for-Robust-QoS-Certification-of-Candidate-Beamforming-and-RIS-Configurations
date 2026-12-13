"""Allocation-light fixed-radius comparator for the cached trust-region solver.

The cache and common acceptance threshold are the ones used by the guarded
reference. The scalar path stops only after producing a guarded dual lower
bound or a guarded feasible-point upper bound. Delegate difficult cases to
the reference implementation. This is a float64 comparator.
"""

from dataclasses import dataclass
import math

import numpy as np

import certification_v611 as cert
from summary_clients import tau_summary


@dataclass(frozen=True, slots=True)
class Context:
    cache: dict
    p: float
    a: float
    I0: float
    beta0: float
    H: float
    gamma: float
    noise: float
    active: tuple
    lambda_min: float
    lambda_abs: float
    gradient_norm: float
    gradient_curvature: float
    min_axis_weight: float


def prepare_raw(b, h, C, gamma, noise):
    """Compute the original spectral cache and reusable scalar quantities."""
    p, a, I0, beta0 = cert.minimal_threshold(b, h, C)
    cache = cert.build_lowrank_cache(b, h, C, gamma, noise)
    lam = tuple(map(float, cache["lam"]))
    weights = tuple(map(float, cache["w"]))
    active = tuple((z, w) for z, w in zip(lam, weights) if w > 0.0)
    norm_sq = math.fsum(weights)
    # The normalized Rayleigh quotient along the linear term furnishes
    # a cheap feasible error direction, for rejection only.
    direction_curvature = (math.fsum(z * (w / norm_sq) for z, w in active)
                           if norm_sq > 0 else 0.0)
    return Context(cache, p, a, I0, beta0, float(np.linalg.norm(h)), gamma, noise,
                   active, lam[0], max(abs(lam[0]), abs(lam[-1])), math.sqrt(norm_sq),
                   direction_curvature, weights[0])


def _reference(ctx, radius, threshold):
    return cert.tr_decide(ctx.cache, radius, threshold,
                          reject_tau=0.0)["decision"] == "accepted"


def _spectral_terms(active, mu):
    dot = norm_sq = quadratic = 0.0
    for eigenvalue, weight in active:
        d = eigenvalue + mu
        if d <= 0:
            return None
        quotient = weight / d
        square_term = quotient / d
        dot += quotient
        norm_sq += square_term
        quadratic += eigenvalue * square_term
    return dot, norm_sq, quadratic


def is_certified(ctx, rho):
    """Return the guarded reference's positive certification decision."""
    rho = float(rho)
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("relative radius must be finite and nonnegative")
    r = rho * ctx.H
    threshold = tau_summary(ctx.p, ctx.a, ctx.I0, ctx.beta0, ctx.gamma, ctx.noise, r)
    c = ctx.cache["c"]
    if r == 0.0:
        return _reference(ctx, r, threshold)
    r2 = r * r
    kappa = ctx.gradient_norm
    twice_linear = 2.0 * r * kappa
    magnitude = max(1.0, abs(c), r2 * ctx.lambda_abs, twice_linear)
    # Use a wider comparison band than the original solver. Borderline
    # cases are evaluated by that solver rather than a different rounding path.
    guard = 256.0 * cert.EPS * magnitude
    if not (math.isfinite(magnitude) and math.isfinite(threshold) and r2 > 0.0):
        return _reference(ctx, r, threshold)
    mu0 = max(0.0, -ctx.lambda_min)
    if c - mu0 * r2 - twice_linear > threshold + guard:
        return True
    upper = min(c, c - twice_linear + r2 * ctx.gradient_curvature,
                c + r2 * ctx.lambda_min - 2.0 * r * math.sqrt(ctx.min_axis_weight))
    if upper < -guard:
        return False
    if not ctx.active:
        return _reference(ctx, r, threshold)
    at_boundary = _spectral_terms(ctx.active, mu0)
    if at_boundary is not None and at_boundary[1] <= r2:
        # The standard routine covers an interior PSD solution and a hard
        # case where the trial vector must be completed in a null direction.
        return _reference(ctx, r, threshold)

    lower_mu = mu0
    upper_mu = max(mu0 + kappa / r, math.nextafter(mu0, math.inf))
    values = _spectral_terms(ctx.active, upper_mu)
    if (values is None or not all(map(math.isfinite, values))
            or values[1] > r2 * (1.0 + 16.0 * cert.EPS)):
        return _reference(ctx, r, threshold)
    for iteration in range(64):
        dot, norm_sq, quadratic = values
        dual = c - upper_mu * r2 - dot
        factor = min(1.0, r / math.sqrt(norm_sq)) if norm_sq > 0 else 1.0
        upper = min(upper, c + factor * (factor * quadratic - 2.0 * dot))
        if not (math.isfinite(dual) and math.isfinite(upper) and dual <= upper + guard):
            break
        if dual > threshold + guard:
            return True
        if upper < -guard:
            return False
        if upper - dual <= 1e-12 * magnitude:
            break
        middle = lower_mu + (upper_mu - lower_mu) * 0.5
        if not lower_mu < middle < upper_mu:
            break
        trial = _spectral_terms(ctx.active, middle)
        if trial is None or trial[1] > r2:
            lower_mu = middle
        elif all(map(math.isfinite, trial)):
            upper_mu, values = middle, trial
        else:
            break
    return _reference(ctx, r, threshold)
