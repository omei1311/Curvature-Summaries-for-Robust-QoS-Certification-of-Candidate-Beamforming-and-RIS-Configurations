"""Exact audit of individual two-moment certificates from binary64 inputs.

The timed implementation proposes a spectral shift and a positive dual
parameter.  This verifier proves or rejects the proposed witness independently,
using rational arithmetic from the original channel and beam arrays.  It
does not certify that an unaccepted instance is infeasible.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt

import numpy as np


ZERO = Fraction(0)
ONE = Fraction(1)
COMPLEX_ZERO = (ZERO, ZERO)
POLICY_TOLERANCE = Fraction.from_float(1e-8)


class ShiftNotValidated(ValueError):
    """The supplied spectral shift cannot be certified by the exact Gram test."""


def _real(value):
    if isinstance(value, Fraction):
        return value
    number = float(value)
    if not isfinite(number):
        raise ValueError("The audit requires finite raw inputs and witness parameters")
    return Fraction.from_float(number)


def _complex(value):
    return _real(value.real), _real(value.imag)


def _add(x, y):
    return x[0] + y[0], x[1] + y[1]


def _subtract(x, y):
    return x[0] - y[0], x[1] - y[1]


def _conjugate(x):
    return x[0], -x[1]


def _multiply(x, y):
    return x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]


def _scale(x, factor):
    return x[0] * factor, x[1] * factor


def _inner(x, y):
    real, imag = ZERO, ZERO
    for (a, b), (c, d) in zip(x, y):
        real += a * c + b * d
        imag += a * d - b * c
    return real, imag


def _norm_sq(x):
    return sum((a * a + b * b for a, b in x), ZERO)


def _sqrt_upper(value):
    """Return a rational dyadic upper bound using an integer square root."""
    if not value:
        return ZERO
    bits = 96
    denominator = 1 << bits
    target = value.numerator << (2 * bits)
    root = isqrt(target // value.denominator)
    if root * root * value.denominator < target:
        root += 1
    return Fraction(root, denominator)


def _assert_gram_shift(interference_columns, gamma, shift):
    """Use exact Hermitian Schur complements to test shift*I-gamma*C^H*C."""
    size = len(interference_columns)
    gram = [[COMPLEX_ZERO for _ in range(size)] for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            entry = _scale(_inner(interference_columns[i], interference_columns[j]), -gamma)
            if i == j:
                entry = _add(entry, (shift, ZERO))
            gram[i][j] = entry
            gram[j][i] = _conjugate(entry)
    for k in range(size):
        pivot, imag = gram[k][k]
        if imag or pivot < 0:
            raise ShiftNotValidated("The proposed shift has a negative exact Gram pivot")
        if not pivot:
            if any(gram[k][j] != COMPLEX_ZERO for j in range(k + 1, size)):
                raise ShiftNotValidated("A zero pivot has a nonzero remaining Gram row")
            continue
        for i in range(k + 1, size):
            term = _scale(gram[i][k], ONE / pivot)
            for j in range(i, size):
                entry = _subtract(gram[i][j], _multiply(term, gram[k][j]))
                gram[i][j] = entry
                gram[j][i] = _conjugate(entry)


def _operator_apply(beam, interference_columns, gamma, vector):
    desired_projection = _inner(beam, vector)
    interference_projection = [
        _scale(_inner(column, vector), gamma) for column in interference_columns
    ]
    product = [_multiply(value, desired_projection) for value in beam]
    for column, projection in zip(interference_columns, interference_projection):
        product = [
            _subtract(value, _multiply(coefficient, projection))
            for value, coefficient in zip(product, column)
        ]
    return product


@dataclass(frozen=True)
class WitnessContext:
    shift: Fraction
    gamma: Fraction
    noise: Fraction
    c: Fraction
    channel_norm_sq: Fraction
    beam_norm_sq: Fraction
    desired_power: Fraction
    interference_power: Fraction
    m0: Fraction
    m1: Fraction
    m2: Fraction


def prepare_witness(b, h, C, gamma, noise, shift):
    """Verify the proposed PSD shift, then recompute nominal terms and moments."""
    beam = [_complex(value) for value in np.asarray(b).ravel()]
    channel = [_complex(value) for value in np.asarray(h).ravel()]
    interference = np.asarray(C)
    if interference.ndim != 2 or len(beam) != len(channel) or interference.shape[0] != len(beam):
        raise ValueError("Invalid channel, beam, and interference matrix shapes")
    columns = [[_complex(value) for value in column] for column in interference.T]
    gamma, noise, shift = _real(gamma), _real(noise), _real(shift)
    if min(gamma, noise, shift) < 0:
        raise ValueError("Gamma, noise power, and the spectral shift must be nonnegative")
    _assert_gram_shift(columns, gamma, shift)
    desired = _norm_sq([_inner(beam, channel)])
    interference_power = _norm_sq([_inner(column, channel) for column in columns])
    gradient = _operator_apply(beam, columns, gamma, channel)
    b_gradient = [
        _add(value, _scale(g, shift))
        for value, g in zip(_operator_apply(beam, columns, gamma, gradient), gradient)
    ]
    m0, m2 = _norm_sq(gradient), _norm_sq(b_gradient)
    m1, imag = _inner(gradient, b_gradient)
    if imag or m1 < 0 or m1 * m1 > m0 * m2 or (not m1 and m2):
        raise ArithmeticError("Invalid moments after exact PSD verification")
    return WitnessContext(
        shift=shift, gamma=gamma, noise=noise,
        c=desired - gamma * (interference_power + noise),
        channel_norm_sq=_norm_sq(channel), beam_norm_sq=_norm_sq(beam),
        desired_power=desired, interference_power=interference_power, m0=m0, m1=m1, m2=m2,
    )


def verify_witness(ctx, rho, s):
    """Check a proposed lower-bound witness against the common threshold.

    The radius is the supplied IEEE binary64 relative radius times the exact
    norm of the supplied channel. The shift proven above replaces gamma times
    the squared spectral norm in the common threshold, giving an upper bound.
    Reported floats are for display only. All decisions use rationals.
    """
    rho = _real(rho)
    if rho < 0:
        raise ValueError("A relative radius must be nonnegative")
    r2 = rho * rho * ctx.channel_norm_sq
    if not r2:
        lower = ctx.c
    elif not ctx.m0:
        lower = ctx.c - ctx.shift * r2
    else:
        if s is None or (s := _real(s)) <= 0:
            raise ValueError("A nontrivial witness requires a strictly positive dual parameter")
        correction = ctx.m1 * ctx.m1 / (s * ctx.m1 + ctx.m2) if ctx.m1 else ZERO
        resolvent_upper = (ctx.m0 - correction) / s
        lower = ctx.c - (ctx.shift + s) * r2 - resolvent_upper
    c_up = ctx.desired_power + ctx.gamma * (ctx.interference_power + ctx.noise)
    linear_up = 2 * (
        _sqrt_upper(r2 * ctx.beam_norm_sq * ctx.desired_power)
        + _sqrt_upper(r2 * ctx.gamma * ctx.shift * ctx.interference_power)
    )
    quadratic_up = r2 * (ctx.beam_norm_sq + ctx.shift)
    tau_upper = POLICY_TOLERANCE * max(ONE, c_up, linear_up, quadratic_up)
    slack = lower - tau_upper
    def _disp(val):
        try:
            return float(val)
        except OverflowError:
            return float("inf") if val > 0 else float("-inf")

    return {
        "verified": slack > 0,
        "lower_bound": _disp(lower),
        "tau_upper": _disp(tau_upper),
        "slack": _disp(slack),
    }
