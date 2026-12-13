"""Exercise CM1 and CM2 range handling with analytically decided inputs."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "results_v631_curvature_moments"),
    str(ROOT / "results_v635_one_moment"),
]

import curvature
import one_moment


def column(values):
    return np.array(values, dtype=np.complex128).reshape(-1, 1)


def regressions():
    no_interference = np.empty((2, 0), dtype=np.complex128)
    e1 = column([1, 0])
    cancelled = column([1, 0, 0, 0, 2**54, 0, -(2**54), -1])
    h_underflow = column([2**54, 2**54, 0, 0, 0, -(2**54), 1, 0]) * 2.0**450
    C_underflow = column([1, 0, 1, 1, 1, 1, 1, 1]) * 2.0**-550
    cases = [
        ("cancelled desired dot product", np.ones((8, 1)), cancelled,
         np.zeros((8, 3)), 1.0, 0.5, True, ((0.0, False), (2.0**-100, False))),
        ("interference norm underflow with cancelled dot product",
         column([0, 2.0**-450, 0, 0, 0, 0, 0, 0]), h_underflow,
         C_underflow, 2.0**310, 0.0, True, ((0.0, False), (2.0**-520, False))),
        ("interference norm underflow only", e1, e1, column([0, 2.0**-550]),
         1.0, 0.5, True, ((0.0, True), (0.1, True))),
        ("beam scale overflow in float moment", e1 * 2.0**300, e1 * 2.0**-50,
         no_interference, 1.0, 0.5, True, ((0.0, True), (0.1, True))),
        ("nonzero beam whose norm underflows", e1 * 2.0**-550, e1 * 2.0**550,
         no_interference, 1.0, 0.5, True, ((0.0, True), (0.1, True))),
        ("nonzero channel whose norm underflows", e1, e1 * 2.0**-550,
         no_interference, 1.0, 0.0, True, ((0.0, False), (0.1, False))),
        ("zero channel stays on float path", e1, np.zeros_like(e1), no_interference,
         1.0, 0.0, False, ((0.0, False), (0.1, False), (1.0, False))),
        ("ordinary float state, extreme queries", e1, e1, no_interference,
         1.0, 0.5, False, ((math.ulp(0.0), True), (0.1, True), (1.0, False),
                          (np.finfo(float).max, False))),
    ]
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for method, prepare in (("CM1", one_moment.prepare_raw), ("CM2", curvature.ctx_raw)):
            for name, b, h, C, gamma, noise, expect_fallback, queries in cases:
                ctx = prepare(b, h, C, gamma, noise)
                used_fallback = ctx.fallback is not None
                assert used_fallback == expect_fallback, (method, name, used_fallback)
                for rho, expected in queries:
                    decision = curvature.is_certified(ctx, rho)
                    net, _ = curvature.witness(ctx, rho)
                    assert decision == expected, (method, name, rho, decision)
                    assert (net > 0) == expected, (method, name, rho, net)
                    rows.append(dict(method=method, case=name, rho=rho,
                                     fallback=used_fallback, accepted=bool(decision)))
            try:
                prepare(np.zeros_like(e1), e1, no_interference, 1.0, 0.0)
            except ValueError:
                pass
            else:
                raise AssertionError((method, "zero desired beam was accepted"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional JSON result path")
    args = parser.parse_args()
    rows = regressions()
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} range and cancellation decisions across CM1 and CM2.")


if __name__ == "__main__":
    main()
