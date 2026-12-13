"""Candidate-level shared thin-QR and Gram baseline (TR-Shared)."""

import math
import numpy as np

import certification_v611 as cert
import fast_tr_control


def prepare_candidate_shared(users, gamma):
    """Factor candidate beam matrix B = Q R_B once and form B^H B."""
    B = np.column_stack([u[0] for u in users])
    Q, RB = np.linalg.qr(B, mode="reduced")
    RB_RBH = RB @ RB.conj().T
    gram = B.conj().T @ B
    gram = (gram + gram.conj().T) * 0.5
    return {
        "Q": Q,
        "RB": RB,
        "RB_RBH": RB_RBH,
        "gram": gram,
        "gamma": float(gamma),
        "K": len(users),
    }


def prepare_user_shared(cand_state, uid, b, h, C, noise):
    """Build per-user compressed trust-region cache reusing candidate QR and Gram."""
    Q = cand_state["Q"]
    RB = cand_state["RB"]
    RB_RBH = cand_state["RB_RBH"]
    gram = cand_state["gram"]
    gamma = cand_state["gamma"]
    K = cand_state["K"]
    mask = [j for j in range(K) if j != uid]
    p = float(np.real(gram[uid, uid]))
    sub = gram[np.ix_(mask, mask)]
    beta0 = math.sqrt(max(0.0, float(cert._largest_psd_eigenvalue(sub))))
    a = float(abs(np.vdot(b, h)) / math.sqrt(p)) if p > 0.0 else 0.0
    I0 = float(np.linalg.norm(C.conj().T @ h))
    h_Q = Q.conj().T @ h
    z_u = RB[:, uid]
    A_Q = (1.0 + gamma) * np.outer(z_u, z_u.conj()) - gamma * RB_RBH
    A_Q = (A_Q + A_Q.conj().T) * 0.5
    g_Q = A_Q @ h_Q
    lam, U = np.linalg.eigh(A_Q)
    w = np.abs(U.conj().T @ g_Q).ravel() ** 2
    c = float(abs(np.vdot(b, h)) ** 2) - gamma * (I0 * I0) - gamma * noise
    cache = {
        "lam": lam,
        "w": w,
        "c": float(c),
        "scale": max(1.0, float(np.max(np.abs(lam))), float(np.linalg.norm(g_Q))),
    }
    lam_t = tuple(map(float, lam))
    w_t = tuple(map(float, w))
    active = tuple((zv, wv) for zv, wv in zip(lam_t, w_t) if wv > 0.0)
    norm_sq = math.fsum(w_t)
    dir_curv = math.fsum(zv * (wv / norm_sq) for zv, wv in active) if norm_sq > 0 else 0.0
    return fast_tr_control.Context(
        cache, p, a, I0, beta0, float(np.linalg.norm(h)), gamma, noise,
        active, lam_t[0], max(abs(lam_t[0]), abs(lam_t[-1])), math.sqrt(norm_sq),
        dir_curv, w_t[0],
    )


def first_certificate_shared(pool, gamma, rho, noise, prepared=None):
    """First-return traversal building shared state lazily per reached candidate."""
    for cid, users in enumerate(pool):
        if prepared is None:
            cand_state = prepare_candidate_shared(users, gamma)
            for uid, (b, h, C) in enumerate(users):
                ctx = prepare_user_shared(cand_state, uid, b, h, C, noise)
                if not fast_tr_control.is_certified(ctx, rho):
                    break
            else:
                return cid
        else:
            for uid in range(len(users)):
                if not fast_tr_control.is_certified(prepared[cid][uid], rho):
                    break
            else:
                return cid
    return None


def prepare_pool_shared(pool, gamma, noise):
    """Full-pool state preparation for warm queries and build-time measurement."""
    out = []
    for users in pool:
        cand_state = prepare_candidate_shared(users, gamma)
        out.append([
            prepare_user_shared(cand_state, uid, b, h, C, noise)
            for uid, (b, h, C) in enumerate(users)
        ])
    return out
