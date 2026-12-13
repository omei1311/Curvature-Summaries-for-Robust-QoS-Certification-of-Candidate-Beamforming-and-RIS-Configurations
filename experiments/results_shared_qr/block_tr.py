"""Candidate-level BS-block-diagonal trust-region baseline (TR-Block).

In multicell downlink pools where each station transmits on its own antenna
subarray, B = blkdiag(W_0, ..., W_{L-1}) with W_ell in C^{M x K}. TR-Block
factors each station block once per candidate, precomputes the non-serving
interference spectrum -gamma * R_ell R_ell^H once per station block, and updates
only the K x K serving-station block per reached user.
"""

import math
import numpy as np

import certification_v611 as cert
import fast_tr_control


def prepare_candidate_block(users, gamma, n_cells=2):
    """Factor each station block W_ell = Q_ell R_ell and its interference spectrum."""
    K_total = len(users)
    n_total = users[0][0].shape[0]
    M = n_total // n_cells
    K = K_total // n_cells
    gamma = float(gamma)
    blocks = []
    for ell in range(n_cells):
        W_ell = np.column_stack([
            users[ell * K + j][0][ell * M : (ell + 1) * M, 0] for j in range(K)
        ])
        Q_ell, R_ell = np.linalg.qr(W_ell, mode="reduced")
        RRH = R_ell @ R_ell.conj().T
        RRH = (RRH + RRH.conj().T) * 0.5
        mu, V = np.linalg.eigh(RRH)
        mu_pos = np.maximum(0.0, mu)
        V_rev = V[:, ::-1]
        sigma_sq_rev = mu_pos[::-1]
        lam_other = -gamma * sigma_sq_rev
        Q_rot_H = (Q_ell @ V_rev).conj().T
        gram = R_ell.conj().T @ R_ell
        gram = (gram + gram.conj().T) * 0.5
        blocks.append({
            "Q_H": Q_ell.conj().T,
            "R": R_ell,
            "RRH": RRH,
            "gram": gram,
            "beta0_full": math.sqrt(float(mu_pos[-1])),
            "lam_other": lam_other,
            "sigma_sq_rev": sigma_sq_rev,
            "Q_rot_H": Q_rot_H,
        })
    return {"blocks": blocks, "gamma": gamma, "L": n_cells, "M": M, "K": K}


def _submatrix_beta0(gram_s, K, lu):
    if K <= 1:
        return 0.0
    if K == 2:
        return math.sqrt(max(0.0, float(gram_s[1 - lu, 1 - lu].real)))
    mask = [j for j in range(K) if j != lu]
    sub = gram_s[np.ix_(mask, mask)]
    return math.sqrt(max(0.0, float(cert._largest_psd_eigenvalue(sub))))


def prepare_user_block(cand_state, uid, b, h, C, noise):
    """Build per-user spectral cache updating only the serving K x K station block."""
    blocks = cand_state["blocks"]
    gamma = cand_state["gamma"]
    L, M, K = cand_state["L"], cand_state["M"], cand_state["K"]
    s_cell = uid // K
    lu = uid % K
    blk_s = blocks[s_cell]
    gram_s = blk_s["gram"]
    p = float(gram_s[lu, lu].real)

    if L == 2:
        other_beta = blocks[1 - s_cell]["beta0_full"]
    else:
        other_beta = max((blocks[ell]["beta0_full"] for ell in range(L) if ell != s_cell), default=0.0)
    if blk_s["beta0_full"] <= other_beta:
        beta0 = other_beta
    else:
        beta0 = max(other_beta, _submatrix_beta0(gram_s, K, lu))

    h_1d = h[:, 0]
    h_s = h_1d[s_cell * M : (s_cell + 1) * M]
    b_s = b[s_cell * M : (s_cell + 1) * M, 0]
    sig = np.vdot(b_s, h_s)
    sig_sq = float(sig.real * sig.real + sig.imag * sig.imag)
    a = math.sqrt(sig_sq / p) if p > 0.0 else 0.0

    h_Qs = blk_s["Q_H"] @ h_s
    R_s = blk_s["R"]
    z_u = R_s[:, lu]
    A_s = (1.0 + gamma) * np.outer(z_u, z_u.conj()) - gamma * blk_s["RRH"]
    A_s = (A_s + A_s.conj().T) * 0.5
    g_Qs = A_s @ h_Qs
    lam_s, U_s = np.linalg.eigh(A_s)
    w_s = np.abs(U_s.conj().T @ g_Qs) ** 2

    Rh_s = R_s.conj().T @ h_Qs
    inter_sq = max(0.0, float(np.vdot(Rh_s, Rh_s).real) - float(abs(Rh_s[lu]) ** 2))
    g_norm_sq = float(np.sum(w_s))

    if L == 2:
        blk_o = blocks[1 - s_cell]
        o_start = (1 - s_cell) * M
        proj = blk_o["Q_rot_H"] @ h_1d[o_start : o_start + M]
        proj_sq = proj.real * proj.real + proj.imag * proj.imag
        lam_o = blk_o["lam_other"]
        w_o = (lam_o * lam_o) * proj_sq
        inter_sq += float(np.dot(blk_o["sigma_sq_rev"], proj_sq))
        g_norm_sq += float(np.sum(w_o))
        lam_all = np.concatenate((lam_o, lam_s))
        w_all = np.concatenate((w_o, w_s))
    else:
        lam_parts = [lam_s]
        w_parts = [w_s]
        for ell in range(L):
            if ell == s_cell:
                continue
            blk_o = blocks[ell]
            proj = blk_o["Q_rot_H"] @ h_1d[ell * M : (ell + 1) * M]
            proj_sq = proj.real * proj.real + proj.imag * proj.imag
            lam_o = blk_o["lam_other"]
            w_o = (lam_o * lam_o) * proj_sq
            inter_sq += float(np.dot(blk_o["sigma_sq_rev"], proj_sq))
            g_norm_sq += float(np.sum(w_o))
            lam_parts.append(lam_o)
            w_parts.append(w_o)
        lam_all = np.concatenate(lam_parts)
        w_all = np.concatenate(w_parts)

    order = np.argsort(lam_all)
    lam = lam_all[order]
    w = w_all[order]
    I0 = math.sqrt(inter_sq)
    c = sig_sq - gamma * inter_sq - gamma * noise
    cache = {
        "lam": lam,
        "w": w,
        "c": float(c),
        "scale": max(1.0, abs(float(lam[0])), abs(float(lam[-1])), math.sqrt(g_norm_sq)),
    }
    lam_t = tuple(map(float, lam))
    w_t = tuple(map(float, w))
    active = tuple((zv, wv) for zv, wv in zip(lam_t, w_t) if wv > 0.0)
    norm_sq = math.fsum(w_t)
    dir_curv = math.fsum(zv * (wv / norm_sq) for zv, wv in active) if norm_sq > 0 else 0.0
    return fast_tr_control.Context(
        cache, p, a, I0, beta0, float(np.linalg.norm(h_1d)), gamma, noise,
        active, lam_t[0], max(abs(lam_t[0]), abs(lam_t[-1])), math.sqrt(norm_sq),
        dir_curv, w_t[0],
    )


def first_certificate_block(pool, gamma, rho, noise, prepared=None, n_cells=2):
    """First-return traversal building BS-block shared state per reached candidate."""
    for cid, users in enumerate(pool):
        if prepared is None:
            cand_state = prepare_candidate_block(users, gamma, n_cells=n_cells)
            for uid, (b, h, C) in enumerate(users):
                ctx = prepare_user_block(cand_state, uid, b, h, C, noise)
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


def prepare_pool_block(pool, gamma, noise, n_cells=2):
    """Full-pool state preparation for warm queries and build-time measurement."""
    out = []
    for users in pool:
        cand_state = prepare_candidate_block(users, gamma, n_cells=n_cells)
        out.append([
            prepare_user_block(cand_state, uid, b, h, C, noise)
            for uid, (b, h, C) in enumerate(users)
        ])
    return out
