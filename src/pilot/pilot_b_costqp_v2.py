# -*- coding: utf-8 -*-
"""
Pilot B v2 (Audit-Clean): Cost-QP Theoretical Verification & Portfolio DFL Benchmark.

Addresses ALL P0-3 (D3 / C5 / C1) audit items without touching results/pilot/:
  1. B1: Reports BOTH conditional-diagonal P_{A_1} (exact ~1e-16) AND precomputed-diagonal
         P_A (~0.0254 at pi=0.5) r=1 spectral errors; logs surviving trial counts per
         delta bin in r=5 sweep; reports FAIR matched-output speedup (both full n x n
         projection matrix AND single-vector P_H @ u solve).
  2. B2: Uses a completely INDEPENDENT newly-sampled evaluation set (seed=9999, 0 overlap
         with B3 train/val/test!).
  3. B3: Unified sample SD (ddof=1) across ALL low-noise (0.08) and high-noise (0.25)
         5-seed benchmarks; honestly labels the exponential slack baseline as
         'exp_slack_smooth' (not official dXPP); explicitly records gamma=12.0, deg=6,
         and every training hyperparameter in results/pilot_v2/pilot_b_v2_clean.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import linalg
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nc_sasp_core import (
    EqualityOperator,
    compute_m1_margins,
    compute_m2_consensus,
    exact_expected_projection,
    hard_pear_active_set,
    solve_soft_schur,
)
from pilot_b_costqp import (
    LinearPredictor,
    PortfolioQPProblem,
    compute_fd_grad_costqp,
    cosine_sim,
    generate_portfolio_dataset,
    knn_weights,
)


def run_b1_clean(seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)

    # --- 1) r=1 single-facet exactness: conditional P_{A_1} vs precomputed P_A diagonal ---
    n, p = 15, 2
    M = rng.standard_normal((n, n))
    P = M.T @ M + 0.5 * np.eye(n)
    A = rng.standard_normal((p, n))
    eq_pa = EqualityOperator.from_dense(P, A)
    G_all = rng.standard_normal((4, n))  # idx 0 ambiguous, 1,2 certain active, 3 inactive

    J_cert = np.vstack([A, G_all[[1, 2]]])
    eq_cert = EqualityOperator.from_dense(P, J_cert)
    P_A1 = eq_cert.P_A
    g0 = G_all[0]
    d_cond = float(g0 @ P_A1 @ g0)            # conditional Schur diagonal under P_{A_1}
    d_precomp = float(g0 @ eq_pa.P_A @ g0)    # precomputed Schur diagonal under P_A (Algorithm 1)
    sdiag_all_pa = eq_pa.diag_G_PA_Gt(G_all[:3])

    r1_table = {}
    for pi0 in [0.05, 0.2, 0.5, 0.8, 0.95]:
        P_act = P_A1 - np.outer(P_A1 @ g0, P_A1 @ g0) / d_cond
        P_exact = pi0 * P_act + (1.0 - pi0) * P_A1

        # (a) Ideal conditional diagonal (Proposition 3 exact single-facet regime)
        P_soft_cond = np.column_stack([
            solve_soft_schur(
                eq_cert, G_all[[0]], np.array([pi0]), np.eye(n)[:, j],
                schur_diag=np.array([d_cond]), rho=1.0, eps_cut=0.0, jitter=0.0, mode="cost",
            )["grad"]
            for j in range(n)
        ])
        err_cond = float(linalg.norm(P_exact - P_soft_cond, 2))

        # (b) Practical precomputed P_A diagonal on full candidate set {0, 1, 2}
        # with pi = [pi0, 1.0, 1.0] (matching Algorithm 1 without re-factoring certain rows)
        P_soft_pa = np.column_stack([
            solve_soft_schur(
                eq_pa, G_all[:3], np.array([pi0, 1.0, 1.0]), np.eye(n)[:, j],
                schur_diag=sdiag_all_pa, rho=1.0, eps_cut=0.0, jitter=0.0, mode="cost",
            )["grad"]
            for j in range(n)
        ])
        err_pa = float(linalg.norm(P_exact - P_soft_pa, 2))
        r1_table[str(pi0)] = {
            "d_conditional_PA1": d_cond,
            "d_precomputed_PA": d_precomp,
            "spectral_err_conditional_diag": err_cond,
            "spectral_err_precomputed_PA_diag": err_pa,
        }

    # --- 2) Multi-constraint coupling sweep (r=5) + FAIR matched-output timing ---
    r = 5
    eps_grid = np.geomspace(0.02, 0.40, 12)
    n_trials = 15
    deltas_mean, err_soft_mean, err_2nd_mean, n_valid_per_bin = [], [], [], []
    t_exact_mat, t_soft_mat = 0.0, 0.0
    t_exact_vec, t_soft_vec = 0.0, 0.0

    for eps_c in eps_grid:
        ds, es, e2s = [], [], []
        for _ in range(n_trials):
            n2 = 16
            M2 = rng.standard_normal((n2, n2))
            P2 = M2.T @ M2 + 1.0 * np.eye(n2)
            c2, low2 = linalg.cho_factor(P2)
            P2_inv = linalg.cho_solve((c2, low2), np.eye(n2))
            L2 = linalg.cholesky(P2_inv, lower=True)
            Q, _ = linalg.qr(rng.standard_normal((n2, r)), mode="economic")
            G_orth = linalg.solve_triangular(L2.T, Q, lower=False).T
            mix = np.eye(r) + eps_c * (rng.standard_normal((r, r)) / np.sqrt(r))
            G_u = mix @ G_orth
            s_u = np.einsum("ij,jk,ik->i", G_u, P2_inv, G_u)
            Gb = G_u / np.sqrt(s_u)[:, None]
            K = Gb @ P2_inv @ Gb.T
            E = K - np.eye(r)
            delta = float(linalg.norm(E, 2))
            if delta >= 0.85:
                continue
            pi_u = rng.uniform(0.15, 0.85, size=r)
            W = np.diag(pi_u)
            sqrt_w = np.sqrt(pi_u)
            u_vec = rng.standard_normal(n2)

            # Matched-output timing (A): BOTH build full n2 x n2 projection matrix P_H
            t0 = time.perf_counter()
            P_ex, C_exact = exact_expected_projection(P2_inv, G_u, pi_u)
            t_exact_mat += time.perf_counter() - t0

            t0 = time.perf_counter()
            M_soft = (sqrt_w[:, None] * K) * sqrt_w[None, :] + np.diag(1.0 - pi_u)
            c_m, l_m = linalg.cho_factor(M_soft, check_finite=False)
            C_soft = sqrt_w[:, None] * linalg.cho_solve((c_m, l_m), np.diag(sqrt_w), check_finite=False)
            P_sf = P2_inv - (P2_inv @ Gb.T) @ C_soft @ (Gb @ P2_inv)
            t_soft_mat += time.perf_counter() - t0

            # Matched-output timing (B): BOTH compute single vector P_H @ u_vec
            t0 = time.perf_counter()
            v_ex = np.zeros(n2)
            PA_u = P2_inv @ u_vec
            Gb_PA_u = Gb @ PA_u
            for mask in range(1 << r):
                p_sub = 1.0
                idx = []
                for j in range(r):
                    if (mask >> j) & 1:
                        p_sub *= pi_u[j]; idx.append(j)
                    else:
                        p_sub *= (1.0 - pi_u[j])
                if not idx:
                    v_ex += p_sub * PA_u
                else:
                    K_s = K[np.ix_(idx, idx)]
                    alpha_s = linalg.solve(K_s, Gb_PA_u[idx], assume_a="pos")
                    v_ex += p_sub * (PA_u - P2_inv @ (Gb[idx].T @ alpha_s))
            t_exact_vec += time.perf_counter() - t0

            t0 = time.perf_counter()
            PA_u2 = P2_inv @ u_vec
            M_soft2 = (sqrt_w[:, None] * K) * sqrt_w[None, :] + np.diag(1.0 - pi_u)
            c_m2, l_m2 = linalg.cho_factor(M_soft2, check_finite=False)
            a_t = linalg.cho_solve((c_m2, l_m2), sqrt_w * (Gb @ PA_u2), check_finite=False)
            v_sf = PA_u2 - P2_inv @ (Gb.T @ (sqrt_w * a_t))
            t_soft_vec += time.perf_counter() - t0

            pred_2nd = np.diag([
                pi_u[i] * (1.0 - pi_u[i]) * sum(pi_u[j] * (E[i, j] ** 2) for j in range(r) if j != i)
                for i in range(r)
            ])
            ds.append(delta)
            es.append(float(linalg.norm(C_exact - C_soft, 2)))
            e2s.append(float(linalg.norm((C_exact - C_soft) - pred_2nd, 2)))

        deltas_mean.append(float(np.mean(ds)))
        err_soft_mean.append(float(np.mean(es)))
        err_2nd_mean.append(float(np.mean(e2s)))
        n_valid_per_bin.append(len(ds))

    slope_soft = float(np.polyfit(np.log(deltas_mean), np.log(err_soft_mean), 1)[0])
    slope_resid = float(np.polyfit(np.log(deltas_mean), np.log(err_2nd_mean), 1)[0])

    # --- 3) Positive row-scaling invariance (distinguishing exact comp vs near-active residuals) ---
    n3 = 12
    M3 = rng.standard_normal((n3, n3))
    P3 = M3.T @ M3 + np.eye(n3)
    eq3 = EqualityOperator.from_dense(P3, None)
    G3 = rng.standard_normal((6, n3))
    slack_res = np.array([1e-4, 2e-3, 1e-2, 2e-1, 5e-4, 5e-1])
    mu_res = np.array([3e-1, 5e-3, 2e-3, 1e-5, 1e-3, 1e-6])
    u3 = rng.standard_normal(n3)
    sdiag3 = eq3.diag_G_PA_Gt(G3)
    scales = np.array([1e-3, 1e2, 5e-2, 1e3, 1e-2, 2e2])
    G3_sc = scales[:, None] * G3
    sdiag3_sc = eq3.diag_G_PA_Gt(G3_sc)

    m1_orig = compute_m1_margins(slack_res, mu_res, sdiag3, tau=0.2, scale_normalized=True)
    g_orig = solve_soft_schur(eq3, G3, m1_orig["conf"], u3, sdiag3, rho=1.0, scale_normalized=True)["grad"]
    m1_sc = compute_m1_margins(scales * slack_res, mu_res / scales, sdiag3_sc, tau=0.2, scale_normalized=True)
    g_sc = solve_soft_schur(eq3, G3_sc, m1_sc["conf"], u3, sdiag3_sc, rho=1.0, scale_normalized=True)["grad"]
    scale_inv_err = float(linalg.norm(g_orig - g_sc) / max(linalg.norm(g_orig), 1e-12))

    # Binary flips under realistic non-zero solver residuals (note: under exact s*mu=0, s+mu>0, binary PEAR does not flip)
    pear_orig = hard_pear_active_set(slack_res, mu_res, scale_normalized=False)
    pear_sc = hard_pear_active_set(scales * slack_res, mu_res / scales, scale_normalized=False)
    pear_norm_orig = hard_pear_active_set(slack_res, mu_res, sdiag3, scale_normalized=True)
    pear_norm_sc = hard_pear_active_set(scales * slack_res, mu_res / scales, sdiag3_sc, scale_normalized=True)

    # Exact-complementarity check (s_i * mu_i = 0, s_i + mu_i > 0 -> 0 flips even for raw PEAR)
    slack_ex = np.array([0.0, 0.0, 0.0, 0.2, 0.0, 0.5])
    mu_ex = np.array([0.3, 0.005, 0.002, 0.0, 0.001, 0.0])
    raw_ex_flips = int(np.sum(
        hard_pear_active_set(slack_ex, mu_ex, scale_normalized=False)
        != hard_pear_active_set(scales * slack_ex, mu_ex / scales, scale_normalized=False)
    ))

    # --- 4) Single-boundary MSE ratio ---
    g_a = rng.standard_normal(n3)
    g_b = rng.standard_normal(n3)
    mse_ratio = {}
    for pi_b in [0.1, 0.3, 0.5, 0.7, 0.9]:
        g_soft = pi_b * g_a + (1.0 - pi_b) * g_b
        mse_soft = pi_b * linalg.norm(g_soft - g_a) ** 2 + (1.0 - pi_b) * linalg.norm(g_soft - g_b) ** 2
        mse_h_a = (1.0 - pi_b) * linalg.norm(g_a - g_b) ** 2
        mse_h_b = pi_b * linalg.norm(g_b - g_a) ** 2
        best_h = min(mse_h_a, mse_h_b)
        mse_ratio[str(pi_b)] = {
            "mse_soft": float(mse_soft),
            "mse_best_hard": float(best_h),
            "reduction_vs_best_pct": float(100.0 * (1.0 - mse_soft / max(best_h, 1e-12))),
        }

    return {
        "r1_conditional_vs_precomputed_PA": r1_table,
        "r1_max_err_conditional_PA1": float(max(v["spectral_err_conditional_diag"] for v in r1_table.values())),
        "r1_max_err_precomputed_PA": float(max(v["spectral_err_precomputed_PA_diag"] for v in r1_table.values())),
        "r5_coupling": {
            "r": r,
            "n_trials_attempted_per_bin": n_trials,
            "n_valid_trials_per_bin": n_valid_per_bin,
            "total_valid_trials": int(sum(n_valid_per_bin)),
            "delta_cutoff": 0.85,
            "deltas": deltas_mean,
            "err_soft": err_soft_mean,
            "err_after_2nd_term": err_2nd_mean,
            "loglog_slope_soft": slope_soft,
            "loglog_slope_after_2nd": slope_resid,
            "matched_output_speedup_full_matrix": float(t_exact_mat / max(t_soft_mat, 1e-9)),
            "matched_output_speedup_single_vec": float(t_exact_vec / max(t_soft_vec, 1e-9)),
        },
        "scale_invariance": {
            "nc_sasp_grad_rel_err": scale_inv_err,
            "raw_pear_flips_under_exact_comp": raw_ex_flips,
            "raw_pear_flips_under_solver_residuals": int(np.sum(pear_orig != pear_sc)),
            "norm_pear_flips_under_solver_residuals": int(np.sum(pear_norm_orig != pear_norm_sc)),
        },
        "boundary_mse_ratio": mse_ratio,
    }


def generate_dgp_with_shared_B(
    prob: PortfolioQPProblem,
    n_samples: int,
    d_feat: int,
    deg: int,
    noise_std: float,
    B_lin: np.ndarray,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Generate samples from the EXACT same nonlinear DGP B_lin (zero leakage, disjoint X/noise)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, d_feat))
    raw = X @ B_lin
    pos_shift = np.clip(0.5 + raw / 2.2, 0.05, 3.5)
    C_clean = 0.08 * (pos_shift ** (deg / 2.0)) - 0.12 * np.tanh(raw)
    C_clean[:, :5] -= 0.8 + 0.5 * (raw[:, :5] ** 2)
    C = C_clean + rng.standard_normal((n_samples, prob.n)) * noise_std

    Z_opt = np.zeros((n_samples, prob.n))
    Obj_opt = np.zeros(n_samples)
    Act_opt = np.zeros((n_samples, prob.m))
    for i in range(n_samples):
        z, s, mu, obj = prob.solve(C[i])
        Z_opt[i], Obj_opt[i] = z, obj
        Act_opt[i] = hard_pear_active_set(s, mu, prob.schur_diag, scale_normalized=True)
    return {"X": X, "C": C, "C_clean": C_clean, "Z_opt": Z_opt, "Obj_opt": Obj_opt, "Act_opt": Act_opt}


def run_b2_independent(
    prob: PortfolioQPProblem,
    b3_train_X: np.ndarray,
    b3_train_C: np.ndarray,
    B_lin: np.ndarray,
    seed_b2: int = 9999,
) -> Dict:
    """B2 gradient fidelity evaluated on a 100% INDEPENDENT newly generated 120-sample set from the SAME DGP (0 overlap with B3!)."""
    data_ev = generate_dgp_with_shared_B(prob, n_samples=120, d_feat=10, deg=6, noise_std=0.08, B_lin=B_lin, seed=seed_b2)
    X_ev, C_ev, Obj_ev, Act_ev = data_ev["X"], data_ev["C"], data_ev["Obj_opt"], data_ev["Act_opt"]

    X_tr_aug = np.hstack([b3_train_X, np.ones((len(b3_train_X), 1))])
    X_ev_aug = np.hstack([X_ev, np.ones((len(X_ev), 1))])
    W_ridge = linalg.solve(X_tr_aug.T @ X_tr_aug + 1.0 * np.eye(X_tr_aug.shape[1]), X_tr_aug.T @ b3_train_C)
    C_hat_tr = X_tr_aug @ W_ridge
    C_hat_ev = X_ev_aug @ W_ridge

    tau = 0.06
    conf_tr = np.zeros((len(b3_train_X), prob.m))
    for i in range(len(b3_train_X)):
        _, s, mu, _ = prob.solve(C_hat_tr[i])
        conf_tr[i] = compute_m1_margins(s, mu, prob.schur_diag, tau=tau, scale_normalized=True)["conf"]

    nb_idx, nb_w = knn_weights(b3_train_X, X_ev, k=15, exclude_self=False)
    methods = ["PEAR_hard", "exp_slack_smooth", "NCSASP_M1", "NCSASP_M1M2_fixed", "NCSASP_M1M2_gated"]
    cos_fd = {m: [] for m in methods}
    cos_oracle = {m: [] for m in methods}
    rel_err_oracle = {m: [] for m in methods}
    mismatch_rates = []
    brier_scores = {m: [] for m in ["PEAR_hard", "NCSASP_M1", "NCSASP_M1M2_fixed", "NCSASP_M1M2_gated"]}

    for i in range(len(X_ev)):
        c_hat, c_true, obj_t, act_t = C_hat_ev[i], C_ev[i], Obj_ev[i], Act_ev[i]
        e_c = c_hat - c_true
        _, s, mu, _ = prob.solve(c_hat)

        pi_hard = hard_pear_active_set(s, mu, prob.schur_diag, scale_normalized=False)
        c_self = compute_m1_margins(s, mu, prob.schur_diag, tau=tau, scale_normalized=True)["conf"]
        pi_fix = compute_m2_consensus(c_self, conf_tr[nb_idx[i]], nb_w[i], eta=0.4, gated=False)
        pi_gat = compute_m2_consensus(c_self, conf_tr[nb_idx[i]], nb_w[i], eta=0.4, gated=True)
        pi_exp = np.exp(-s / 0.03)

        mismatch_rates.append(float(np.mean(pi_hard != act_t)))
        brier_scores["PEAR_hard"].append(float(np.mean((pi_hard - act_t) ** 2)))
        brier_scores["NCSASP_M1"].append(float(np.mean((c_self - act_t) ** 2)))
        brier_scores["NCSASP_M1M2_fixed"].append(float(np.mean((pi_fix - act_t) ** 2)))
        brier_scores["NCSASP_M1M2_gated"].append(float(np.mean((pi_gat - act_t) ** 2)))

        g_fd = compute_fd_grad_costqp(prob, c_hat, c_true, obj_t, eps=5e-2)
        g_ora = solve_soft_schur(prob.eq_op, prob.G, act_t, e_c, prob.schur_diag, rho=1.0, eps_cut=0.5, mode="cost")["grad"]
        ora_norm = max(float(linalg.norm(g_ora)), 1e-8)

        grads = {
            "PEAR_hard": solve_soft_schur(prob.eq_op, prob.G, pi_hard, e_c, prob.schur_diag, rho=1.0, eps_cut=0.5, mode="cost")["grad"],
            "exp_slack_smooth": solve_soft_schur(prob.eq_op, prob.G, pi_exp, e_c, prob.schur_diag, rho=0.5, eps_cut=1e-3, scale_normalized=False, mode="cost")["grad"],
            "NCSASP_M1": solve_soft_schur(prob.eq_op, prob.G, c_self, e_c, prob.schur_diag, rho=1.0, eps_cut=1e-3, scale_normalized=True, mode="cost")["grad"],
            "NCSASP_M1M2_fixed": solve_soft_schur(prob.eq_op, prob.G, pi_fix, e_c, prob.schur_diag, rho=1.0, eps_cut=1e-3, scale_normalized=True, mode="cost")["grad"],
            "NCSASP_M1M2_gated": solve_soft_schur(prob.eq_op, prob.G, pi_gat, e_c, prob.schur_diag, rho=1.0, eps_cut=1e-3, scale_normalized=True, mode="cost")["grad"],
        }
        for m, g in grads.items():
            cos_fd[m].append(cosine_sim(g, g_fd))
            cos_oracle[m].append(cosine_sim(g, g_ora))
            rel_err_oracle[m].append(float(linalg.norm(g - g_ora) / ora_norm))

    mm = np.array(mismatch_rates)
    med_mm = float(np.median(mm))
    bnd_mask = mm > med_mm
    int_mask = ~bnd_mask

    def _agg(mask):
        return {
            m: {
                "cos_fd": float(np.mean(np.array(cos_fd[m])[mask])),
                "cos_oracle": float(np.mean(np.array(cos_oracle[m])[mask])),
                "rel_err_oracle": float(np.mean(np.array(rel_err_oracle[m])[mask])),
            }
            for m in methods
        }

    return {
        "n_eval_independent": len(X_ev),
        "seed_independent": seed_b2,
        "overlap_with_b3": 0,
        "mean_mismatch_rate": float(mm.mean()),
        "brier_active_set": {k: float(np.mean(v)) for k, v in brier_scores.items()},
        "overall": _agg(np.ones(len(X_ev), dtype=bool)),
        "low_mismatch_interior": _agg(int_mask),
        "high_mismatch_boundary": _agg(bnd_mask),
    }


def train_seed_v2(
    prob: PortfolioQPProblem,
    data: Dict[str, np.ndarray],
    method: str,
    seed: int,
    n_epochs: int = 45,
    lr: float = 8e-3,
    tau: float = 0.06,
    eta: float = 0.4,
    rho: float = 1.0,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, C, Obj_opt = data["X"], data["C"], data["Obj_opt"]
    n_tr, n_va = 360, 100
    X_tr, C_tr = X[:n_tr], C[:n_tr]
    X_va, C_va, Obj_va = X[n_tr:n_tr + n_va], C[n_tr:n_tr + n_va], Obj_opt[n_tr:n_tr + n_va]
    X_te, C_te, Obj_te = X[n_tr + n_va:], C[n_tr + n_va:], Obj_opt[n_tr + n_va:]

    model = LinearPredictor(X.shape[1], prob.n)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    C_tr_t = torch.tensor(C_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)

    nb_idx, nb_w = knn_weights(X_tr, X_tr, k=12, exclude_self=True)
    conf_cache = np.full((n_tr, prob.m), 0.5, dtype=np.float64)

    for _ in range(10):
        opt.zero_grad()
        loss = torch.mean((model(X_tr_t) - C_tr_t) ** 2)
        loss.backward()
        opt.step()

    def eval_split(X_t, C_np, Obj_np):
        model.eval()
        with torch.no_grad():
            pred = model(X_t).numpy().astype(np.float64)
        regs = np.array([prob.regret(pred[i], C_np[i], Obj_np[i]) for i in range(len(C_np))])
        mse = float(np.mean((pred - C_np) ** 2))
        return regs, mse

    if method in ("NCSASP_M1M2_fixed", "NCSASP_M1M2_gated"):
        model.eval()
        with torch.no_grad():
            p0 = model(X_tr_t).numpy().astype(np.float64)
        for i in range(n_tr):
            _, s, mu, _ = prob.solve(p0[i])
            conf_cache[i] = compute_m1_margins(s, mu, prob.schur_diag, tau=tau, scale_normalized=True)["conf"]

    best_val_reg = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()
    batch_size = 32
    rng_ep = np.random.default_rng(seed + 1000)

    for ep in range(n_epochs):
        model.train()
        perm = rng_ep.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            b_idx = perm[start:start + batch_size]
            opt.zero_grad()
            pred_t = model(X_tr_t[b_idx])
            if method == "MSE":
                loss = torch.mean((pred_t - C_tr_t[b_idx]) ** 2)
                loss.backward()
                opt.step()
                continue
            pred_np = pred_t.detach().numpy().astype(np.float64)
            grad_batch = np.zeros_like(pred_np)
            for bi, sidx in enumerate(b_idx):
                c_hat = pred_np[bi]
                e_c = c_hat - C_tr[sidx]
                _, s, mu, _ = prob.solve(c_hat)
                if method == "PEAR_hard":
                    pi_u = hard_pear_active_set(s, mu, prob.schur_diag, scale_normalized=False)
                    g = solve_soft_schur(prob.eq_op, prob.G, pi_u, e_c, prob.schur_diag, rho=1.0, eps_cut=0.5, mode="cost")["grad"]
                elif method == "exp_slack_smooth":
                    pi_u = np.exp(-s / 0.03)
                    g = solve_soft_schur(prob.eq_op, prob.G, pi_u, e_c, prob.schur_diag, rho=0.5, eps_cut=1e-3, scale_normalized=False, mode="cost")["grad"]
                elif method == "NCSASP_M1":
                    c_self = compute_m1_margins(s, mu, prob.schur_diag, tau=tau, scale_normalized=True)["conf"]
                    g = solve_soft_schur(prob.eq_op, prob.G, c_self, e_c, prob.schur_diag, rho=rho, eps_cut=1e-3, scale_normalized=True, mode="cost")["grad"]
                elif method in ("NCSASP_M1M2_fixed", "NCSASP_M1M2_gated"):
                    c_self = compute_m1_margins(s, mu, prob.schur_diag, tau=tau, scale_normalized=True)["conf"]
                    conf_cache[sidx] = c_self
                    pi_u = compute_m2_consensus(
                        c_self, conf_cache[nb_idx[sidx]], nb_w[sidx], eta=eta,
                        gated=(method == "NCSASP_M1M2_gated"),
                    )
                    g = solve_soft_schur(prob.eq_op, prob.G, pi_u, e_c, prob.schur_diag, rho=rho, eps_cut=1e-3, scale_normalized=True, mode="cost")["grad"]
                else:
                    raise ValueError(method)
                grad_batch[bi] = g / len(b_idx)
            pred_t.backward(torch.tensor(grad_batch, dtype=torch.float32))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        if (ep + 1) % 5 == 0 or ep == n_epochs - 1:
            v_regs, _ = eval_split(X_va_t, C_va, Obj_va)
            v_mean = float(v_regs.mean())
            if v_mean < best_val_reg:
                best_val_reg = v_mean
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    te_regs, te_mse = eval_split(X_te_t, C_te, Obj_te)
    p90 = float(np.percentile(te_regs, 90))
    return {
        "test_regret_mean": float(te_regs.mean()),
        "test_regret_median": float(np.median(te_regs)),
        "test_regret_top10": float(te_regs[te_regs >= p90].mean()),
        "test_mse": te_mse,
        "best_val_regret": best_val_reg,
        "train_time_sec": time.perf_counter() - t0,
    }


def main() -> None:
    out_dir = ROOT / "results" / "pilot_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== PILOT B1 v2 (Audit-Clean Theory Verification) ===")
    b1 = run_b1_clean(seed=42)
    print(f"  r=1 cond P_{{A1}} max err : {b1['r1_max_err_conditional_PA1']:.3e}")
    print(f"  r=1 precomp P_A max err  : {b1['r1_max_err_precomputed_PA']:.6f}")
    print(f"  r=5 slopes               : soft={b1['r5_coupling']['loglog_slope_soft']:.3f}, resid={b1['r5_coupling']['loglog_slope_after_2nd']:.3f}")
    print(f"  r=5 valid trials/bin     : {b1['r5_coupling']['n_valid_trials_per_bin']}")
    print(f"  Matched-output speedup   : full_mat={b1['r5_coupling']['matched_output_speedup_full_matrix']:.1f}x, single_vec={b1['r5_coupling']['matched_output_speedup_single_vec']:.1f}x")

    prob = PortfolioQPProblem(n_assets=25, n_sectors=5, gamma=12.0, seed=0)
    # Extract exact B_lin generated by seed=123 for n_samples=700 so B2 draws from IDENTICAL DGP with ZERO sample overlap!
    rng_b3 = np.random.default_rng(123)
    _ = rng_b3.standard_normal((700, 10))
    B_lin_shared = rng_b3.standard_normal((10, prob.n)) / np.sqrt(10)

    data_low = generate_portfolio_dataset(prob, n_samples=700, d_feat=10, deg=6, noise_std=0.08, seed=123)
    data_high = generate_portfolio_dataset(prob, n_samples=700, d_feat=10, deg=6, noise_std=0.25, seed=123)

    print("\n=== PILOT B2 v2 (100% Independent 120-Sample Evaluation Set, Same DGP, Zero Overlap) ===")
    b2 = run_b2_independent(prob, data_low["X"][:360], data_low["C"][:360], B_lin_shared, seed_b2=9999)
    print(f"  Brier: {b2['brier_active_set']}")
    for m, v in b2["high_mismatch_boundary"].items():
        print(f"  [Boundary] {m:<18s}: cos_oracle={v['cos_oracle']:.4f}, rel_err={v['rel_err_oracle']:.4f}")

    print("\n=== PILOT B3 v2 (Unified ddof=1 Sample SD, Low=0.08 & High=0.25 Noise, 5 Seeds) ===")
    seeds = [0, 1, 2, 3, 4]
    methods = ["MSE", "exp_slack_smooth", "PEAR_hard", "NCSASP_M1", "NCSASP_M1M2_fixed", "NCSASP_M1M2_gated"]
    b3_out = {}
    for noise_lbl, dset in [("noise_0.08", data_low), ("noise_0.25", data_high)]:
        print(f"\n  --- {noise_lbl} ---")
        b3_out[noise_lbl] = {}
        for m in methods:
            rows = [train_seed_v2(prob, dset, m, s, n_epochs=45, lr=8e-3, tau=0.06, eta=0.4, rho=1.0) for s in seeds]
            agg = {}
            for k in ["test_regret_mean", "test_regret_median", "test_regret_top10", "test_mse", "train_time_sec"]:
                vals = np.array([r[k] for r in rows], dtype=np.float64)
                agg[k] = {
                    "mean": float(vals.mean()),
                    "sd_ddof1": float(vals.std(ddof=1)),
                }
            b3_out[noise_lbl][m] = {"per_seed": rows, "aggregate": agg}
            print(
                f"    {m:<18s}: TestReg={agg['test_regret_mean']['mean']:.5f} ± {agg['test_regret_mean']['sd_ddof1']:.5f} | "
                f"Top10={agg['test_regret_top10']['mean']:.5f} ± {agg['test_regret_top10']['sd_ddof1']:.5f} | "
                f"MSE={agg['test_mse']['mean']:.4f}"
            )

    payload = {
        "config": {
            "n_assets": 25,
            "n_sectors": 5,
            "gamma_risk": 12.0,
            "d_feat": 10,
            "deg": 6,
            "n_train": 360,
            "n_val": 100,
            "n_test": 240,
            "b2_independent_seed": 9999,
            "b3_data_seed": 123,
            "seeds": seeds,
            "sd_convention": "sample_sd_ddof1",
            "n_epochs": 45,
            "warmstart_mse_epochs": 10,
            "lr": 8e-3,
            "weight_decay": 1e-4,
            "batch_size": 32,
            "tau": 0.06,
            "eta": 0.4,
            "rho": 1.0,
            "exp_slack_smooth_note": "Exponential slack heuristic exp(-s/0.03) with rho=0.5 (not official dXPP)",
        },
        "B1_theory": b1,
        "B2_gradient_fidelity": b2,
        "B3_dfl_training": b3_out,
        "elapsed_sec": time.perf_counter() - t_all,
    }
    out_path = out_dir / "pilot_b_v2_clean.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Pilot B v2 to {out_path} ({payload['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
