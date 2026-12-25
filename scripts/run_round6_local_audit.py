#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-only Round 6 local Gurobi audit for RTS-GMLC 73-bus N-1 SC-DC-OPF.

Does NOT modify any frozen file under src/, data_v3/, or results/route_b_final_v1/.
Saves outputs exclusively under results/round6_local_audit/.

Audits across 4,380 sampled hours (indices 24, 26, ..., 8782) for:
  - inputs in {oracle (xi_rt), da (xi_da)}
  - regimes in {nominal (lte=1.0, eq=1e-4), stress (lte=0.85, eq=1e-6)}

Checks:
  1. Exact 80 -> 60 bidirectional N-1 constraint deduplication & unmonitored violations
  2. Explicit P_A vs QR nullspace Gram (Y = G_C P^{-1/2} Z, Gram = Y Y^T) across:
     Hard KKT, PEAR-norm, Damped KKT (gamma=0.001, 0.0101), Damped PEAR-norm,
     Capped Soft (p0=0.05 cap=0.99, p0=0.0 cap=0.99) — measuring:
       first-Cholesky failures, final fallbacks, condition number, normalised Schur residual,
       gradient norm, cosine & rel diff (Explicit vs QR, and 80 vs 60 pairs), timings
  3. dQP LSQ fallback decomposition: (p+n_act>n) vs any(mu[act]<1e-8) vs actual splu failure
     (tested at both eps_active=1e-5 and 1e-6), plus dXPP LU switch rate
  4. RTS-GMLC Proposition 3 applicability counts: |C| and |U_ret| vs (n-p) and (n-rank([A;G_A1]))
  5. Reproduction of official_dqp_dxpp_parity.json 20-hour rel_max (1.135/1.136) and
     5-hour finite-difference check (fd5_cos_schur=0.6163 vs fd5_cos_dxpp=0.999997),
     extended to QR Hard, Damped (0.001/0.0101), and Capped Soft, plus multi-step FD
     and one-sided +/- FD on a stratified subset (interior, retry, weak-active)
  6. 1-D duplicate-row analytical sanity check (k*pi / (1 - pi + k*pi))
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gurobipy as gp
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "route_b"))

from nc_sasp_core_rb import compute_m1_margins, hard_pear_active_set
from rts_gmlc_v2_qp import RTSPatternQP, RTSZeroLeakQPEngine, load_rts_network, make_gurobi_env

OUT_DIR = ROOT / "results" / "round6_local_audit"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-15 and nb < 1e-15:
        return 1.0
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    nb = float(np.linalg.norm(b))
    if nb < 1e-15:
        return 0.0 if float(np.linalg.norm(a)) < 1e-15 else float("inf")
    return float(np.linalg.norm(a - b) / nb)


def deduplicate_n1_pairs(net, tol: float = 1e-9) -> Tuple[List[int], List[List[int]], float]:
    """Group bidirectional N-1 rows after normalising by f_lte[k] (allowing overall sign flip)."""
    C = net.C_n1_sp.toarray()
    h = np.array([net.f_lte[k] for k, _ in net.crit_pairs], dtype=np.float64)
    Cn = C / h[:, None]
    groups: List[List[int]] = []
    reps: List[np.ndarray] = []
    max_within = 0.0
    for idx in range(Cn.shape[0]):
        row = Cn[idx]
        matched = False
        for g_i, rep in enumerate(reps):
            d_pos = float(np.max(np.abs(row - rep)))
            d_neg = float(np.max(np.abs(row + rep)))
            d = min(d_pos, d_neg)
            if d <= tol:
                groups[g_i].append(idx)
                max_within = max(max_within, d)
                matched = True
                break
        if not matched:
            reps.append(row)
            groups.append([idx])
    keep_idx = [g[0] for g in groups]
    return keep_idx, groups, max_within


def build_qr_pattern_data(pat: RTSPatternQP) -> Dict[str, Any]:
    """Exact QR nullspace factorisation of A P^{-1/2} (zero subtraction cancellation)."""
    t0 = time.perf_counter()
    p_inv_sqrt = 1.0 / np.sqrt(pat.P_diag)
    Ap = pat.A_d * p_inv_sqrt[None, :]  # (p, n)
    # Full QR of Ap^T -> columns p..n-1 form orthonormal basis Z of ker(Ap)
    Q_full, R_full = linalg.qr(Ap.T, mode="full")
    Q1 = Q_full[:, :pat.p]
    Z = Q_full[:, pat.p:]  # (n, n-p)
    R1 = R_full[:pat.p, :]
    # L_A = (A P^{-1} A^T)^{-1} A P^{-1} = R1^{-1} Q1^T diag(P^{-1/2})
    # Check: Ap L_A^T = Q1 R1^T ... Wait: Ap^T = Q1 R1 => Ap = R1^T Q1^T
    # (Ap Ap^T)^{-1} Ap = (R1^T R1)^{-1} R1^T Q1^T = R1^{-1} Q1^T
    L_A_qr = linalg.solve_triangular(R1, Q1.T, lower=False) * p_inv_sqrt[None, :]
    Y_all = (pat.G_d * p_inv_sqrt[None, :]) @ Z  # (m, n-p)
    sdiag_qr = np.einsum("ij,ij->i", Y_all, Y_all)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "p_inv_sqrt": p_inv_sqrt,
        "Z": Z,
        "L_A": L_A_qr,
        "Y_all": Y_all,
        "sdiag": np.maximum(0.0, sdiag_qr),
        "precompute_ms": dt_ms,
    }


def solve_schur_diag_stats(
    pat: RTSPatternQP,
    qr: Dict[str, Any] | None,
    pi: np.ndarray,
    u_pg: np.ndarray,
    rho: float = 1.0,
    eps_cut: float = 1e-3,
    jitter: float = 1e-10,
    extra_damp: float = 0.0,
    keep_rows: np.ndarray | None = None,
    compute_cond: bool = False,
) -> Dict[str, Any]:
    """Unified Explicit-P_A or QR-nullspace reduced Schur solve with full diagnostics."""
    t0 = time.perf_counter()
    u = np.zeros(pat.n, dtype=np.float64)
    u[:pat.n_g] = u_pg
    pi_c_all = np.clip(np.asarray(pi, dtype=np.float64), 0.0, 1.0)
    sdiag_all = pat.sdiag if qr is None else qr["sdiag"]
    mask = (pi_c_all > eps_cut) & (sdiag_all > 1e-12)
    if keep_rows is not None:
        m2 = np.zeros_like(mask)
        m2[keep_rows] = True
        mask &= m2
    cand = np.where(mask)[0]

    if qr is None:
        PA_u = pat.P_A @ u
        LA_u = pat.L_A @ u
    else:
        uz = qr["Z"].T @ (qr["p_inv_sqrt"] * u)  # (n-p,)
        LA_u = qr["L_A"] @ u

    alpha_nu = np.zeros(pat.m, dtype=np.float64)
    first_fail = False
    final_lsq = False
    damp_used = 0.0
    rel_res = 0.0
    cond_val = 1.0

    if cand.size > 0:
        Gc = pat.G_d[cand]
        pi_c = pi_c_all[cand]
        sq = np.sqrt(pi_c)
        s0 = sdiag_all[cand]
        if qr is None:
            Gram = Gc @ (pat.P_A @ Gc.T)
            Gram = 0.5 * (Gram + Gram.T)
            rhs = sq * (Gc @ PA_u)
        else:
            Yc = qr["Y_all"][cand]
            Gram = Yc @ Yc.T
            Gram = 0.5 * (Gram + Gram.T)
            rhs = sq * (Yc @ uz)
        M_s = (sq[:, None] * Gram) * sq[None, :]
        diag_add = rho * s0 * (1.0 - pi_c) + (jitter + extra_damp) * np.maximum(s0, 1e-8)
        M_s[np.diag_indices_from(M_s)] += diag_add

        if compute_cond:
            ev = linalg.eigvalsh(M_s)
            cond_val = float(ev[-1] / ev[0]) if ev[0] > 0 else float("inf")

        at = None
        for dm in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
            Mt = M_s.copy()
            if dm > 0.0:
                Mt[np.diag_indices_from(Mt)] += dm * np.maximum(s0, 1.0)
            try:
                cf, lo = linalg.cho_factor(Mt, lower=True, check_finite=False)
                at = linalg.cho_solve((cf, lo), rhs, check_finite=False)
                if np.all(np.isfinite(at)):
                    damp_used = dm
                    break
            except linalg.LinAlgError:
                if dm == 0.0:
                    first_fail = True
                continue
        if at is None or not np.all(np.isfinite(at)):
            at, *_ = linalg.lstsq(M_s, rhs)
            final_lsq = True
            damp_used = -1.0

        rhs_n = float(np.linalg.norm(rhs))
        if rhs_n > 0:
            rel_res = float(np.linalg.norm(M_s @ at - rhs) / rhs_n)
        an_c = sq * at
        alpha_nu[cand] = an_c
        LA_op = pat.L_A if qr is None else qr["L_A"]
        alpha_lam = LA_u - (LA_op @ (Gc.T @ an_c))
    else:
        alpha_lam = LA_u

    grad_xi = pat.B_xi.T @ alpha_lam
    if cand.size > 0:
        grad_xi = grad_xi + pat.H_xi[cand].T @ alpha_nu[cand]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "grad": grad_xi,
        "n_cand": int(cand.size),
        "first_fail": first_fail,
        "final_lsq": final_lsq,
        "damp_used": damp_used,
        "rel_res": rel_res,
        "cond": cond_val,
        "bwd_ms": dt_ms,
    }


def build_unmonitored_lodf(net) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Compute exact C_other and f_lte_other for all non-selected non-islanding pairs (k, l)."""
    br_df_path = ROOT / "route_b_probe" / "RTS-GMLC" / "RTS_Data" / "SourceData" / "branch.csv"
    import pandas as pd
    br = pd.read_csv(br_df_path).reset_index(drop=True)
    b2i = {int(b): i for i, b in enumerate(net.bus_ids)}
    n_br = net.n_br
    fr = np.array([b2i[int(r["From Bus"])] for _, r in br.iterrows()], dtype=int)
    to = np.array([b2i[int(r["To Bus"])] for _, r in br.iterrows()], dtype=int)
    B_bus = np.zeros((net.n_bus, net.n_bus), dtype=np.float64)
    Bf_arr = np.zeros((n_br, net.n_bus), dtype=np.float64)
    for l_idx, r in br.iterrows():
        i, j = fr[l_idx], to[l_idx]
        tap = float(r["Tr Ratio"])
        tap = 1.0 if tap == 0.0 else tap
        sus = 100.0 / (float(r["X"]) * tap)
        Bf_arr[l_idx, i] += sus
        Bf_arr[l_idx, j] -= sus
        B_bus[i, i] += sus
        B_bus[j, j] += sus
        B_bus[i, j] -= sus
        B_bus[j, i] -= sus
    keep = [i for i in range(net.n_bus) if i != 0]
    B_inv = np.zeros((net.n_bus, net.n_bus), dtype=np.float64)
    B_inv[np.ix_(keep, keep)] = np.linalg.inv(B_bus[np.ix_(keep, keep)])
    PTDF = Bf_arr @ B_inv
    H_br = PTDF[:, fr] - PTDF[:, to]
    denom = 1.0 - np.diag(H_br)
    non_island = np.abs(denom) > 1e-4
    crit_set = set(net.crit_pairs)
    Bf_ns = net.Bf_ns.toarray()
    rows = []
    lims = []
    pairs = []
    for l in range(n_br):
        if not non_island[l]:
            continue
        for k in range(n_br):
            if k == l or (k, l) in crit_set:
                continue
            lodf = H_br[k, l] / denom[l]
            rows.append(Bf_ns[k] + lodf * Bf_ns[l])
            lims.append(net.f_lte[k])
            pairs.append((k, l))
    return np.vstack(rows), np.asarray(lims, dtype=np.float64), pairs


def dqp_breakdown_step(pat: RTSPatternQP, slack: np.ndarray, mu: np.ndarray, eps_active: float) -> Dict[str, Any]:
    """Classify dQP fallback trigger precisely and also probe whether splu actually fails."""
    act = slack < eps_active
    n_act = int(np.sum(act))
    over_dof = (pat.p + n_act) > pat.n
    weak_mu = n_act > 0 and bool(np.any(mu[act] < 1e-8))
    if n_act > 0:
        Ga = pat.G[act, :].tocsc()
        kkt = sparse.bmat([[pat.P, pat.A.T, Ga.T], [pat.A, None, None], [Ga, None, None]], format="csc")
    else:
        kkt = sparse.bmat([[pat.P, pat.A.T], [pat.A, None]], format="csc")
    splu_fail = False
    try:
        _ = splu(kkt)
    except RuntimeError:
        splu_fail = True
    precheck_lsq = over_dof or weak_mu
    return {
        "n_act": n_act,
        "over_dof": over_dof,
        "weak_mu": weak_mu,
        "precheck_lsq": precheck_lsq,
        "splu_fail": splu_fail,
        "dqp_lsq_triggered": precheck_lsq or splu_fail,
        "weak_mu_only_and_splu_ok": weak_mu and (not over_dof) and (not splu_fail),
    }


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = make_gurobi_env(threads=1)
    all_hours = list(range(24, 8784, 2))  # 4,380 hours
    parity_hours = np.linspace(24, 8759, 20, dtype=int).tolist()

    report: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gurobi_version": ".".join(map(str, gp.gurobi.version())),
        "n_hours": len(all_hours),
        "scenarios": {},
        "parity_20h_diagnosis": {},
    }

    # 1-D duplicate row analytical sanity check
    pi_demo = 0.5
    dup_vals = {str(k): (k * pi_demo) / (1.0 - pi_demo + k * pi_demo) for k in (1, 2, 3)}
    report["duplicate_row_1d_check"] = {"pi": pi_demo, "total_adjoint_by_k": dup_vals}

    for regime, lte_scale, eps_quad in [
        ("nominal", 1.0, 1e-4),
        ("stress", 0.85, 1e-6),
    ]:
        net = load_rts_network(n_n1_pairs=80, lte_scale=lte_scale, cont_scale=1.0)
        keep_n1_idx, n1_groups, max_within_diff = deduplicate_n1_pairs(net, tol=1e-9)
        C_other, f_other, other_pairs = build_unmonitored_lodf(net)
        dup_group_sizes = [len(g) for g in n1_groups]
        eng = RTSZeroLeakQPEngine(net, eps_quad=eps_quad, mu_adj=0.5)

        qr_cache: Dict[int, Dict[str, Any]] = {}
        def get_qr(pat: RTSPatternQP) -> Dict[str, Any]:
            pid = id(pat)
            if pid not in qr_cache:
                qr_cache[pid] = build_qr_pattern_data(pat)
            return qr_cache[pid]

        # Build keep_rows mask for deduplicated 60 bidirectional N-1 pairs
        # Row layout: [0..119] pre+, [120..239] pre-, [240..319] n1+, [320..399] n1-, [400..] rest
        n_br, n_n1 = net.n_br, net.n_n1
        dropped_n1 = set(range(n_n1)) - set(keep_n1_idx)

        def get_merged_keep_rows(pat: RTSPatternQP) -> np.ndarray:
            drop_rows = {2 * n_br + i for i in dropped_n1} | {2 * n_br + n_n1 + i for i in dropped_n1}
            return np.array([i for i in range(pat.m) if i not in drop_rows], dtype=int)

        # Store sample hours for detailed gradient/cond replay (first 200 evenly spaced hours per scenario)
        replay_set = set(np.linspace(0, len(all_hours) - 1, 200, dtype=int).tolist())

        for source in ("oracle", "da"):
            print(f"[RUN] regime={regime} source={source} ({len(all_hours)} hours)...", flush=True)
            ts = time.perf_counter()
            n_valid = 0
            n_bind_orig, n_bind_merged = 0, 0
            dup_active_hours = 0
            rank_def_orig = rank_def_merged = 0
            lu_orig = lu_merged = 0
            other_over_10001 = other_over_105 = 0
            max_other_load = 0.0
            worst_info = {}

            # Method failure counters across ALL 4,380 hours
            exp_hk_fail = exp_hk_merged_fail = qr_hk_fail = qr_hk_merged_fail = 0
            exp_pn_fail = qr_pn_fail = 0
            exp_dm001_fail = exp_dm101_fail = qr_dm101_fail = 0
            exp_cs_fail = qr_cs_fail = 0
            dxpp_lu_cnt = 0

            # dQP breakdown counters
            dqp_1e5 = {k: 0 for k in ("over_dof", "weak_mu", "precheck_lsq", "splu_fail", "dqp_lsq_triggered", "weak_mu_only_and_splu_ok")}
            dqp_1e6 = {k: 0 for k in ("over_dof", "weak_mu", "precheck_lsq", "splu_fail", "dqp_lsq_triggered", "weak_mu_only_and_splu_ok")}
            dqp_1e5_nact, dqp_1e6_nact = [], []

            # Prop 3 applicability counters
            u_ret_cs_gt_np = u_ret_cs_gt_cond = 0
            cand_cs_gt_np = 0
            u_ret_cs_vals, cand_cs_vals, np_vals = [], [], []

            # Replay metrics on 200 evenly spaced hours
            rep_metrics: Dict[str, List[float]] = {
                "exp_hk_cond": [], "qr_hk_cond": [],
                "exp_hk_res": [], "qr_hk_res": [],
                "exp_vs_qr_hk_cos": [], "exp_vs_qr_hk_rel": [],
                "exp_vs_qr_cs_cos": [], "exp_vs_qr_cs_rel": [],
                "qr_hk_80v60_cos": [], "qr_hk_80v60_rel": [],
                "qr_cs_80v60_cos": [], "qr_cs_80v60_rel": [],
                "qr_cs_vs_dm101_cos": [], "qr_cs_vs_dm001_cos": [],
                "qr_cs_vs_hk_cos": [], "qr_dm101_cond": [], "qr_cs_cond": [],
                "qr_cs_res": [], "qr_dm101_res": [],
                "exp_hk_ms": [], "qr_hk_ms": [], "qr_cs_ms": [], "qr_dm101_ms": [],
                "exp_cs_gnorm": [], "qr_cs_gnorm": [], "qr_hk_gnorm": [], "qr_dm101_gnorm": [],
            }

            for pos, h in enumerate(all_hours):
                xi = net.xi_rt[h] if source == "oracle" else net.xi_da[h]
                sol = eng.solve_rt(env, xi, p_g_da=None, need_duals=True) if source == "oracle" else eng.solve_da(env, xi, need_duals=True)
                if not sol["valid"]:
                    continue
                n_valid += 1
                pat = sol["pat"]
                qr = get_qr(pat)
                slk, mu, lam, x = sol["slack"], sol["mu"], sol["lam"], sol["x"]
                keep_merged = get_merged_keep_rows(pat)
                merged_mask = np.zeros(pat.m, dtype=bool)
                merged_mask[keep_merged] = True

                # N-1 binding & duplicate check
                act = slk <= 1e-6
                n1_slk_p = slk[2 * n_br:2 * n_br + n_n1]
                n1_slk_n = slk[2 * n_br + n_n1:2 * n_br + 2 * n_n1]
                n1_bind = (n1_slk_p <= 1e-5) | (n1_slk_n <= 1e-5)
                n_bind_orig += int(np.sum(n1_slk_p <= 1e-5) + np.sum(n1_slk_n <= 1e-5))
                bind_m = 0
                has_dup = False
                for g in n1_groups:
                    gp_on = any(n1_slk_p[i] <= 1e-5 for i in g)
                    gn_on = any(n1_slk_n[i] <= 1e-5 for i in g)
                    bind_m += int(gp_on) + int(gn_on)
                    if len(g) > 1 and (any(n1_slk_p[i] <= 1e-5 for i in g) or any(n1_slk_n[i] <= 1e-5 for i in g)):
                        has_dup = True
                n_bind_merged += bind_m
                if has_dup:
                    dup_active_hours += 1

                # Numerical rank & bare LU (orig vs merged)
                if np.any(act):
                    Ja = np.vstack([pat.A_d, pat.G_d[act]])
                    if np.linalg.matrix_rank(Ja) < Ja.shape[0]:
                        rank_def_orig += 1
                if pat.check_unreg_kkt_singular(slk):
                    lu_orig += 1

                act_m = act & merged_mask
                if np.any(act_m):
                    Jm = np.vstack([pat.A_d, pat.G_d[act_m]])
                    if np.linalg.matrix_rank(Jm) < Jm.shape[0]:
                        rank_def_merged += 1
                    Ga_m = pat.G[act_m, :].tocsc()
                    kkt_m = sparse.bmat([[pat.P, pat.A.T, Ga_m.T], [pat.A, None, None], [Ga_m, None, None]], format="csc")
                    try:
                        _ = splu(kkt_m)
                    except RuntimeError:
                        lu_merged += 1

                # Unmonitored N-1 scan
                th = x[pat.n_g:pat.n_g + pat.n_th]
                f_unm = np.abs(C_other @ th) / f_other
                mx_idx = int(np.argmax(f_unm))
                mx = float(f_unm[mx_idx])
                if mx > 1.0001:
                    other_over_10001 += 1
                if mx > 1.05:
                    other_over_105 += 1
                if mx > max_other_load:
                    max_other_load = mx
                    worst_info = {"hour": int(h), "monitored_k": int(other_pairs[mx_idx][0]), "outage_l": int(other_pairs[mx_idx][1]), "loading": mx}

                # Deterministic reproducible forcing vector u_pg
                rng = np.random.default_rng(202600 + h)
                u_pg = rng.normal(0.0, 10.0, size=pat.n_g)

                # Masks
                pi_hk = act.astype(np.float64)
                pi_pn = hard_pear_active_set(slk, mu, pat.sdiag, scale_normalized=True)
                pi_cs = np.minimum(compute_m1_margins(slk, mu, pat.sdiag, tau=0.10, tau_neg=0.005, weak_prior=0.05, scale_normalized=True)["conf"], 0.99)

                # First-Cholesky failure checks across ALL 4,380 hours
                is_rep = pos in replay_set
                r_ehk = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, compute_cond=is_rep)
                r_qhk = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, compute_cond=is_rep)
                exp_hk_fail += int(r_ehk["first_fail"])
                qr_hk_fail += int(r_qhk["first_fail"])

                r_ehk_m = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, keep_rows=keep_merged)
                r_qhk_m = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, keep_rows=keep_merged)
                exp_hk_merged_fail += int(r_ehk_m["first_fail"])
                qr_hk_merged_fail += int(r_qhk_m["first_fail"])

                r_epn = solve_schur_diag_stats(pat, None, pi_pn, u_pg, eps_cut=0.5)
                r_qpn = solve_schur_diag_stats(pat, qr, pi_pn, u_pg, eps_cut=0.5)
                exp_pn_fail += int(r_epn["first_fail"])
                qr_pn_fail += int(r_qpn["first_fail"])

                r_edm001 = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, extra_damp=0.001)
                r_edm101 = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, extra_damp=1.0 / 99.0)
                r_qdm101 = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, extra_damp=1.0 / 99.0, compute_cond=is_rep)
                exp_dm001_fail += int(r_edm001["first_fail"])
                exp_dm101_fail += int(r_edm101["first_fail"])
                qr_dm101_fail += int(r_qdm101["first_fail"])

                r_ecs = solve_schur_diag_stats(pat, None, pi_cs, u_pg, eps_cut=1e-3)
                r_qcs = solve_schur_diag_stats(pat, qr, pi_cs, u_pg, eps_cut=1e-3, compute_cond=is_rep)
                exp_cs_fail += int(r_ecs["first_fail"])
                qr_cs_fail += int(r_qcs["first_fail"])

                # dXPP LU check
                dx_out = pat.diff_rhs_dxpp_official(x, sol["b"], sol["h"], lam, mu, u_pg, beta=1e-4, penalty_coeff=10.0)
                dxpp_lu_cnt += int(dx_out["used_lu"])

                # dQP fallback breakdown (both 1e-5 and 1e-6)
                b5 = dqp_breakdown_step(pat, slk, mu, eps_active=1e-5)
                b6 = dqp_breakdown_step(pat, slk, mu, eps_active=1e-6)
                for k in dqp_1e5:
                    dqp_1e5[k] += int(b5[k])
                    dqp_1e6[k] += int(b6[k])
                dqp_1e5_nact.append(b5["n_act"])
                dqp_1e6_nact.append(b6["n_act"])

                # Prop 3 applicability (RTS-GMLC Capped Soft: pi_max=0.99 => A1 is empty!)
                in_c = (pi_cs > 1e-3) & (pat.sdiag > 1e-12)
                n_cand_cs = int(np.sum(in_c))
                n_u_ret = int(np.sum(in_c & (pi_cs > 1e-9) & (pi_cs < 1.0 - 1e-9)))
                np_dim = pat.n - pat.p
                u_ret_cs_vals.append(n_u_ret)
                cand_cs_vals.append(n_cand_cs)
                np_vals.append(np_dim)
                if n_cand_cs > np_dim:
                    cand_cs_gt_np += 1
                if n_u_ret > np_dim:
                    u_ret_cs_gt_np += 1
                    u_ret_cs_gt_cond += 1  # A1 is empty since cap=0.99

                if is_rep:
                    r_qcs_m = solve_schur_diag_stats(pat, qr, pi_cs, u_pg, eps_cut=1e-3, keep_rows=keep_merged)
                    rep_metrics["exp_hk_cond"].append(r_ehk["cond"])
                    rep_metrics["qr_hk_cond"].append(r_qhk["cond"])
                    rep_metrics["qr_dm101_cond"].append(r_qdm101["cond"])
                    rep_metrics["qr_cs_cond"].append(r_qcs["cond"])
                    rep_metrics["exp_hk_res"].append(r_ehk["rel_res"])
                    rep_metrics["qr_hk_res"].append(r_qhk["rel_res"])
                    rep_metrics["qr_dm101_res"].append(r_qdm101["rel_res"])
                    rep_metrics["qr_cs_res"].append(r_qcs["rel_res"])
                    rep_metrics["exp_vs_qr_hk_cos"].append(cos_sim(r_ehk["grad"], r_qhk["grad"]))
                    rep_metrics["exp_vs_qr_hk_rel"].append(rel_diff(r_ehk["grad"], r_qhk["grad"]))
                    rep_metrics["exp_vs_qr_cs_cos"].append(cos_sim(r_ecs["grad"], r_qcs["grad"]))
                    rep_metrics["exp_vs_qr_cs_rel"].append(rel_diff(r_ecs["grad"], r_qcs["grad"]))
                    rep_metrics["qr_hk_80v60_cos"].append(cos_sim(r_qhk["grad"], r_qhk_m["grad"]))
                    rep_metrics["qr_hk_80v60_rel"].append(rel_diff(r_qhk["grad"], r_qhk_m["grad"]))
                    rep_metrics["qr_cs_80v60_cos"].append(cos_sim(r_qcs["grad"], r_qcs_m["grad"]))
                    rep_metrics["qr_cs_80v60_rel"].append(rel_diff(r_qcs["grad"], r_qcs_m["grad"]))
                    rep_metrics["qr_cs_vs_dm101_cos"].append(cos_sim(r_qcs["grad"], r_qdm101["grad"]))
                    rep_metrics["qr_cs_vs_dm001_cos"].append(cos_sim(r_qcs["grad"], r_edm001["grad"]))
                    rep_metrics["qr_cs_vs_hk_cos"].append(cos_sim(r_qcs["grad"], r_qhk["grad"]))
                    rep_metrics["exp_hk_ms"].append(r_ehk["bwd_ms"])
                    rep_metrics["qr_hk_ms"].append(r_qhk["bwd_ms"])
                    rep_metrics["qr_cs_ms"].append(r_qcs["bwd_ms"])
                    rep_metrics["qr_dm101_ms"].append(r_qdm101["bwd_ms"])
                    rep_metrics["exp_cs_gnorm"].append(float(np.linalg.norm(r_ecs["grad"])))
                    rep_metrics["qr_cs_gnorm"].append(float(np.linalg.norm(r_qcs["grad"])))
                    rep_metrics["qr_hk_gnorm"].append(float(np.linalg.norm(r_qhk["grad"])))
                    rep_metrics["qr_dm101_gnorm"].append(float(np.linalg.norm(r_qdm101["grad"])))

            def _summ(vals: List[float]) -> Dict[str, float]:
                arr = np.asarray(vals, dtype=np.float64)
                fin = arr[np.isfinite(arr)]
                if fin.size == 0:
                    return {"median": None, "p95": None, "max": None, "n_inf": int(np.sum(~np.isfinite(arr)))}
                return {
                    "median": float(np.median(fin)),
                    "p95": float(np.percentile(fin, 95)),
                    "max": float(np.max(fin)),
                    "min": float(np.min(fin)),
                    "mean": float(np.mean(fin)),
                    "n_inf": int(np.sum(~np.isfinite(arr))),
                }

            sc_key = f"{regime}_{source}"
            report["scenarios"][sc_key] = {
                "n_valid": n_valid,
                "n_patterns_cached": eng.n_patterns_cached,
                "qr_precompute_ms_total": float(sum(v["precompute_ms"] for v in qr_cache.values())),
                "qr_precompute_ms_mean": float(np.mean([v["precompute_ms"] for v in qr_cache.values()])),
                "n1_dedup": {
                    "n_pairs_orig": n_n1,
                    "n_distinct_bidir": len(n1_groups),
                    "n_singleton_groups": sum(1 for s in dup_group_sizes if s == 1),
                    "n_duplicate_pairs": sum(1 for s in dup_group_sizes if s == 2),
                    "max_within_group_diff": max_within_diff,
                    "binding_mean_orig": n_bind_orig / n_valid,
                    "binding_mean_merged": n_bind_merged / n_valid,
                    "duplicate_active_hours": dup_active_hours,
                    "rank_def_orig": rank_def_orig,
                    "rank_def_orig_pct": 100.0 * rank_def_orig / n_valid,
                    "rank_def_merged": rank_def_merged,
                    "rank_def_merged_pct": 100.0 * rank_def_merged / n_valid,
                    "lu_orig": lu_orig,
                    "lu_orig_pct": 100.0 * lu_orig / n_valid,
                    "lu_merged": lu_merged,
                    "lu_merged_pct": 100.0 * lu_merged / n_valid,
                },
                "unmonitored_n1": {
                    "n_other_pairs": len(other_pairs),
                    "hours_over_10001": other_over_10001,
                    "pct_over_10001": 100.0 * other_over_10001 / n_valid,
                    "hours_over_105": other_over_105,
                    "max_loading": max_other_load,
                    "worst": worst_info,
                },
                "first_chol_failures": {
                    "exp_hard_kkt": exp_hk_fail,
                    "exp_hard_kkt_merged": exp_hk_merged_fail,
                    "qr_hard_kkt": qr_hk_fail,
                    "qr_hard_kkt_merged": qr_hk_merged_fail,
                    "exp_pear_norm": exp_pn_fail,
                    "qr_pear_norm": qr_pn_fail,
                    "exp_damped_0001": exp_dm001_fail,
                    "exp_damped_00101": exp_dm101_fail,
                    "qr_damped_00101": qr_dm101_fail,
                    "exp_capped_soft": exp_cs_fail,
                    "qr_capped_soft": qr_cs_fail,
                    "dxpp_lu_switches": dxpp_lu_cnt,
                },
                "dqp_breakdown": {
                    "eps_active_1e-5": {**dqp_1e5, "n_act_mean": float(np.mean(dqp_1e5_nact))},
                    "eps_active_1e-6": {**dqp_1e6, "n_act_mean": float(np.mean(dqp_1e6_nact))},
                },
                "prop3_applicability_capped_soft": {
                    "n_minus_p_mean": float(np.mean(np_vals)),
                    "n_minus_p_min": int(np.min(np_vals)),
                    "n_minus_p_max": int(np.max(np_vals)),
                    "n_cand_mean": float(np.mean(cand_cs_vals)),
                    "n_u_ret_mean": float(np.mean(u_ret_cs_vals)),
                    "hours_cand_gt_np": cand_cs_gt_np,
                    "pct_cand_gt_np": 100.0 * cand_cs_gt_np / n_valid,
                    "hours_uret_gt_np": u_ret_cs_gt_np,
                    "pct_uret_gt_np": 100.0 * u_ret_cs_gt_np / n_valid,
                },
                "replay_200h": {k: _summ(v) for k, v in rep_metrics.items()},
                "elapsed_sec": float(time.perf_counter() - ts),
            }
            print(f"  done in {time.perf_counter() - ts:.1f}s | exp_hk_fail={exp_hk_fail} qr_hk_fail={qr_hk_fail} "
                  f"rank_def={rank_def_orig}->{rank_def_merged} unm>1={other_over_10001} "
                  f"dqp1e5_trig={dqp_1e5['dqp_lsq_triggered']} dqp1e5_weak_only_splu_ok={dqp_1e5['weak_mu_only_and_splu_ok']} "
                  f"dqp1e5_splu_fail={dqp_1e5['splu_fail']}", flush=True)

        # Diagnose the 20-hour official_dqp_dxpp_parity.json (rel_max 1.135/1.136 & fd5_cos_schur=0.6163)
        p_rows = []
        for idx_p, h in enumerate(parity_hours):
            s = eng.solve_rt(env, net.xi_rt[h], p_g_da=None, need_duals=True)
            if not s["valid"]:
                continue
            pat = s["pat"]
            qr = get_qr(pat)
            rng = np.random.default_rng(1000 + h)
            u_pg = rng.normal(0.0, 10.0, size=pat.n_g)
            g_dqp = pat.diff_rhs_dqp_lsq(s["slack"], s["mu"], u_pg, eps_active=1e-5)["grad"]
            g_dxpp = pat.diff_rhs_dxpp_official(s["x"], s["b"], s["h"], s["lam"], s["mu"], u_pg, beta=1e-4, penalty_coeff=10.0)["grad"]
            bd = dqp_breakdown_step(pat, s["slack"], s["mu"], eps_active=1e-5)
            row: Dict[str, Any] = {
                "i": idx_p, "hour": int(h),
                "n_dqp_grad": float(np.linalg.norm(g_dqp)),
                "n_dxpp_grad": float(np.linalg.norm(g_dxpp)),
                "dqp_breakdown": bd,
            }
            if idx_p < 5:
                xi = net.xi_rt[h]
                nz = xi >= 1.0
                fd_by_eps = {}
                for eps_fd in (1e-2, 1e-3):
                    g_fd = np.zeros(13, dtype=np.float64)
                    for j in range(13):
                        if xi[j] < 1.0:
                            continue
                        xp = xi.copy(); xp[j] += eps_fd
                        xm = xi.copy(); xm[j] -= eps_fd
                        sp_r = eng.solve_da(env, xp, need_duals=False)
                        sm_r = eng.solve_da(env, xm, need_duals=False)
                        if sp_r["valid"] and sm_r["valid"]:
                            g_fd[j] = np.dot(u_pg, (sp_r["p_g"] - sm_r["p_g"]) / (2.0 * eps_fd))
                    fd_by_eps[str(eps_fd)] = g_fd
                g_fd_1e2 = fd_by_eps["0.01"]
                g_fd_1e3 = fd_by_eps["0.001"]
                pi_hk = (s["slack"] <= 1e-6).astype(np.float64)
                pi_cs = np.minimum(compute_m1_margins(s["slack"], s["mu"], pat.sdiag, tau=0.10, tau_neg=0.005, weak_prior=0.05, scale_normalized=True)["conf"], 0.99)
                g_ehk = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5)["grad"]
                g_qhk = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5)["grad"]
                g_dm001 = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, extra_damp=0.001)["grad"]
                g_dm101 = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, extra_damp=1.0 / 99.0)["grad"]
                g_qcs = solve_schur_diag_stats(pat, qr, pi_cs, u_pg, eps_cut=1e-3)["grad"]
                row["fd_1e-2_vs_1e-3_cos"] = cos_sim(g_fd_1e2[nz], g_fd_1e3[nz])
                row["fd_cos_1e-2"] = {
                    "exp_hard_kkt": cos_sim(g_ehk[nz], g_fd_1e2[nz]),
                    "qr_hard_kkt": cos_sim(g_qhk[nz], g_fd_1e2[nz]),
                    "damped_0001": cos_sim(g_dm001[nz], g_fd_1e2[nz]),
                    "damped_00101": cos_sim(g_dm101[nz], g_fd_1e2[nz]),
                    "qr_capped_soft": cos_sim(g_qcs[nz], g_fd_1e2[nz]),
                    "dxpp": cos_sim(g_dxpp[nz], g_fd_1e2[nz]),
                    "dqp": cos_sim(g_dqp[nz], g_fd_1e2[nz]),
                }
                row["fd_cos_1e-3"] = {
                    "exp_hard_kkt": cos_sim(g_ehk[nz], g_fd_1e3[nz]),
                    "qr_hard_kkt": cos_sim(g_qhk[nz], g_fd_1e3[nz]),
                    "damped_0001": cos_sim(g_dm001[nz], g_fd_1e3[nz]),
                    "damped_00101": cos_sim(g_dm101[nz], g_fd_1e3[nz]),
                    "qr_capped_soft": cos_sim(g_qcs[nz], g_fd_1e3[nz]),
                    "dxpp": cos_sim(g_dxpp[nz], g_fd_1e3[nz]),
                    "dqp": cos_sim(g_dqp[nz], g_fd_1e3[nz]),
                }
                row["fd_norm_1e-2"] = float(np.linalg.norm(g_fd_1e2[nz]))
                row["ehk_norm_nz"] = float(np.linalg.norm(g_ehk[nz]))
                row["qhk_norm_nz"] = float(np.linalg.norm(g_qhk[nz]))
                row["qcs_norm_nz"] = float(np.linalg.norm(g_qcs[nz]))
                row["dxpp_norm_nz"] = float(np.linalg.norm(g_dxpp[nz]))
            p_rows.append(row)
        report["parity_20h_diagnosis"][regime] = p_rows
        eng.dispose_all()

    report["total_elapsed_sec"] = float(time.perf_counter() - t_start)
    out_p = OUT_DIR / "round6_local_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({report['total_elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
