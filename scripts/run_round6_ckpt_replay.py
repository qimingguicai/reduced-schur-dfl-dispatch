#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-only Round 6 trained-checkpoint replay on recovered results/route_b_final_v1/.

Unlike run_round6_local_audit.py (which used oracle/DA inputs and synthetic u_pg ~ N(0, 10)),
this script loads real trained best.pt checkpoints and evaluates on each suite's test_idx with:
  - real predicted RHS xi_hat_d from the trained ResidualForecaster
  - real recourse forcing u_pg = mu_adj * (p_g^da - p_g^rt)

Covers:
  - chrono_stress_lte0.85_eq1e-6: hard_kkt_raw (s42-44), damped_hard_kkt (s42-44), sparse_p005_cap099 (s42-44)
  - stratified_stress_lte0.85_eq1e-6: hard_kkt_raw (s42), damped_hard_kkt (s42), sparse_p005_cap099 (s42)
  - chrono_nom_lte1.0_eq1e-4: hard_kkt_raw (s42), damped_hard_kkt (s42), sparse_p005_cap099 (s42)
  - stratified_nom_lte1.0_eq1e-4: hard_kkt_raw (s42), damped_hard_kkt (s42), sparse_p005_cap099 (s42)

Plus stratified central & one-sided +/- FD checks of u_pg^T p_g^da(xi_hat) and actual finite-step
regret descent checks along -g / ||g|| on chrono_stress & stratified_stress (sparse_p005_cap099 s42).

Does NOT modify any frozen file under src/ or results/route_b_final_v1/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import gurobipy as gp
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
RB_ROOT = ROOT / "results" / "route_b_final_v1"
OUT_DIR = ROOT / "results" / "round6_local_audit"

sys.path.insert(0, str(ROOT / "src" / "route_b"))
sys.path.insert(0, str(ROOT / "scripts"))

from nc_sasp_core_rb import compute_m1_margins, hard_pear_active_set
from rts_gmlc_v2_qp import RTSPatternQP, RTSZeroLeakQPEngine, load_rts_network, make_gurobi_env
from run_rts_gmlc_final_v1 import ResidualForecaster, build_features_and_splits
from run_round6_local_audit import (
    build_qr_pattern_data,
    cos_sim,
    deduplicate_n1_pairs,
    dqp_breakdown_step,
    rel_diff,
    solve_schur_diag_stats,
)


def summarize_vals(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"median": None, "p95": None, "min": None, "max": None, "mean": None, "n": 0, "n_inf": int(arr.size)}
    return {
        "median": float(np.median(fin)),
        "p95": float(np.percentile(fin, 95)),
        "min": float(np.min(fin)),
        "max": float(np.max(fin)),
        "mean": float(np.mean(fin)),
        "n": int(fin.size),
        "n_inf": int(np.sum(~np.isfinite(arr))),
    }


def eval_fd_and_descent(
    eng: RTSZeroLeakQPEngine,
    env: gp.Env,
    xi_hat: np.ndarray,
    xi_rt: np.ndarray,
    ora_obj: float,
    sd: Dict[str, Any],
    sr: Dict[str, Any],
    qr: Dict[str, Any],
) -> Dict[str, Any]:
    """Central & one-sided +/- FD of u_pg^T p_g^da(xi_hat) plus actual regret descent steps."""
    pat = sd["pat"]
    u_pg = pat.mu_adj * (sd["p_g"] - sr["p_g"])
    slk, mu, lam, x = sd["slack"], sd["mu"], sd["lam"], sd["x"]
    pi_hk = (slk <= 1e-6).astype(np.float64)
    pi_cs = np.minimum(
        compute_m1_margins(slk, mu, pat.sdiag, tau=0.10, tau_neg=0.005, weak_prior=0.05, scale_normalized=True)["conf"],
        0.99,
    )
    grads = {
        "exp_hard_kkt": solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5)["grad"],
        "qr_hard_kkt": solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5)["grad"],
        "damped_0001": solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, extra_damp=0.001)["grad"],
        "damped_00101": solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, extra_damp=1.0 / 99.0)["grad"],
        "qr_capped_soft": solve_schur_diag_stats(pat, qr, pi_cs, u_pg, eps_cut=1e-3)["grad"],
        "dqp_lsq": pat.diff_rhs_dqp_lsq(slk, mu, u_pg, eps_active=1e-5)["grad"],
        "dxpp": pat.diff_rhs_dxpp_official(x, sd["b"], sd["h"], lam, mu, u_pg, beta=1e-4, penalty_coeff=10.0)["grad"],
    }

    base_dot = float(np.dot(u_pg, sd["p_g"]))
    base_reg = max(0.0, float(sr["obj"]) - ora_obj)
    nz = xi_hat >= 1.0
    fd_c = {}
    fd_p = {}
    fd_m = {}
    for eps_fd in (1e-2, 1e-3):
        gc = np.zeros(13, dtype=np.float64)
        gp_v = np.zeros(13, dtype=np.float64)
        gm_v = np.zeros(13, dtype=np.float64)
        for j in range(13):
            if not nz[j]:
                continue
            xp = xi_hat.copy(); xp[j] += eps_fd
            xm = xi_hat.copy(); xm[j] -= eps_fd
            sp_r = eng.solve_da(env, xp, need_duals=False)
            sm_r = eng.solve_da(env, xm, need_duals=False)
            if sp_r["valid"] and sm_r["valid"]:
                dp = float(np.dot(u_pg, sp_r["p_g"]))
                dm = float(np.dot(u_pg, sm_r["p_g"]))
                gc[j] = (dp - dm) / (2.0 * eps_fd)
                gp_v[j] = (dp - base_dot) / eps_fd
                gm_v[j] = (base_dot - dm) / eps_fd
        fd_c[str(eps_fd)] = gc
        fd_p[str(eps_fd)] = gp_v
        fd_m[str(eps_fd)] = gm_v

    # Descent check along -g/||g|| on active coordinates (clamped >= 0)
    descent = {}
    for name, g in grads.items():
        gn = float(np.linalg.norm(g))
        if gn < 1e-12 or not np.all(np.isfinite(g)):
            descent[name] = {"gnorm": gn, "steps": {}}
            continue
        d_vec = -g / gn
        steps_out = {}
        for alpha in (0.1, 1.0, 5.0):
            x_new = np.maximum(xi_hat + alpha * d_vec, 0.0)
            sd_n = eng.solve_da(env, x_new, need_duals=False)
            if not sd_n["valid"]:
                steps_out[str(alpha)] = None
                continue
            sr_n = eng.solve_rt(env, xi_rt, p_g_da=sd_n["p_g"], need_duals=False)
            if not sr_n["valid"]:
                steps_out[str(alpha)] = None
                continue
            reg_new = max(0.0, float(sr_n["obj"]) - ora_obj)
            steps_out[str(alpha)] = float(reg_new - base_reg)
        descent[name] = {"gnorm": gn, "steps": steps_out}

    return {
        "u_pg_norm": float(np.linalg.norm(u_pg)),
        "base_regret": base_reg,
        "fd_plus_vs_minus_cos_1e-2": cos_sim(fd_p["0.01"][nz], fd_m["0.01"][nz]),
        "fd_plus_vs_minus_cos_1e-3": cos_sim(fd_p["0.001"][nz], fd_m["0.001"][nz]),
        "fd_c_1e-2_vs_1e-3_cos": cos_sim(fd_c["0.01"][nz], fd_c["0.001"][nz]),
        "fd_c_1e-2_norm": float(np.linalg.norm(fd_c["0.01"][nz])),
        "cos_vs_fd_c_1e-2": {k: cos_sim(g[nz], fd_c["0.01"][nz]) for k, g in grads.items()},
        "cos_vs_fd_c_1e-3": {k: cos_sim(g[nz], fd_c["0.001"][nz]) for k, g in grads.items()},
        "cos_vs_fd_plus_1e-3": {k: cos_sim(g[nz], fd_p["0.001"][nz]) for k, g in grads.items()},
        "cos_vs_fd_minus_1e-3": {k: cos_sim(g[nz], fd_m["0.001"][nz]) for k, g in grads.items()},
        "cos_vs_dqp": {k: cos_sim(g, grads["dqp_lsq"]) for k, g in grads.items()},
        "descent_delta_regret": descent,
    }


def replay_checkpoint(
    suite_name: str,
    method: str,
    seed: int,
    net,
    data: Dict[str, Any],
    eng: RTSZeroLeakQPEngine,
    env: gp.Env,
    keep_n1_idx: List[int],
    qr_cache: Dict[int, Dict[str, Any]],
    run_fd_probe: bool = False,
) -> Dict[str, Any]:
    ts = time.perf_counter()
    sdir = RB_ROOT / suite_name
    ckpt_p = sdir / "runs" / f"{method}_s{seed}" / "best.pt"
    s1_vec = np.load(sdir / "stage1" / f"stage1_s{seed}_test_vec.npz")
    test_idx = s1_vec["test_idx"].tolist()
    ora_objs = {int(h): float(o) for h, o in zip(test_idx, s1_vec["oracle_obj_test"])}

    device = torch.device("cpu")
    mod = ResidualForecaster(data["X_feat"].shape[1], out_dim=13, hid=128).to(device)
    mod.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=True)
    mod.eval()
    xm_t = torch.from_numpy(data["xi_mean"]).float().to(device)
    xs_t = torch.from_numpy(data["xi_std"]).float().to(device)

    n_br, n_n1 = net.n_br, net.n_n1
    dropped_n1 = set(range(n_n1)) - set(keep_n1_idx)

    def get_qr(pat: RTSPatternQP) -> Dict[str, Any]:
        pid = id(pat)
        if pid not in qr_cache:
            qr_cache[pid] = build_qr_pattern_data(pat)
        return qr_cache[pid]

    def get_keep_rows(pat: RTSPatternQP) -> np.ndarray:
        drop_rows = {2 * n_br + i for i in dropped_n1} | {2 * n_br + n_n1 + i for i in dropped_n1}
        return np.array([i for i in range(pat.m) if i not in drop_rows], dtype=int)

    rep_set = set(np.linspace(0, len(test_idx) - 1, 200, dtype=int).tolist())
    counts = {
        "n_valid": 0, "n_fail": 0,
        "rank_def_80": 0, "rank_def_60": 0, "lu_80": 0, "lu_60": 0,
        "exp_hk_fail": 0, "exp_hk_lsq": 0, "qr_hk_fail": 0, "qr_hk_lsq": 0,
        "qr_hk_60_fail": 0,
        "exp_pn_fail": 0, "qr_pn_fail": 0,
        "exp_dm001_fail": 0, "qr_dm001_fail": 0,
        "exp_dm101_fail": 0, "qr_dm101_fail": 0,
        "exp_cs_fail": 0, "qr_cs_fail": 0, "qr_cs_60_fail": 0,
        "dxpp_lu": 0,
        "dqp_over_dof": 0, "dqp_weak_mu": 0, "dqp_splu_fail": 0, "dqp_trig": 0, "dqp_weak_only_splu_ok": 0,
        "cs_uret_gt_np": 0, "cs_cand_gt_np": 0,
    }
    u_pg_norms: List[float] = []
    uret_vals: List[float] = []
    np_vals: List[float] = []
    rep_m: Dict[str, List[float]] = {k: [] for k in (
        "exp_hk_cond", "qr_hk_cond", "qr_dm001_cond", "qr_dm101_cond", "qr_cs_cond",
        "exp_hk_res", "qr_hk_res", "qr_dm001_res", "qr_dm101_res", "qr_cs_res",
        "exp_vs_qr_hk_cos", "exp_vs_qr_hk_rel",
        "exp_vs_qr_cs_cos", "exp_vs_qr_cs_rel",
        "qr_hk_80v60_cos", "qr_hk_80v60_rel",
        "qr_cs_80v60_cos", "qr_cs_80v60_rel",
        "qr_cs_vs_dm101_cos", "qr_cs_vs_dm001_cos", "qr_cs_vs_hk_cos", "qr_dm001_vs_hk_cos",
        "qr_cs_vs_dqp_cos", "qr_dm001_vs_dqp_cos", "qr_dm101_vs_dqp_cos", "qr_hk_vs_dqp_cos",
        "exp_hk_ms", "qr_hk_ms", "qr_dm001_ms", "qr_dm101_ms", "qr_cs_ms",
        "qr_hk_gnorm", "qr_dm001_gnorm", "qr_dm101_gnorm", "qr_cs_gnorm",
    )}

    # Candidates for stratified FD probe
    fd_pools: Dict[str, List[tuple]] = {"interior": [], "retry": [], "weak_active": []}

    with torch.no_grad():
        for pos, h in enumerate(test_idx):
            xf = torch.from_numpy(data["X_feat"][h]).to(device)
            da = torch.from_numpy(data["da_s"][h]).to(device)
            xh = torch.clamp(mod(xf, da) * xs_t + xm_t, min=0.0).cpu().numpy().astype(np.float64)
            sd = eng.solve_da(env, xh, need_duals=True, need_phys=False)
            if not sd["valid"]:
                counts["n_fail"] += 1
                continue
            sr = eng.solve_rt(env, net.xi_rt[h], p_g_da=sd["p_g"], need_duals=False, need_phys=False)
            if not sr["valid"]:
                counts["n_fail"] += 1
                continue
            counts["n_valid"] += 1
            pat = sd["pat"]
            qr = get_qr(pat)
            slk, mu, lam, x = sd["slack"], sd["mu"], sd["lam"], sd["x"]
            u_pg = pat.mu_adj * (sd["p_g"] - sr["p_g"])
            u_pg_norms.append(float(np.linalg.norm(u_pg)))

            keep_m = get_keep_rows(pat)
            merged_mask = np.zeros(pat.m, dtype=bool)
            merged_mask[keep_m] = True
            act = slk <= 1e-6
            if np.any(act):
                Ja = np.vstack([pat.A_d, pat.G_d[act]])
                if np.linalg.matrix_rank(Ja) < Ja.shape[0]:
                    counts["rank_def_80"] += 1
            if pat.check_unreg_kkt_singular(slk):
                counts["lu_80"] += 1
            act_m = act & merged_mask
            if np.any(act_m):
                Jm = np.vstack([pat.A_d, pat.G_d[act_m]])
                if np.linalg.matrix_rank(Jm) < Jm.shape[0]:
                    counts["rank_def_60"] += 1
                Ga_m = pat.G[act_m, :].tocsc()
                kkt_m = sparse.bmat([[pat.P, pat.A.T, Ga_m.T], [pat.A, None, None], [Ga_m, None, None]], format="csc")
                try:
                    _ = splu(kkt_m)
                except RuntimeError:
                    counts["lu_60"] += 1

            pi_hk = act.astype(np.float64)
            pi_pn = hard_pear_active_set(slk, mu, pat.sdiag, scale_normalized=True)
            pi_cs = np.minimum(
                compute_m1_margins(slk, mu, pat.sdiag, tau=0.10, tau_neg=0.005, weak_prior=0.05, scale_normalized=True)["conf"],
                0.99,
            )

            is_rep = pos in rep_set
            r_ehk = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, compute_cond=is_rep)
            r_qhk = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, compute_cond=is_rep)
            r_qhk60 = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, keep_rows=keep_m)
            r_epn = solve_schur_diag_stats(pat, None, pi_pn, u_pg, eps_cut=0.5)
            r_qpn = solve_schur_diag_stats(pat, qr, pi_pn, u_pg, eps_cut=0.5)
            r_edm001 = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, extra_damp=0.001)
            r_qdm001 = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, extra_damp=0.001, compute_cond=is_rep)
            r_edm101 = solve_schur_diag_stats(pat, None, pi_hk, u_pg, eps_cut=0.5, extra_damp=1.0 / 99.0)
            r_qdm101 = solve_schur_diag_stats(pat, qr, pi_hk, u_pg, eps_cut=0.5, extra_damp=1.0 / 99.0, compute_cond=is_rep)
            r_ecs = solve_schur_diag_stats(pat, None, pi_cs, u_pg, eps_cut=1e-3)
            r_qcs = solve_schur_diag_stats(pat, qr, pi_cs, u_pg, eps_cut=1e-3, compute_cond=is_rep)
            r_qcs60 = solve_schur_diag_stats(pat, qr, pi_cs, u_pg, eps_cut=1e-3, keep_rows=keep_m)

            counts["exp_hk_fail"] += int(r_ehk["first_fail"])
            counts["exp_hk_lsq"] += int(r_ehk["final_lsq"])
            counts["qr_hk_fail"] += int(r_qhk["first_fail"])
            counts["qr_hk_lsq"] += int(r_qhk["final_lsq"])
            counts["qr_hk_60_fail"] += int(r_qhk60["first_fail"])
            counts["exp_pn_fail"] += int(r_epn["first_fail"])
            counts["qr_pn_fail"] += int(r_qpn["first_fail"])
            counts["exp_dm001_fail"] += int(r_edm001["first_fail"])
            counts["qr_dm001_fail"] += int(r_qdm001["first_fail"])
            counts["exp_dm101_fail"] += int(r_edm101["first_fail"])
            counts["qr_dm101_fail"] += int(r_qdm101["first_fail"])
            counts["exp_cs_fail"] += int(r_ecs["first_fail"])
            counts["qr_cs_fail"] += int(r_qcs["first_fail"])
            counts["qr_cs_60_fail"] += int(r_qcs60["first_fail"])

            dx_out = pat.diff_rhs_dxpp_official(x, sd["b"], sd["h"], lam, mu, u_pg, beta=1e-4, penalty_coeff=10.0)
            counts["dxpp_lu"] += int(dx_out["used_lu"])

            bd = dqp_breakdown_step(pat, slk, mu, eps_active=1e-5)
            counts["dqp_over_dof"] += int(bd["over_dof"])
            counts["dqp_weak_mu"] += int(bd["weak_mu"])
            counts["dqp_splu_fail"] += int(bd["splu_fail"])
            counts["dqp_trig"] += int(bd["dqp_lsq_triggered"])
            counts["dqp_weak_only_splu_ok"] += int(bd["weak_mu_only_and_splu_ok"])

            in_c = (pi_cs > 1e-3) & (pat.sdiag > 1e-12)
            n_cand_cs = int(np.sum(in_c))
            n_uret = int(np.sum(in_c & (pi_cs > 1e-9) & (pi_cs < 1.0 - 1e-9)))
            np_dim = pat.n - pat.p
            uret_vals.append(n_uret)
            np_vals.append(np_dim)
            counts["cs_cand_gt_np"] += int(n_cand_cs > np_dim)
            counts["cs_uret_gt_np"] += int(n_uret > np_dim)

            if is_rep:
                g_dqp = pat.diff_rhs_dqp_lsq(slk, mu, u_pg, eps_active=1e-5)["grad"]
                rep_m["exp_hk_cond"].append(r_ehk["cond"])
                rep_m["qr_hk_cond"].append(r_qhk["cond"])
                rep_m["qr_dm001_cond"].append(r_qdm001["cond"])
                rep_m["qr_dm101_cond"].append(r_qdm101["cond"])
                rep_m["qr_cs_cond"].append(r_qcs["cond"])
                rep_m["exp_hk_res"].append(r_ehk["rel_res"])
                rep_m["qr_hk_res"].append(r_qhk["rel_res"])
                rep_m["qr_dm001_res"].append(r_qdm001["rel_res"])
                rep_m["qr_dm101_res"].append(r_qdm101["rel_res"])
                rep_m["qr_cs_res"].append(r_qcs["rel_res"])
                rep_m["exp_vs_qr_hk_cos"].append(cos_sim(r_ehk["grad"], r_qhk["grad"]))
                rep_m["exp_vs_qr_hk_rel"].append(rel_diff(r_ehk["grad"], r_qhk["grad"]))
                rep_m["exp_vs_qr_cs_cos"].append(cos_sim(r_ecs["grad"], r_qcs["grad"]))
                rep_m["exp_vs_qr_cs_rel"].append(rel_diff(r_ecs["grad"], r_qcs["grad"]))
                rep_m["qr_hk_80v60_cos"].append(cos_sim(r_qhk["grad"], r_qhk60["grad"]))
                rep_m["qr_hk_80v60_rel"].append(rel_diff(r_qhk["grad"], r_qhk60["grad"]))
                rep_m["qr_cs_80v60_cos"].append(cos_sim(r_qcs["grad"], r_qcs60["grad"]))
                rep_m["qr_cs_80v60_rel"].append(rel_diff(r_qcs["grad"], r_qcs60["grad"]))
                rep_m["qr_cs_vs_dm101_cos"].append(cos_sim(r_qcs["grad"], r_qdm101["grad"]))
                rep_m["qr_cs_vs_dm001_cos"].append(cos_sim(r_qcs["grad"], r_qdm001["grad"]))
                rep_m["qr_cs_vs_hk_cos"].append(cos_sim(r_qcs["grad"], r_qhk["grad"]))
                rep_m["qr_dm001_vs_hk_cos"].append(cos_sim(r_qdm001["grad"], r_qhk["grad"]))
                rep_m["qr_cs_vs_dqp_cos"].append(cos_sim(r_qcs["grad"], g_dqp))
                rep_m["qr_dm001_vs_dqp_cos"].append(cos_sim(r_qdm001["grad"], g_dqp))
                rep_m["qr_dm101_vs_dqp_cos"].append(cos_sim(r_qdm101["grad"], g_dqp))
                rep_m["qr_hk_vs_dqp_cos"].append(cos_sim(r_qhk["grad"], g_dqp))
                rep_m["exp_hk_ms"].append(r_ehk["bwd_ms"])
                rep_m["qr_hk_ms"].append(r_qhk["bwd_ms"])
                rep_m["qr_dm001_ms"].append(r_qdm001["bwd_ms"])
                rep_m["qr_dm101_ms"].append(r_qdm101["bwd_ms"])
                rep_m["qr_cs_ms"].append(r_qcs["bwd_ms"])
                rep_m["qr_hk_gnorm"].append(float(np.linalg.norm(r_qhk["grad"])))
                rep_m["qr_dm001_gnorm"].append(float(np.linalg.norm(r_qdm001["grad"])))
                rep_m["qr_dm101_gnorm"].append(float(np.linalg.norm(r_qdm101["grad"])))
                rep_m["qr_cs_gnorm"].append(float(np.linalg.norm(r_qcs["grad"])))

            if run_fd_probe and float(np.linalg.norm(u_pg)) > 1.0:
                if (not r_ehk["first_fail"]) and (not bd["weak_mu"]) and (not bd["splu_fail"]):
                    fd_pools["interior"].append((h, xh.copy(), sd, sr, qr))
                elif r_ehk["first_fail"]:
                    fd_pools["retry"].append((h, xh.copy(), sd, sr, qr))
                elif bd["weak_mu"]:
                    fd_pools["weak_active"].append((h, xh.copy(), sd, sr, qr))

    fd_results = None
    if run_fd_probe:
        fd_results = {}
        for cat, pool in fd_pools.items():
            if not pool:
                fd_results[cat] = []
                continue
            pick_idx = np.linspace(0, len(pool) - 1, min(4, len(pool)), dtype=int)
            rows = []
            for pi in pick_idx:
                h_i, xh_i, sd_i, sr_i, qr_i = pool[int(pi)]
                res_fd = eval_fd_and_descent(eng, env, xh_i, net.xi_rt[h_i], ora_objs[h_i], sd_i, sr_i, qr_i)
                res_fd["hour"] = int(h_i)
                res_fd["timestamp"] = str(net.timestamps[h_i])
                rows.append(res_fd)
            fd_results[cat] = rows

    nv = max(counts["n_valid"], 1)
    out = {
        "suite": suite_name,
        "method": method,
        "seed": seed,
        "n_test_total": len(test_idx),
        "counts": counts,
        "rates_pct": {
            "rank_def_80": 100.0 * counts["rank_def_80"] / nv,
            "rank_def_60": 100.0 * counts["rank_def_60"] / nv,
            "lu_80": 100.0 * counts["lu_80"] / nv,
            "lu_60": 100.0 * counts["lu_60"] / nv,
            "exp_hk_fail": 100.0 * counts["exp_hk_fail"] / nv,
            "qr_hk_fail": 100.0 * counts["qr_hk_fail"] / nv,
            "qr_hk_60_fail": 100.0 * counts["qr_hk_60_fail"] / nv,
            "exp_pn_fail": 100.0 * counts["exp_pn_fail"] / nv,
            "qr_pn_fail": 100.0 * counts["qr_pn_fail"] / nv,
            "exp_dm001_fail": 100.0 * counts["exp_dm001_fail"] / nv,
            "exp_dm101_fail": 100.0 * counts["exp_dm101_fail"] / nv,
            "exp_cs_fail": 100.0 * counts["exp_cs_fail"] / nv,
            "qr_cs_fail": 100.0 * counts["qr_cs_fail"] / nv,
            "dxpp_lu": 100.0 * counts["dxpp_lu"] / nv,
            "dqp_trig": 100.0 * counts["dqp_trig"] / nv,
            "dqp_splu_fail": 100.0 * counts["dqp_splu_fail"] / nv,
            "dqp_weak_only_splu_ok": 100.0 * counts["dqp_weak_only_splu_ok"] / nv,
            "cs_uret_gt_np": 100.0 * counts["cs_uret_gt_np"] / nv,
            "cs_cand_gt_np": 100.0 * counts["cs_cand_gt_np"] / nv,
        },
        "u_pg_norm": summarize_vals(u_pg_norms),
        "n_uret_mean": float(np.mean(uret_vals)) if uret_vals else 0.0,
        "n_minus_p_mean": float(np.mean(np_vals)) if np_vals else 0.0,
        "replay_200h": {k: summarize_vals(v) for k, v in rep_m.items()},
        "fd_probe": fd_results,
        "elapsed_sec": float(time.perf_counter() - ts),
    }
    print(
        f"  [{suite_name} | {method:<18} s{seed}] ok={counts['n_valid']}/{len(test_idx)} "
        f"exp_hk={out['rates_pct']['exp_hk_fail']:4.1f}% qr_hk={out['rates_pct']['qr_hk_fail']:4.1f}% "
        f"exp_pn={out['rates_pct']['exp_pn_fail']:4.1f}% qr_pn={out['rates_pct']['qr_pn_fail']:4.1f}% "
        f"dm001={counts['exp_dm001_fail']} cs={counts['exp_cs_fail']}/{counts['qr_cs_fail']} "
        f"dxpp_lu={out['rates_pct']['dxpp_lu']:4.2f}% rdef={out['rates_pct']['rank_def_80']:4.1f}%->{out['rates_pct']['rank_def_60']:4.1f}% "
        f"cos(cs,dm101)={out['replay_200h']['qr_cs_vs_dm101_cos']['median']:.4f} "
        f"cos(80,60)_cs={out['replay_200h']['qr_cs_80v60_cos']['median']:.4f} ({out['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return out


def _run_one_worker(args: tuple) -> Dict[str, Any]:
    suite_name, protocol, lte_scale, eps_quad, method, seed, fd_flag = args
    torch.set_num_threads(1)
    env = make_gurobi_env(threads=1)
    net = load_rts_network(n_n1_pairs=80, lte_scale=lte_scale, cont_scale=1.0)
    keep_n1_idx, _, _ = deduplicate_n1_pairs(net, tol=1e-9)
    data = build_features_and_splits(net, protocol=protocol, stride=2)
    eng = RTSZeroLeakQPEngine(net, eps_quad=eps_quad, mu_adj=0.5)
    qr_cache: Dict[int, Dict[str, Any]] = {}
    try:
        rec = replay_checkpoint(suite_name, method, seed, net, data, eng, env, keep_n1_idx, qr_cache, run_fd_probe=fd_flag)
        rec["qr_precompute"] = {
            "n_patterns": len(qr_cache),
            "precompute_ms_total": float(sum(v["precompute_ms"] for v in qr_cache.values())),
            "precompute_ms_mean": float(np.mean([v["precompute_ms"] for v in qr_cache.values()])) if qr_cache else 0.0,
        }
        return rec
    finally:
        eng.dispose_all()


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = [
        ("chrono_stress_lte0.85_eq1e-6", "chrono", 0.85, 1e-6, [
            ("hard_kkt_raw", 42, False), ("hard_kkt_raw", 43, False), ("hard_kkt_raw", 44, False),
            ("damped_hard_kkt", 42, False), ("damped_hard_kkt", 43, False), ("damped_hard_kkt", 44, False),
            ("sparse_p005_cap099", 42, True), ("sparse_p005_cap099", 43, False), ("sparse_p005_cap099", 44, False),
        ]),
        ("stratified_stress_lte0.85_eq1e-6", "stratified", 0.85, 1e-6, [
            ("hard_kkt_raw", 42, False),
            ("damped_hard_kkt", 42, False),
            ("sparse_p005_cap099", 42, True),
        ]),
        ("chrono_nom_lte1.0_eq1e-4", "chrono", 1.0, 1e-4, [
            ("hard_kkt_raw", 42, False),
            ("damped_hard_kkt", 42, False),
            ("sparse_p005_cap099", 42, False),
        ]),
        ("stratified_nom_lte1.0_eq1e-4", "stratified", 1.0, 1e-4, [
            ("hard_kkt_raw", 42, False),
            ("damped_hard_kkt", 42, False),
            ("sparse_p005_cap099", 42, False),
        ]),
    ]
    tasks = [
        (suite_name, protocol, lte_scale, eps_quad, method, seed, fd_flag)
        for suite_name, protocol, lte_scale, eps_quad, jobs in plan
        for method, seed, fd_flag in jobs
    ]
    order = {(t[0], t[4], t[5]): idx for idx, t in enumerate(tasks)}

    report: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gurobi_version": ".".join(map(str, gp.gurobi.version())),
        "runs": [],
        "qr_precompute_summary": {},
    }

    max_workers = min(9, len(tasks))
    print(f"Launching {len(tasks)} checkpoint replays with {max_workers} single-threaded workers...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one_worker, t) for t in tasks]
        for f in as_completed(futs):
            rec = f.result()
            report["runs"].append(rec)

    report["runs"].sort(key=lambda r: order[(r["suite"], r["method"], r["seed"])])
    for rec in report["runs"]:
        sn = rec["suite"]
        qp = rec.pop("qr_precompute", None)
        if qp and sn not in report["qr_precompute_summary"]:
            report["qr_precompute_summary"][sn] = qp

    report["total_elapsed_sec"] = float(time.perf_counter() - t0)
    out_p = OUT_DIR / "ckpt_replay_v1.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({report['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
