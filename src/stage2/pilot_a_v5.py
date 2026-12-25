# -*- coding: utf-8 -*-
"""
Step 4.2: Exact Spectral, Ambiguity, Weak-Band, Group Breakdown & Prop. 2 Jump Diagnostics (pilot_a_v5.json).

Evaluates on 2021 Val-61 (seed-42 linear Stage-1 checkpoint stage1_chrono_lag_v4.pt).
ZERO 26_op-fc runtime imports. Read-only cache reuse.

Reports:
  1. Unclipped gram_rank_deficit explicitly recording exact cutoff = max(1e-10, dim * eps * max(lam_max, 1.0))
     and base rows after EV-slot elimination; 61-day min of lam_min_norm.
  2. Separated counts:
       (a) true weak-band boolean hits (s_tilde <= 1e-7 & mu_tilde <= 1e-7)
       (b) intermediate probability rows (0.05 < pi < 0.95)
       (c) retained strict U (1e-9 < pi < 1 - 1e-9 restricted to C after eps_cut screening)
     plus p0=0.05 logit round-trip verification.
  3. Per-day r = |U_retained|, rank(J1), fraction of days with r > n - rank(J1), zero-curvature count.
  4. hard_pear_norm vs (mu_tilde > 1e-7) row-count difference across all 61 Val days.
  5. Mask agreement (Brier, AUROC) against THREE reference masks:
       (1) hard_pear_norm
       (2) pure slack (s <= 1e-6)
       (3) positive dual (mu > 1e-6)
     broken down by constraint group (pv_curt, load_shed, grid_power, contract_cap, batt_power,
     batt_soc, qh_bounds, K_bounds, em_nonneg, ev_service, ev_slots).
  6. Single-row microgrid RHS jump check (Proposition 2: fixed u vs recomputed u).

Output: results/stage2_v5/pilot_a_v5.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import linalg, sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

from nc_sasp_core import compute_m1_margins, compute_m2_consensus, hard_pear_active_set, sigmoid
from qp_microgrid_v5 import (
    M_SHARED_V4_DERED,
    MicrogridOracleCacheV4,
    get_shared_constraint_groups_v4,
    solve_pred_and_soft_fast_v5,
    solve_soft_schur_ev_elim_v4,
)
from standalone_v4_utils import (
    build_pipeline_v4,
    build_unified_neighbor_bank_v4,
    forward_model_sample_v4,
    set_seed,
    sha256_file,
    verify_zero_opfc_imports,
)

PROBE_V4 = ROOT / "results" / "probe_v4"
OUT_PATH = ROOT / "results" / "stage2_v5" / "pilot_a_v5.json"


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = y > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ss = s[order]
    i, n = 0, ss.size
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def clean_num(x: float) -> float | None:
    return float(x) if (x is not None and np.isfinite(x)) else None


def main() -> None:
    z = verify_zero_opfc_imports()
    assert z["zero_opfc_import_passed"], f"opfc import leak: {z}"
    set_seed(42)
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    ckpt_pre = PROBE_V4 / "chrono_lag" / "stage1_chrono_lag_v4.pt"
    pipe = build_pipeline_v4("chrono", PROBE_V4 / "chrono_lag", causal_lag_weather=True, load_scalers_if_exists=True, save_scalers=False)
    model, device, scalers, cfg = pipe["model"], pipe["device"], pipe["scalers"], pipe["cfg"]
    val_set = pipe["val_set"]
    model.load_state_dict(torch.load(ckpt_pre, map_location=device, weights_only=False)["model_state"], strict=True)
    model.eval()

    cache = MicrogridOracleCacheV4(pipe["model_cfg"], pipe["ts_all"], pipe["ev_all"], PROBE_V4 / "cache", 1e-4, False)
    val_ids = [str(val_set[i][0]) for i in range(len(val_set))]
    cache.preload_all(val_ids)
    cache.load_or_build_oracle(val_ids)

    # Verify p0=0.05 logit round-trip
    wp = 0.05
    logit_wp = float(np.log(wp / (1.0 - wp)))
    rt_wp = float(sigmoid(np.array([logit_wp]))[0])
    logit_roundtrip = {"p0": wp, "logit": logit_wp, "sigmoid_roundtrip": rt_wp, "abs_err": abs(rt_wp - wp)}

    day_data = []
    with torch.no_grad():
        for i in range(len(val_set)):
            day0, xi_hat, _, _ = forward_model_sample_v4(model, val_set[i], scalers, cfg, device)
            sqp = cache.get_qp(day0)
            ora = cache.oracle[day0]
            ctx, sdiag = cache.get_eq_and_sdiag(day0, sqp)
            res = solve_pred_and_soft_fast_v5(
                sqp, xi_hat.detach().cpu().numpy().astype(np.float64), ora["xi_true"], ora["F_perf"], need_pred_duals=True,
            )
            assert res["valid"]
            day_data.append((day0, sqp, ora, ctx, sdiag, res, sqp.R.T @ res["g_r"]))

    # Also build constraint group slices per day
    shared_groups = get_shared_constraint_groups_v4(keep_zero_shed_vars=False)
    group_names = list(shared_groups.keys()) + ["ev_service", "ev_slots"]

    specs = [
        {"name": "hard_kkt_raw",              "kind": "hard_kkt",       "tp": 0.0,  "tn": 0.0,   "p0": 0.0,  "ecut": 0.5},
        {"name": "hard_pear_raw",             "kind": "hard_pear_raw",  "tp": 0.0,  "tn": 0.0,   "p0": 0.0,  "ecut": 0.5},
        {"name": "hard_pear_norm",            "kind": "hard_pear_norm", "tp": 0.0,  "tn": 0.0,   "p0": 0.0,  "ecut": 0.5},
        {"name": "damped_hard_kkt_g0.001",    "kind": "damped",         "tp": 0.0,  "tn": 0.0,   "p0": 0.0,  "ecut": 0.5, "damp": 0.001},
        {"name": "dense_soft_0.10_0.05_p0.05","kind": "soft_m1",        "tp": 0.10, "tn": 0.05,  "p0": 0.05, "ecut": 1e-3},
        {"name": "soft_0.10_0.05_p0.00",      "kind": "soft_m1",        "tp": 0.10, "tn": 0.05,  "p0": 0.0,  "ecut": 1e-3},
        {"name": "soft_0.10_0.005_p0.05",     "kind": "soft_m1",        "tp": 0.10, "tn": 0.005, "p0": 0.05, "ecut": 1e-3},
        {"name": "sparse_soft_0.10_0.005_p0", "kind": "soft_m1",        "tp": 0.10, "tn": 0.005, "p0": 0.0,  "ecut": 1e-3},
        {"name": "sparse_soft_0.25_0.010_p0", "kind": "soft_m1",        "tp": 0.25, "tn": 0.010, "p0": 0.0,  "ecut": 1e-3},
    ]

    # Pre-check weak-band & hard_pear_norm vs mu_tilde > 1e-7 across 61 Val days
    weak_band_counts = []
    pear_mu_diffs = []
    pear_mu_diffs_by_group: Dict[str, int] = {gn: 0 for gn in group_names}
    for day0, sqp, ora, ctx, sdiag, res, u_rhs in day_data:
        valid = sdiag > 1e-12
        d = np.sqrt(np.where(valid, sdiag, 1.0))
        s_t = np.where(valid, np.maximum(res["slack_pred"], 0.0) / d, np.inf)
        mu_t = np.where(valid, np.maximum(res["mu_pred"], 0.0) * d, 0.0)
        wb = valid & (s_t <= 1e-7) & (mu_t <= 1e-7)
        weak_band_counts.append(int(np.sum(wb)))
        p_pure = valid & (s_t < mu_t)
        p_cut = p_pure & (mu_t > 1e-7)
        diff_mask = p_pure != p_cut
        pear_mu_diffs.append(int(np.sum(diff_mask)))
        nd2 = 2 * int(np.sum(sqp.meta["veh_has_demand"]))
        for gn in group_names:
            if gn in shared_groups:
                sl = shared_groups[gn]
            elif gn == "ev_service":
                sl = slice(M_SHARED_V4_DERED, M_SHARED_V4_DERED + nd2)
            else:
                sl = slice(M_SHARED_V4_DERED + nd2, sqp.m_in)
            pear_mu_diffs_by_group[gn] += int(np.sum(diff_mask[sl]))

    methods_out: Dict[str, Any] = {}
    for spec in specs:
        ncands, nbases, nambs, n_u_ret, n_zcurv, r_gt_null, gdefs, emins_n, conds_n = [], [], [], [], [], [], [], [], []
        # Three reference masks: 1=hard_pear_norm, 2=pure_slack<=1e-6, 3=pos_dual>1e-6
        refs_brier = {"hard_pear_norm": [], "slack_le_1e6": [], "mu_gt_1e6": []}
        refs_auroc = {"hard_pear_norm": [], "slack_le_1e6": [], "mu_gt_1e6": []}
        grp_brier = {rk: {gn: [] for gn in group_names} for rk in refs_brier}
        grp_pos_rate = {gn: [] for gn in group_names}
        cutoffs_seen = []

        for day0, sqp, ora, ctx, sdiag, res, u_rhs in day_data:
            valid = sdiag > 1e-12
            kind = spec["kind"]
            if kind == "hard_kkt":
                pi = (res["slack_pred"] <= 1e-6).astype(np.float64)
            elif kind == "damped":
                pi = (res["slack_pred"] <= 1e-6).astype(np.float64)
            elif kind == "hard_pear_raw":
                pi = hard_pear_active_set(res["slack_pred"], res["mu_pred"], sdiag, scale_normalized=False)
            elif kind == "hard_pear_norm":
                pi = hard_pear_active_set(res["slack_pred"], res["mu_pred"], sdiag, scale_normalized=True)
            else:
                pi = compute_m1_margins(
                    res["slack_pred"], res["mu_pred"], sdiag,
                    tau=spec["tp"], tau_neg=spec["tn"], weak_prior=spec["p0"], scale_normalized=True,
                )["conf"]

            ecut = float(spec["ecut"])
            sol = solve_soft_schur_ev_elim_v4(
                ctx, sqp, pi, u_rhs, sdiag,
                rho=1.0, eps_cut=ecut, jitter=1e-10,
                extra_diag_damp=float(spec.get("damp", 0.0)),
                compute_cond=True, compute_active_rank=True,
            )
            ncands.append(int(sol["n_cand"]))
            nbases.append(int(sol["n_cand_base"]))
            nambs.append(int(sol["n_ambig"]))
            n_zcurv.append(int(sol["n_zero_curv"]))
            gdefs.append(int(sol["gram_rank_deficit"]))
            emins_n.append(float(sol["eig_min_norm"]))
            conds_n.append(float(sol["cond_M_norm"]))
            cutoffs_seen.append(float(max(sol["n_cand_base"] * np.finfo(np.float64).eps * max(sol["eig_max_norm"], 1.0), 1e-10)))

            # Retained strict U: 1e-9 < pi < 1 - 1e-9 AND restricted to C (pi > eps_cut & valid)
            in_C = (pi > ecut) & valid
            u_ret = int(np.sum(in_C & (pi > 1e-9) & (pi < 1.0 - 1e-9)))
            n_u_ret.append(u_ret)
            rank_j1 = int(sol.get("certain_active_full_rank", sqp.p_eq))
            r_gt_null.append(1 if u_ret > (sqp.n - rank_j1) else 0)

            # Three Oracle reference masks
            ref_masks = {
                "hard_pear_norm": ora["act_perf"].astype(np.float64),
                "slack_le_1e6": (ora["slack_perf"] <= 1e-6).astype(np.float64),
                "mu_gt_1e6": (ora["mu_perf"] > 1e-6).astype(np.float64),
            }
            for rk, ym in ref_masks.items():
                refs_brier[rk].append(float(np.mean((pi - ym) ** 2)))
                au = compute_auroc(ym, pi)
                if au is not None:
                    refs_auroc[rk].append(au)

            nd2 = 2 * int(np.sum(sqp.meta["veh_has_demand"]))
            for gn in group_names:
                if gn in shared_groups:
                    sl = shared_groups[gn]
                elif gn == "ev_service":
                    sl = slice(M_SHARED_V4_DERED, M_SHARED_V4_DERED + nd2)
                else:
                    sl = slice(M_SHARED_V4_DERED + nd2, sqp.m_in)
                if sl.stop > sl.start:
                    grp_pos_rate[gn].append(float(np.mean(ref_masks["hard_pear_norm"][sl])))
                    for rk, ym in ref_masks.items():
                        grp_brier[rk][gn].append(float(np.mean((pi[sl] - ym[sl]) ** 2)))

        fin_c = [c for c in conds_n if np.isfinite(c)]
        methods_out[spec["name"]] = {
            "spec": spec,
            "n_cand_mean": float(np.mean(ncands)),
            "n_cand_base_mean": float(np.mean(nbases)),
            "n_ambig_005_095_mean": float(np.mean(nambs)),
            "n_u_retained_strict_mean": float(np.mean(n_u_ret)),
            "n_u_retained_strict_max": int(np.max(n_u_ret)),
            "frac_days_r_gt_nullity": float(np.mean(r_gt_null)),
            "n_zero_curv_mean": float(np.mean(n_zcurv)),
            "gram_rank_deficit_mean": float(np.mean(gdefs)),
            "gram_rank_deficit_max": int(np.max(gdefs)),
            "gram_rank_deficit_days_gt0": int(sum(1 for g in gdefs if g > 0)),
            "cutoff_formula": "max(1e-10, dim_base * eps_float64 * max(lam_max_norm, 1.0))",
            "cutoff_median": float(np.median(cutoffs_seen)),
            "eig_min_norm_61d_min": clean_num(np.nanmin(emins_n)),
            "eig_min_norm_61d_median": clean_num(np.nanmedian(emins_n)),
            "cond_M_norm_median": clean_num(np.median(fin_c)) if fin_c else None,
            "cond_M_norm_max": clean_num(np.max(fin_c)) if fin_c else None,
            "brier_by_ref": {rk: float(np.mean(v)) for rk, v in refs_brier.items()},
            "auroc_by_ref": {rk: clean_num(np.mean(v)) if v else None for rk, v in refs_auroc.items()},
            "group_brier_vs_hard_pear_norm": {gn: float(np.mean(v)) for gn, v in grp_brier["hard_pear_norm"].items() if v},
            "group_pos_rate_hard_pear_norm": {gn: float(np.mean(v)) for gn, v in grp_pos_rate.items() if v},
        }
        m = methods_out[spec["name"]]
        print(
            f"  [PILOT-V5] {spec['name']:<26} | C={m['n_cand_mean']:6.1f} (b={m['n_cand_base_mean']:6.1f}) "
            f"| U_ret={m['n_u_retained_strict_mean']:6.1f} (r>null:{m['frac_days_r_gt_nullity']*100:4.0f}%) "
            f"| GDef={m['gram_rank_deficit_mean']:5.1f}({m['gram_rank_deficit_max']:3d}) "
            f"| lmin={m['eig_min_norm_61d_min']:.2e} | B(pear/slk/mu)={m['brier_by_ref']['hard_pear_norm']:.4f}/{m['brier_by_ref']['slack_le_1e6']:.4f}/{m['brier_by_ref']['mu_gt_1e6']:.4f}"
        )

    # Proposition 2 single-row microgrid RHS jump check (fixed u vs recomputed u)
    day_j, sqp_j, ora_j, ctx_j, sdiag_j, res_j, u_fixed = day_data[0]
    valid_j = sdiag_j > 1e-12
    d_j = np.sqrt(np.where(valid_j, sdiag_j, 1.0))
    margin_j = np.where(valid_j, res_j["mu_pred"] * d_j - res_j["slack_pred"] / d_j, -1e9)
    # Pick the closest-to-boundary constraint row in base block
    base_margins = np.abs(margin_j[:M_SHARED_V4_DERED])
    j_star = int(np.argmin(base_margins))
    pi_base = hard_pear_active_set(res_j["slack_pred"], res_j["mu_pred"], sdiag_j, scale_normalized=True)
    pi_flip = pi_base.copy()
    pi_flip[j_star] = 1.0 - pi_base[j_star]
    g_hard_0 = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_base, u_fixed, sdiag_j, rho=1.0, eps_cut=0.5, jitter=1e-10)["grad"]
    g_hard_1 = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_flip, u_fixed, sdiag_j, rho=1.0, eps_cut=0.5, jitter=1e-10)["grad"]
    jump_hard_fixed_u = float(np.linalg.norm(g_hard_1 - g_hard_0))
    # Soft response to moving pi[j_star] by 0.01 around 0.5
    pi_soft_raw = compute_m1_margins(res_j["slack_pred"], res_j["mu_pred"], sdiag_j, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
    pi_s0 = pi_soft_raw.copy(); pi_s0[j_star] = 0.50
    pi_s1 = pi_soft_raw.copy(); pi_s1[j_star] = 0.51
    g_s0 = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_s0, u_fixed, sdiag_j, rho=1.0, eps_cut=1e-3, jitter=1e-10)["grad"]
    g_s1 = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_s1, u_fixed, sdiag_j, rho=1.0, eps_cut=1e-3, jitter=1e-10)["grad"]
    jump_soft_delta001 = float(np.linalg.norm(g_s1 - g_s0))
    # Also perturb xi_hat by +0.5% load around boundary to inspect recomputed-u jump
    xi_hat_0 = forward_model_sample_v4(model, val_set[0], scalers, cfg, device)[1].detach().cpu().numpy().astype(np.float64)
    xi_hat_p = xi_hat_0.copy(); xi_hat_p[:144] *= 1.005
    rp = solve_pred_and_soft_fast_v5(sqp_j, xi_hat_p, ora_j["xi_true"], ora_j["F_perf"], need_pred_duals=True)
    pi_p_hard = hard_pear_active_set(rp["slack_pred"], rp["mu_pred"], sdiag_j, scale_normalized=True)
    pi_p_soft = compute_m1_margins(rp["slack_pred"], rp["mu_pred"], sdiag_j, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
    g_hp = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_p_hard, sqp_j.R.T @ rp["g_r"], sdiag_j, rho=1.0, eps_cut=0.5, jitter=1e-10)["grad"]
    g_sp = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_p_soft, sqp_j.R.T @ rp["g_r"], sdiag_j, rho=1.0, eps_cut=1e-3, jitter=1e-10)["grad"]
    g_h0_full = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_base, u_fixed, sdiag_j, rho=1.0, eps_cut=0.5, jitter=1e-10)["grad"]
    g_s0_full = solve_soft_schur_ev_elim_v4(ctx_j, sqp_j, pi_soft_raw, u_fixed, sdiag_j, rho=1.0, eps_cut=1e-3, jitter=1e-10)["grad"]
    prop2_check = {
        "day": day_j,
        "boundary_row_idx": j_star,
        "boundary_row_margin": float(margin_j[j_star]),
        "fixed_u_hard_single_row_flip_l2": jump_hard_fixed_u,
        "fixed_u_soft_delta_pi_0.01_l2": jump_soft_delta001,
        "perturb_0.5pct_load_mask_flips_hard_pear": int(np.sum(pi_p_hard != pi_base)),
        "perturb_0.5pct_load_recomputed_u_hard_l2": float(np.linalg.norm(g_hp - g_h0_full)),
        "perturb_0.5pct_load_recomputed_u_soft_l2": float(np.linalg.norm(g_sp - g_s0_full)),
    }

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "zero_opfc_import_passed": bool(z["zero_opfc_import_passed"]),
        "stage1_ckpt": str(ckpt_pre),
        "stage1_sha256": sha256_file(ckpt_pre),
        "n_val_days": len(day_data),
        "p0_005_logit_roundtrip": logit_roundtrip,
        "weak_band_boolean_hits_61d": {
            "mean": float(np.mean(weak_band_counts)),
            "min": int(np.min(weak_band_counts)),
            "max": int(np.max(weak_band_counts)),
        },
        "hard_pear_norm_vs_mu_gt_1e7_row_diff_61d": {
            "mean": float(np.mean(pear_mu_diffs)),
            "max": int(np.max(pear_mu_diffs)),
            "total": int(np.sum(pear_mu_diffs)),
            "by_group_total": pear_mu_diffs_by_group,
        },
        "methods": methods_out,
        "prop2_microgrid_rhs_jump_check": prop2_check,
        "wall_sec": float(time.perf_counter() - t0),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PILOT A V5 DONE] Saved {OUT_PATH} ({report['wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
