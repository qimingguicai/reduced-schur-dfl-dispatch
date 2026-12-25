# -*- coding: utf-8 -*-
"""
Paper 2 (NC-SASP) Round 4 Clean Re-Run (v5, Route A):
Single-Command Standalone Evaluation, Statistical Export & GO/NO-GO Summary Engine.

STRICT RULES:
  - ZERO 26_op-fc runtime imports (verified at startup).
  - ZERO mixing of squared-loss probe_v4 runs! Reads ONLY:
      1. results/stage2_v5/          (origin: v5_fresh_locked_linear)
      2. results/probe_v4_a2/        (ONLY if step0_equivalence_check_v5.json passed! origin: probe_v4_a2_verified_equiv)
      3. results/stage2_v4/          (origin: stage2_v4_linear)
      4. Stage-1 MSE checkpoints     (origin: stage1_mse_pretrained; read-only)
  - Strict JSON standard: converts NaN/Inf to null and writes with allow_nan=False.
  - Complete (n_seeds, n_days) float64 matrices saved to results/stage2_v5/daily_seed_matrix_v5.npz.
  - Independent raw-ISO EV verifier (audit_unit_tests_v5.py) run on every evaluated checkpoint test set.

Deliverables written to results/stage2_v5/ (+ docs/ROUND4_V5_SUMMARY.md):
  1. manifest_v5.json
  2. eval_chrono_lag_v5.json
  3. eval_chrono_obs_v5.json
  4. eval_stratified_v5.json
  5. daily_seed_matrix_v5.npz
  6. serial_timing_v5.json
  7. weather_noise_v5.json
  8. docs/ROUND4_V5_SUMMARY.md
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

from audit_unit_tests_v5 import independent_raw_iso_verify_day, load_raw_ev_calendar_stdlib
from qp_microgrid_v5 import (
    C_EM_VOLL_EUR_KWH,
    DT_H,
    EPS_EM_QUAD,
    H_HOURS,
    MicrogridOracleCacheV4 as MicrogridOracleCacheV5,
    SparseQPV4,
    T_STEPS,
    solve_pred_and_soft_fast_v5,
    solve_sparse_qp_gurobi_v4,
)
from standalone_v4_utils import (
    _SOUTH_HEMI_SEASON,
    build_pipeline_v4,
    forward_model_sample_v4,
    sha256_file,
    verify_zero_opfc_imports,
)
from train_stage2_v5 import (
    collect_env_meta_v5,
    get_scaler_dir,
    parse_protocol,
    resolve_stage1_ckpt,
)

PROBE_V4_ROOT = ROOT / "results" / "probe_v4"
PROBE_A2_ROOT = ROOT / "results" / "probe_v4_a2"
STAGE2_V4_ROOT = ROOT / "results" / "stage2_v4"
STAGE2_V5_ROOT = ROOT / "results" / "stage2_v5"
SUMMARY_MD_PATH = ROOT / "docs" / "ROUND4_V5_SUMMARY.md"


# ==============================================================================
# Strict JSON helper (never emit NaN / Infinity)
# ==============================================================================

def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def dump_json_strict(path: Path, data: Any) -> None:
    clean = sanitize_json(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")


# ==============================================================================
# Subsets & Read-Only Linear Run Resolution
# ==============================================================================

def identify_extreme_26_days(ts_all: pd.DataFrame, model_cfg: Dict[str, Any]) -> set:
    p_b_max = float(model_cfg["opt_hyper"]["p_b_max"])
    extreme = set()
    for d, g in ts_all.groupby(ts_all.index.date):
        dstr = d.isoformat()
        if dstr < "2021-01-02":
            continue
        pgm = float(g["p_g_max"].iloc[0])
        req = (1.0 - g["h_t"].to_numpy(dtype=np.float64)) * g["L_t"].to_numpy(dtype=np.float64) - g["p_pv"].to_numpy(dtype=np.float64)
        if float(np.max(req)) > (pgm + p_b_max):
            extreme.add(dstr)
    return extreme


def compute_common_high_netload_subset(day_ids: List[str], cache: MicrogridOracleCacheV5, frac: float = 0.10) -> List[str]:
    scored = []
    for d in day_ids:
        xi = cache.oracle[d]["xi_true"]
        scored.append((float(np.max(xi[:T_STEPS] - xi[T_STEPS:])), d))
    scored.sort(key=lambda x: x[0], reverse=True)
    k = max(1, int(np.ceil(frac * len(day_ids))))
    return sorted(d for _, d in scored[:k])


def resolve_clean_linear_run_dir(
    proto: str,
    exp_name: str,
    allow_a2_reuse: bool,
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Search strictly linear-recipe directories ONLY (NEVER probe_v4 squared-loss runs!):
      1. results/stage2_v5/{proto}/{exp_name}                -> v5_fresh_locked_linear
      2. results/stage2_v5/serial_timing_v5/{exp_name}       -> v5_fresh_serial_timing  (chrono_lag only)
      3. results/probe_v4_a2/{proto}/{exp_name}              -> probe_v4_a2_verified_equiv (if allow_a2_reuse)
      4. results/stage2_v4/{proto}/{exp_name}                -> stage2_v4_linear
    """
    candidates: List[Tuple[Path, str]] = [
        (STAGE2_V5_ROOT / proto / exp_name, "v5_fresh_locked_linear"),
    ]
    if proto == "chrono_lag":
        candidates.append((STAGE2_V5_ROOT / "serial_timing_v5" / exp_name, "v5_fresh_serial_timing"))
    if allow_a2_reuse:
        candidates.append((PROBE_A2_ROOT / proto / exp_name, "probe_v4_a2_verified_equiv"))
    candidates.append((STAGE2_V4_ROOT / proto / exp_name, "stage2_v4_linear"))

    for p, origin in candidates:
        if (p / "best.pt").exists():
            return p, origin
    return None, None


def load_run_provenance(run_dir: Path, origin: str, proto: str, fam: str, seed: int) -> Dict[str, Any]:
    sp = run_dir / "summary.json"
    pt = run_dir / "best.pt"
    base: Dict[str, Any] = {
        "protocol": proto,
        "method": fam,
        "seed": int(seed),
        "origin": origin,
        "source_dir": str(run_dir),
        "best_pt_sha256": sha256_file(pt),
    }
    if not sp.exists():
        base.update({"summary_exists": False, "train_skips": 0, "wall_min": 0.0, "best_epoch": 0})
        return base

    j = json.loads(sp.read_text(encoding="utf-8"))
    wm = float(j.get("total_wall_min", 0.0) or 0.0)
    if wm <= 0.0 and isinstance(j.get("timing_breakdown"), dict):
        wm = float(j["timing_breakdown"].get("total_wall_min", 0.0) or 0.0)
    if wm <= 0.0 and isinstance(j.get("timing"), dict):
        wm = float(j["timing"].get("total_wall_min", 0.0) or 0.0)
    if wm <= 0.0:
        wm = float(j.get("total_wall_sec", 0.0) or 0.0) / 60.0

    # Strict provenance check: confirm we never accidentally pull a squared-loss run
    lf = str(j.get("loss_formula", "") or "")
    if "reg_loss ** 2" in lf or "delta^2" in lf or "0.3 *" in lf:
        raise RuntimeError(f"FORBIDDEN squared-loss run resolved for {proto}/{fam} s{seed}: {run_dir} ({lf})")

    sa = j.get("solve_accounting") if isinstance(j.get("solve_accounting"), dict) else {}
    tb = j.get("timing_breakdown") if isinstance(j.get("timing_breakdown"), dict) else {}
    best_val_dict = j.get("best_val") if isinstance(j.get("best_val"), dict) else {}
    base.update({
        "summary_exists": True,
        "preset": j.get("preset"),
        "stage1_sha256": j.get("stage1_sha256"),
        "loss_formula": j.get("loss_formula", "reg_loss/100 + 0.1*mse_net (legacy implicit default)"),
        "lr": j.get("lr", 3e-4),
        "weight_decay": j.get("weight_decay", 1e-5),
        "grad_clip": j.get("grad_clip", 1.0),
        "top_k": j.get("top_k", 8),
        "nb_mode": j.get("nb_mode", "sim_weighted"),
        "resolved_args_recorded": "resolved_args" in j,
        "best_epoch": int(j.get("best_epoch", 0) or 0),
        "best_val_regret_mean": j.get("best_val_regret_mean", best_val_dict.get("val_regret_mean")),
        "train_skips": int(j.get("total_skips", 0) or 0),
        "skips_by_reason": j.get("skips_by_reason", {}),
        "n_grad_nonfinite": int(j.get("total_grad_nonfinite_entries", 0) or 0),
        "n_grad_nonfinite_steps_skipped": int(j.get("total_grad_nonfinite_steps_skipped", 0) or 0),
        "n_grad_clipped": int(j.get("total_grad_clipped_entries", 0) or 0),
        "warm_cache_qp_solves": sa.get("warm_cache_qp_solves"),
        "solve_accounting": sa if sa else None,
        "timing_breakdown": tb if tb else None,
        "m2_diagnostics": j.get("m2_diagnostics"),
        "train_ncand_mean": j.get("train_ncand_mean"),
        "train_nambig_mean": j.get("train_nambig_mean"),
        "wall_min": wm,
        "config": j.get("config", {}),
    })
    return base


# ==============================================================================
# Exact Objective & Physical Decomposition (Non-VOLL vs VOLL, K_hat vs K, BESS energy vs slot)
# ==============================================================================

def decompose_qp_objective_v5(
    sqp: SparseQPV4,
    x: np.ndarray,
    c_DA: np.ndarray,
    model_cfg: Dict[str, Any],
) -> Dict[str, float]:
    opt = model_cfg["opt_hyper"]
    costs = model_cfg["costs"]
    ab, ae, ag = float(opt["alpha_b"]), float(opt["alpha_e"]), float(opt["alpha_g"])
    dt = DT_H
    sx = sqp.split_x(x)

    omega_end, E_b0 = float(opt["omega_end"]), float(opt["E_b0"])
    E_T = float(sx["E_b"][-1])
    b_end = ab * (0.5 * omega_end * (E_T ** 2) - omega_end * E_b0 * E_T)
    b_deg = ab * float(opt["kappa_pb"]) * float(np.sum((sx["p_b_ch"] + sx["p_b_dis"]) ** 2))
    b_reg = ab * float(opt["eps_bcd"]) * float(np.sum(sx["p_b_ch"] ** 2 + sx["p_b_dis"] ** 2))
    lam_br = float(opt.get("lambda_b_ramp", 0.0))
    b_ramp = ab * lam_br * float(np.sum(np.diff(sx["p_b_ch"]) ** 2 + np.diff(sx["p_b_dis"]) ** 2)) if lam_br > 0 else 0.0
    term_batt = b_end + b_deg + b_reg + b_ramp

    n_dem = int(sqp.meta["n_dem"])
    has_dem = np.asarray(sqp.meta["veh_has_demand"], dtype=bool)
    gam = sx["gamma_e"]
    cg = ae * float(opt["c_gamma"]) / float(n_dem)
    ev_gam = float(cg * np.sum(gam[has_dem] ** 2 - 2.0 * gam[has_dem]))
    ev_ramp = (ae * float(opt["lambda_ev_ramp"]) / float(n_dem)) * float(np.sum(np.diff(sx["p_ev"]) ** 2))
    ev_reg = ae * float(opt["eps_EV"]) * float(np.sum(sx["p_ev"] ** 2)) + ae * float(sqp.meta["eps_ev_veh"]) * float(np.sum(sx["p_slots"] ** 2))
    term_ev = ev_gam + ev_ramp + ev_reg

    g_da = ag * dt * float(np.dot(c_DA, sx["q_t"]))
    g_curt = ag * dt * float(costs["c_curt"]) * float(np.sum(sx["p_curt"]))
    g_shed = ag * dt * float(costs["c_shed"]) * float(np.sum(sx["p_shed"]))
    g_em_lin = ag * dt * float(sqp.meta["c_em_eur_kwh"]) * float(np.sum(sx["p_em"]))
    g_em_quad = ag * float(sqp.meta["eps_em_quad"]) * float(np.sum(sx["p_em"] ** 2))
    g_cap_lin = ag * float(opt["c_cap"]) * float(sx["K"])
    g_dev = ag * float(opt["c_dev"]) * float(np.sum((sx["p_g"] - sx["q_t"]) ** 2))
    g_exc = ag * float(opt["c_exc"]) * float(np.sum(sx["s_cap"] ** 2))
    g_ramp = ag * float(opt["c_ramp"]) * float(np.sum(np.diff(sx["p_g"]) ** 2))
    g_reg = ag * (
        float(opt["eps_g"]) * float(np.sum(sx["p_g"] ** 2))
        + float(opt["eps_q"]) * float(np.sum(sx["q_t"] ** 2))
        + float(opt["eps_curt"]) * float(np.sum(sx["p_curt"] ** 2))
        + float(opt["eps_shed"]) * float(np.sum(sx["p_shed"] ** 2))
        + float(opt["eps_K"]) * float(sx["K"] ** 2)
    )
    term_ridge = 0.5 * float(opt["sigma_reg"]) * float(np.dot(x, x))
    total_recon = term_batt + term_ev + g_da + g_curt + g_shed + g_em_lin + g_em_quad + g_cap_lin + g_dev + g_exc + g_ramp + g_reg + term_ridge
    exact_obj = 0.5 * float(x @ (sqp.P_sp @ x)) + float(np.dot(sqp.q, x))
    return {
        "total_exact": exact_obj,
        "total_recon": total_recon,
        "recon_abs_err": abs(total_recon - exact_obj),
        "batt": term_batt,
        "ev": term_ev,
        "grid_da": g_da,
        "grid_cap_lin": g_cap_lin,
        "grid_curt": g_curt,
        "grid_shed": g_shed,
        "grid_em_voll_lin": g_em_lin,
        "grid_em_voll_quad": g_em_quad,
        "grid_dev": g_dev,
        "grid_cap_exc": g_exc,
        "grid_ramp": g_ramp,
        "grid_reg_and_ridge": g_reg + term_ridge,
    }


def extract_phys_day_v5(
    sqp: SparseQPV4,
    x: np.ndarray,
    c_DA: np.ndarray,
    model_cfg: Dict[str, Any],
    K_hat_kw: float,
) -> Dict[str, float]:
    opt = model_cfg["opt_hyper"]
    costs = model_cfg["costs"]
    dt = DT_H
    sx = sqp.split_x(x)

    da_eur = dt * float(np.dot(c_DA, sx["q_t"]))
    cap_K = float(sx["K"])
    cap_charge_eur = float(opt["c_cap"]) * cap_K
    shed_kwh = dt * float(np.sum(sx["p_shed"]))
    curt_kwh = dt * float(np.sum(sx["p_curt"]))
    em_kwh = dt * float(np.sum(np.maximum(sx["p_em"], 0.0)))
    non_voll_lin_eur = da_eur + cap_charge_eur + float(costs["c_curt"]) * curt_kwh + float(costs["c_shed"]) * shed_kwh
    voll_eur = float(sqp.meta["c_em_eur_kwh"]) * em_kwh

    excess_over_khat_kwh = dt * float(np.sum(np.maximum(sx["p_g"] - float(K_hat_kw), 0.0)))
    n_eff = int(sqp.meta["n_eff"])
    deliv_ac = float(np.sum(sqp.meta["R_e_feas_AC"][:n_eff]))
    sched_ac = dt * float(np.sum(sx["p_slots"]))
    deliv_ratio_pct = 100.0 * sched_ac / max(deliv_ac, 1e-9) if deliv_ac > 1e-9 else 100.0

    pch, pdis = sx["p_b_ch"], sx["p_b_dis"]
    bess_tp = dt * float(np.sum(pch + pdis))
    simul_mask = (pch > 1e-3) & (pdis > 1e-3)
    simul_slot_pct = 100.0 * float(np.mean(simul_mask))
    simul_energy_kwh = dt * float(np.sum(np.minimum(pch, pdis)))
    simul_energy_pct = 100.0 * simul_energy_kwh / max(bess_tp, 1e-9) if bess_tp > 1e-6 else 0.0

    return {
        "modelled_non_voll_linear_eur": non_voll_lin_eur,
        "voll_linear_eur": voll_eur,
        "da_energy_eur": da_eur,
        "cap_charge_eur": cap_charge_eur,
        "K_hat_dayahead_kw": float(K_hat_kw),
        "K_this_solution_kw": cap_K,
        "excess_over_Khat_kwh": excess_over_khat_kwh,
        "shed_kwh": shed_kwh,
        "curt_kwh": curt_kwh,
        "em_kwh": em_kwh,
        "ev_delivery_ratio_pct": deliv_ratio_pct,
        "bess_throughput_kwh": bess_tp,
        "bess_simul_slot_pct": simul_slot_pct,
        "bess_simul_energy_pct": simul_energy_pct,
    }


def eval_checkpoint_v5(
    model: torch.nn.Module,
    ckpt_path: Path,
    val_set,
    test_set,
    scalers: Dict[str, Any],
    cfg,
    device: torch.device,
    cache: MicrogridOracleCacheV5,
    raw_ev_by_date: Dict[str, List[Dict[str, Any]]],
    extreme_dates: set,
    common_peak_dates: set,
    collect_phys: bool = False,
) -> Dict[str, Any]:
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(blob["model_state"], strict=True)
    model.eval()

    def _run_split(ds, is_test: bool) -> Dict[str, Any]:
        dids, regs, regs_n, regs_e, regs_cp, regs_npk = [], [], [], [], [], []
        mse_nets, mse_pres, mse_posts = [], [], []
        l_sq, p_sq = [], []
        em_s, curt_s, shed_s, infer_ms = [], [], [], []
        ev_pass = True
        ev_max_win = ev_max_slot = ev_max_clamp = ev_max_dc = 0.0
        ev_disconn = 0
        phys_pred_rows, phys_soft_rows, decomp_rows = [], [], []
        n_failed_pred = n_failed_rec = 0

        with torch.no_grad():
            for i in range(len(ds)):
                t_inf0 = time.perf_counter()
                day0, xi_hat, mse_net, Y_raw, yhat_dn, yhat_real = forward_model_sample_v4(
                    model, ds[i], scalers, cfg, device, return_extra=True,
                )
                sqp = cache.get_qp(day0)
                ora = cache.oracle[day0]
                xh = xi_hat.detach().cpu().numpy().astype(np.float64)
                xt = ora["xi_true"]

                b_pred, h_pred = sqp.rhs(xh)
                sol_pred = solve_sparse_qp_gurobi_v4(
                    sqp.P_sp, sqp.q, sqp.A_sp, b_pred, sqp.G_sp, h_pred,
                    need_duals=False, dual_reductions_retry=True,
                )
                infer_ms.append((time.perf_counter() - t_inf0) * 1000.0)
                if sol_pred["status"] != "optimal":
                    n_failed_pred += 1
                    raise RuntimeError(f"Pred QP failed on {day0} ({sol_pred['status']}) for {ckpt_path}")

                r_hat = sqp.R @ sol_pred["x"]
                q_soft = sqp.q - sqp.RM @ r_hat
                const_soft = 0.5 * float(r_hat @ (sqp.M @ r_hat))
                b_true, h_true = sqp.rhs(xt)
                sol_soft = solve_sparse_qp_gurobi_v4(
                    sqp.P_soft_sp, q_soft, sqp.A_sp, b_true, sqp.G_sp, h_true,
                    need_duals=False, dual_reductions_retry=True,
                )
                if sol_soft["status"] != "optimal":
                    n_failed_rec += 1
                    raise RuntimeError(f"Soft QP failed on {day0} ({sol_soft['status']}) for {ckpt_path}")

                reg = max(0.0, float(sol_soft["obj"]) + const_soft - float(ora["F_perf"]))
                dids.append(day0)
                regs.append(reg)
                if day0 in extreme_dates:
                    regs_e.append(reg)
                else:
                    regs_n.append(reg)
                if day0 in common_peak_dates:
                    regs_cp.append(reg)
                else:
                    regs_npk.append(reg)

                y_raw_np = Y_raw.detach().cpu().numpy().astype(np.float64)
                y_dn_np = yhat_dn.detach().cpu().numpy().astype(np.float64)
                y_rl_np = yhat_real.detach().cpu().numpy().astype(np.float64)
                mse_nets.append(float(mse_net.item()))
                mse_pres.append(float(np.mean((y_dn_np - y_raw_np) ** 2)))
                mse_posts.append(float(np.mean((y_rl_np - y_raw_np) ** 2)))
                l_sq.append((xh[:T_STEPS] - xt[:T_STEPS]) ** 2)
                p_sq.append((xh[T_STEPS:] - xt[T_STEPS:]) ** 2)

                sx_p = sqp.split_x(sol_pred["x"])
                sx_s = sqp.split_x(sol_soft["x"])
                em_s.append(float(DT_H * np.sum(np.maximum(sx_s["p_em"], 0.0))))
                curt_s.append(float(DT_H * np.sum(sx_s["p_curt"])))
                shed_s.append(float(DT_H * np.sum(sx_s["p_shed"])))

                if is_test:
                    raw_evs = raw_ev_by_date.get(day0, [])
                    ap = independent_raw_iso_verify_day(raw_evs, sqp.meta["e_ids"], sqp.meta["slot_map"], sx_p["p_slots"], sx_p["gamma_e"])
                    as_ = independent_raw_iso_verify_day(raw_evs, sqp.meta["e_ids"], sqp.meta["slot_map"], sx_s["p_slots"], sx_s["gamma_e"])
                    ev_pass = ev_pass and ap["passed"] and as_["passed"]
                    ev_max_win = max(ev_max_win, ap["max_excess_window_kwh"], as_["max_excess_window_kwh"])
                    ev_max_slot = max(ev_max_slot, ap["max_excess_slot_kwh"], as_["max_excess_slot_kwh"])
                    ev_max_clamp = max(ev_max_clamp, ap["pre_post_clamp_max_err_kw"], as_["pre_post_clamp_max_err_kw"])
                    ev_max_dc = max(ev_max_dc, ap["max_dc_overflow_kwh"], as_["max_dc_overflow_kwh"])
                    ev_disconn += int(ap["n_disconnected_power_slots"] + as_["n_disconnected_power_slots"])

                    if collect_phys:
                        c_DA = cache._ts_by_date[day0].iloc[:T_STEPS]["c_buy"].to_numpy(dtype=np.float64)
                        K_hat = float(sx_p["K"])
                        phys_pred_rows.append({"date": day0, **extract_phys_day_v5(sqp, sol_pred["x"], c_DA, cache.model_cfg, K_hat_kw=K_hat)})
                        phys_soft_rows.append({"date": day0, **extract_phys_day_v5(sqp, sol_soft["x"], c_DA, cache.model_cfg, K_hat_kw=K_hat)})
                        ds_ = decompose_qp_objective_v5(sqp, sol_soft["x"], c_DA, cache.model_cfg)
                        do_ = decompose_qp_objective_v5(sqp, ora["x_perf"], c_DA, cache.model_cfg)
                        dr = (sqp.R @ sol_soft["x"]) - r_hat
                        opt_h = cache.model_cfg["opt_hyper"]
                        anc_K = 0.5 * float(opt_h["mu_K_lock"]) * float(dr[0] ** 2)
                        anc_qh = 0.5 * float(opt_h["mu_q_lock"]) * float(np.sum(dr[1:1 + H_HOURS] ** 2))
                        anc_gam = 0.5 * float(opt_h["mu_gamma_lock"]) * float(np.sum(dr[1 + H_HOURS:] ** 2))
                        anc_tot = anc_K + anc_qh + anc_gam
                        reg_recon = (ds_["total_recon"] - do_["total_recon"]) + anc_tot
                        decomp_rows.append({
                            "date": day0,
                            "regret_exact": reg,
                            "regret_recon_err": abs(reg_recon - reg),
                            "obj_recon_err": max(ds_["recon_abs_err"], do_["recon_abs_err"]),
                            "anchor_K": anc_K,
                            "anchor_qh": anc_qh,
                            "anchor_gamma": anc_gam,
                            "anchor_total": anc_tot,
                            "delta_batt": ds_["batt"] - do_["batt"],
                            "delta_ev": ds_["ev"] - do_["ev"],
                            "delta_grid_da_cap_lin": (ds_["grid_da"] + ds_["grid_cap_lin"]) - (do_["grid_da"] + do_["grid_cap_lin"]),
                            "delta_grid_curt_shed_non_voll": (ds_["grid_curt"] + ds_["grid_shed"]) - (do_["grid_curt"] + do_["grid_shed"]),
                            "delta_grid_em_voll": (ds_["grid_em_voll_lin"] + ds_["grid_em_voll_quad"]) - (do_["grid_em_voll_lin"] + do_["grid_em_voll_quad"]),
                            "delta_grid_dev": ds_["grid_dev"] - do_["grid_dev"],
                            "delta_grid_cap_exc": ds_["grid_cap_exc"] - do_["grid_cap_exc"],
                            "delta_grid_ramp": ds_["grid_ramp"] - do_["grid_ramp"],
                            "delta_other": ds_["grid_reg_and_ridge"] - do_["grid_reg_and_ridge"],
                        })

        arr = np.asarray(regs, dtype=np.float64)
        k10 = max(1, int(np.ceil(0.10 * arr.size)))
        inf_arr = np.asarray(infer_ms, dtype=np.float64)
        by_season: Dict[str, List[float]] = {}
        for d_str, rv in zip(dids, regs):
            by_season.setdefault(_SOUTH_HEMI_SEASON[date.fromisoformat(d_str).month], []).append(rv)

        out = {
            "n_days": int(arr.size),
            "day_ids": dids,
            "daily_regrets": [float(x) for x in arr],
            "n_failed_pred": int(n_failed_pred),
            "n_failed_recourse": int(n_failed_rec),
            "regret_mean": float(np.mean(arr)),
            "regret_median": float(np.median(arr)),
            "n_normal": len(regs_n),
            "regret_normal_mean": float(np.mean(regs_n)) if regs_n else None,
            "n_extreme": len(regs_e),
            "regret_extreme_mean": float(np.mean(regs_e)) if regs_e else None,
            "regret_top10_k": int(k10),
            "regret_top10_mean": float(np.mean(np.sort(arr)[-k10:])),
            "common_high_netload_10pct_k": len(regs_cp),
            "common_high_netload_10pct_mean": float(np.mean(regs_cp)) if regs_cp else None,
            "nonpeak_k": len(regs_npk),
            "nonpeak_mean": float(np.mean(regs_npk)) if regs_npk else None,
            "seasonal_means": {k: float(np.mean(v)) for k, v in by_season.items()},
            "em_kwh_total": float(np.sum(em_s)),
            "curt_kwh_per_day": float(np.mean(curt_s)),
            "shed_kwh_per_day": float(np.mean(shed_s)),
            "mse_net": float(np.mean(mse_nets)),
            "mse_pre_kw2": float(np.mean(mse_pres)),
            "mse_post_kw2": float(np.mean(mse_posts)),
            "load_rmse_kw": float(np.sqrt(np.mean(np.concatenate(l_sq)))),
            "pv_rmse_kw": float(np.sqrt(np.mean(np.concatenate(p_sq)))),
            "infer_ms": {
                "mean": float(np.mean(inf_arr)),
                "p50": float(np.percentile(inf_arr, 50)),
                "p95": float(np.percentile(inf_arr, 95)),
                "p99": float(np.percentile(inf_arr, 99)),
                "max": float(np.max(inf_arr)),
            },
            "ev_raw_iso_audit": {
                "passed": bool(ev_pass),
                "max_excess_window_kwh": float(ev_max_win),
                "max_excess_slot_kwh": float(ev_max_slot),
                "max_dc_overflow_kwh": float(ev_max_dc),
                "pre_post_clamp_err": float(ev_max_clamp),
                "n_disconnected_power_slots": int(ev_disconn),
            },
        }
        if collect_phys and is_test:
            out["_phys_pred_rows"] = phys_pred_rows
            out["_phys_soft_rows"] = phys_soft_rows
            out["_decomp_rows"] = decomp_rows
        return out

    v_res = _run_split(val_set, is_test=False)
    t_res = _run_split(test_set, is_test=True)
    assert t_res["ev_raw_iso_audit"]["passed"], f"Independent raw-ISO EV audit FAILED on {ckpt_path}!"
    return {
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": sha256_file(ckpt_path),
        "val": {k: v for k, v in v_res.items() if not k.startswith("_") and k not in ("day_ids", "daily_regrets")},
        "test": {k: v for k, v in t_res.items() if not k.startswith("_") and k not in ("day_ids", "daily_regrets")},
        "_day_ids": t_res["day_ids"],
        "_daily_regrets": t_res["daily_regrets"],
        "_phys_pred_rows": t_res.get("_phys_pred_rows"),
        "_phys_soft_rows": t_res.get("_phys_soft_rows"),
        "_decomp_rows": t_res.get("_decomp_rows"),
    }


# ==============================================================================
# Exact Fixed Paired Bootstrap & Multi-Contrast Testing (Step 4.4)
# ==============================================================================

def _top10_mean(vec: np.ndarray) -> float:
    k = max(1, int(np.ceil(0.10 * vec.size)))
    return float(np.mean(np.sort(vec)[-k:]))


def compute_paired_stats_v5(
    day_ids: List[str],
    seeds: List[int],
    reg_a_by_seed: List[np.ndarray],
    reg_b_by_seed: List[np.ndarray],
    label_a: str,
    label_b: str,
    common_peak_mask: np.ndarray,
    contrast_role: str = "primary_locked",
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Exact Step 4.4 paired bootstrap (Delta = A - B; negative = A beats B):
      - tail_ps_diff & tail_ps_{month,week}_ci:
          Inside EVERY draw sel, recompute T(a[s, sel]) - T(b[s, sel]) per seed s, then average over s!
      - tail_curve_diff & tail_curve_{month,week}_ci:
          Computed on seed-averaged daily curves (clearly separated!).
      - common_peak_month_ci: records exact n_valid_draws AND adds seasonal-stratified block bootstrap CI.
      - Reports without_seed42, drop_one_seed range, LOMO range, Holm-ready Wilcoxon monthly/daily p, exact day-median diff.
    """
    a_mat = np.stack(reg_a_by_seed, axis=0)  # (S, N)
    b_mat = np.stack(reg_b_by_seed, axis=0)  # (S, N)
    diff_mat = a_mat - b_mat
    S, N = a_mat.shape
    a_day = np.mean(a_mat, axis=0)
    b_day = np.mean(b_mat, axis=0)
    diff_day = a_day - b_day

    # Month clusters & Southern Hemisphere season mapping
    months = sorted({d[:7] for d in day_ids})
    m_idx = [np.array([i for i, d in enumerate(day_ids) if d.startswith(m)], dtype=int) for m in months]
    m_diffs = np.array([float(np.mean(diff_day[idx])) for idx in m_idx], dtype=np.float64)
    n_m = len(months)
    m_seasons = [_SOUTH_HEMI_SEASON[int(m[5:7])] for m in months]
    season_to_m_indices: Dict[str, List[int]] = {}
    for j, sn in enumerate(m_seasons):
        season_to_m_indices.setdefault(sn, []).append(j)

    # ISO-week clusters
    wk_tags = [f"{date.fromisoformat(d).isocalendar()[0]}-W{date.fromisoformat(d).isocalendar()[1]:02d}" for d in day_ids]
    weeks = sorted(set(wk_tags))
    w_idx = [np.array([i for i, wt in enumerate(wk_tags) if wt == wk], dtype=int) for wk in weeks]
    n_w = len(weeks)

    rng = np.random.default_rng(seed)
    boot_m_mean = np.empty(n_boot, dtype=np.float64)
    boot_m_tail_ps = np.empty(n_boot, dtype=np.float64)
    boot_m_tail_curve = np.empty(n_boot, dtype=np.float64)
    boot_m_cp = np.empty(n_boot, dtype=np.float64)
    boot_ss_cp = np.empty(n_boot, dtype=np.float64)
    boot_ss_mean = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        pick = rng.integers(0, n_m, size=n_m)
        sel = np.concatenate([m_idx[j] for j in pick])
        boot_m_mean[b] = float(np.mean(diff_day[sel]))
        # Per-seed tail diff averaged over s
        boot_m_tail_ps[b] = float(np.mean([_top10_mean(a_mat[s, sel]) - _top10_mean(b_mat[s, sel]) for s in range(S)]))
        # Seed-averaged curve tail diff
        boot_m_tail_curve[b] = _top10_mean(a_day[sel]) - _top10_mean(b_day[sel])
        cp_sel = sel[common_peak_mask[sel]]
        boot_m_cp[b] = float(np.mean(diff_day[cp_sel])) if cp_sel.size > 0 else np.nan

        # Seasonal-stratified month block bootstrap
        ss_pick = []
        for sn_ms in season_to_m_indices.values():
            arr_ms = np.asarray(sn_ms, dtype=int)
            ss_pick.extend(rng.choice(arr_ms, size=arr_ms.size, replace=True).tolist())
        sel_ss = np.concatenate([m_idx[j] for j in ss_pick])
        boot_ss_mean[b] = float(np.mean(diff_day[sel_ss]))
        cp_ss = sel_ss[common_peak_mask[sel_ss]]
        boot_ss_cp[b] = float(np.mean(diff_day[cp_ss])) if cp_ss.size > 0 else np.nan

    boot_w_mean = np.empty(n_boot, dtype=np.float64)
    boot_w_tail_ps = np.empty(n_boot, dtype=np.float64)
    boot_w_tail_curve = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_w, size=n_w)
        sel = np.concatenate([w_idx[j] for j in pick])
        boot_w_mean[b] = float(np.mean(diff_day[sel]))
        boot_w_tail_ps[b] = float(np.mean([_top10_mean(a_mat[s, sel]) - _top10_mean(b_mat[s, sel]) for s in range(S)]))
        boot_w_tail_curve[b] = _top10_mean(a_day[sel]) - _top10_mean(b_day[sel])

    # Leave-One-Month-Out
    lomo_vals = [float(np.mean(diff_day[np.concatenate([m_idx[j] for j in range(n_m) if j != omit])])) for omit in range(n_m)]

    # Per-seed & sensitivity subsets (without_seed42, drop_one_seed)
    per_seed_mean = {str(sd): float(np.mean(diff_mat[s])) for s, sd in enumerate(seeds)}
    per_seed_tail_ps = {str(sd): float(_top10_mean(a_mat[s]) - _top10_mean(b_mat[s])) for s, sd in enumerate(seeds)}
    per_seed_mean_arr = np.asarray(list(per_seed_mean.values()), dtype=np.float64)
    per_seed_tail_arr = np.asarray(list(per_seed_tail_ps.values()), dtype=np.float64)

    without_s42 = None
    if 42 in seeds and S >= 2:
        keep_idx = [s for s, sd in enumerate(seeds) if sd != 42]
        without_s42 = {
            "seeds": [seeds[s] for s in keep_idx],
            "mean_diff": float(np.mean(per_seed_mean_arr[keep_idx])),
            "tail_ps_diff": float(np.mean(per_seed_tail_arr[keep_idx])),
        }
    drop_one_mean_range = None
    drop_one_tail_range = None
    if S >= 2:
        d1_m = [float(np.mean(np.delete(per_seed_mean_arr, i))) for i in range(S)]
        d1_t = [float(np.mean(np.delete(per_seed_tail_arr, i))) for i in range(S)]
        drop_one_mean_range = [float(np.min(d1_m)), float(np.max(d1_m))]
        drop_one_tail_range = [float(np.min(d1_t)), float(np.max(d1_t))]

    w_day_p = float(stats.wilcoxon(diff_day, alternative="two-sided")[1]) if np.any(diff_day != 0) else 1.0
    w_mon_p = float(stats.wilcoxon(m_diffs, alternative="two-sided")[1]) if (n_m >= 5 and np.any(m_diffs != 0)) else 1.0

    fin_cp = boot_m_cp[np.isfinite(boot_m_cp)]
    fin_ss_cp = boot_ss_cp[np.isfinite(boot_ss_cp)]
    return {
        "comparison": f"{label_a} - {label_b}",
        "contrast_role": contrast_role,
        "seeds_paired": list(seeds),
        "n_seeds_paired": int(S),
        "n_days": int(N),
        "n_months": int(n_m),
        "n_iso_weeks": int(n_w),
        "mean_diff": float(np.mean(diff_day)),
        "median_diff_day": float(np.median(diff_day)),
        "tail_ps_diff": float(np.mean(per_seed_tail_arr)),
        "tail_curve_diff": float(_top10_mean(a_day) - _top10_mean(b_day)),
        "common_peak_diff": float(np.mean(diff_day[common_peak_mask])) if np.any(common_peak_mask) else None,
        "pct_days_a_better": float(100.0 * np.mean(diff_day < 0.0)),
        "months_a_better": int(np.sum(m_diffs < 0.0)),
        "month_boot_95ci_mean": [float(np.percentile(boot_m_mean, 2.5)), float(np.percentile(boot_m_mean, 97.5))],
        "month_boot_95ci_tail_ps": [float(np.percentile(boot_m_tail_ps, 2.5)), float(np.percentile(boot_m_tail_ps, 97.5))],
        "month_boot_95ci_tail_curve": [float(np.percentile(boot_m_tail_curve, 2.5)), float(np.percentile(boot_m_tail_curve, 97.5))],
        "month_boot_95ci_common_peak": [float(np.percentile(fin_cp, 2.5)), float(np.percentile(fin_cp, 97.5))] if fin_cp.size else [None, None],
        "common_peak_month_n_valid_draws": int(fin_cp.size),
        "seasonal_stratified_boot_95ci_mean": [float(np.percentile(boot_ss_mean, 2.5)), float(np.percentile(boot_ss_mean, 97.5))],
        "seasonal_stratified_boot_95ci_common_peak": [float(np.percentile(fin_ss_cp, 2.5)), float(np.percentile(fin_ss_cp, 97.5))] if fin_ss_cp.size else [None, None],
        "seasonal_stratified_cp_n_valid_draws": int(fin_ss_cp.size),
        "week_boot_95ci_mean": [float(np.percentile(boot_w_mean, 2.5)), float(np.percentile(boot_w_mean, 97.5))],
        "week_boot_95ci_tail_ps": [float(np.percentile(boot_w_tail_ps, 2.5)), float(np.percentile(boot_w_tail_ps, 97.5))],
        "week_boot_95ci_tail_curve": [float(np.percentile(boot_w_tail_curve, 2.5)), float(np.percentile(boot_w_tail_curve, 97.5))],
        "lomo_mean_range": [float(np.min(lomo_vals)), float(np.max(lomo_vals))],
        "without_seed42": without_s42,
        "drop_one_seed_mean_range": drop_one_mean_range,
        "drop_one_seed_tail_ps_range": drop_one_tail_range,
        "wilcoxon_monthly_p": w_mon_p,
        "wilcoxon_daily_p_descriptive_only": w_day_p,
        "per_seed_mean_diffs": per_seed_mean,
        "per_seed_tail_ps_diffs": per_seed_tail_ps,
    }


def apply_holm_bonferroni(paired_dict: Dict[str, Dict[str, Any]], keys: List[str]) -> None:
    present = [k for k in keys if k in paired_dict]
    if not present:
        return
    for p_field, out_field in [("wilcoxon_monthly_p", "holm_monthly_p"), ("wilcoxon_daily_p_descriptive_only", "holm_daily_p_descriptive")]:
        items = sorted([(k, float(paired_dict[k][p_field])) for k in present], key=lambda x: x[1])
        m = len(items)
        rm = 0.0
        for rank, (k, pv) in enumerate(items):
            rm = max(rm, min(1.0, pv * (m - rank)))
            paired_dict[k][out_field] = float(rm)


def aggregate_family_v5(seed_map: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted(seed_map.keys())
    def _agg(fn):
        vals = [fn(seed_map[s]) for s in seeds]
        vals_f = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return {
            "per_seed": {str(s): (float(v) if v is not None and math.isfinite(float(v)) else None) for s, v in zip(seeds, vals)},
            "mean": float(np.mean(vals_f)) if vals_f else None,
            "sd": float(np.std(vals_f, ddof=1)) if len(vals_f) > 1 else 0.0,
        }

    d_mat = np.stack([np.asarray(seed_map[s]["_daily_regrets"], dtype=np.float64) for s in seeds], axis=0)
    seed_avg_daily = np.mean(d_mat, axis=0)
    seasons = sorted(seed_map[seeds[0]]["test"]["seasonal_means"].keys())
    origins = sorted({str(seed_map[s]["train"].get("origin", "unknown")) for s in seeds})
    return {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "origins": origins,
        "val_regret_mean": _agg(lambda e: e["val"]["regret_mean"]),
        "test_regret_mean": _agg(lambda e: e["test"]["regret_mean"]),
        "test_regret_median": _agg(lambda e: e["test"]["regret_median"]),
        "test_normal_mean": _agg(lambda e: e["test"]["regret_normal_mean"]),
        "test_extreme_mean": _agg(lambda e: e["test"]["regret_extreme_mean"]),
        "test_top10_per_seed": _agg(lambda e: e["test"]["regret_top10_mean"]),
        "test_seed_avg_curve_top10": _top10_mean(seed_avg_daily),
        "test_common_high_netload_10pct": _agg(lambda e: e["test"]["common_high_netload_10pct_mean"]),
        "test_nonpeak_mean": _agg(lambda e: e["test"]["nonpeak_mean"]),
        "seasonal": {sn: _agg(lambda e, _sn=sn: e["test"]["seasonal_means"][_sn]) for sn in seasons},
        "test_em_kwh_total": _agg(lambda e: e["test"]["em_kwh_total"]),
        "test_curt_kwh_d": _agg(lambda e: e["test"]["curt_kwh_per_day"]),
        "test_shed_kwh_d": _agg(lambda e: e["test"]["shed_kwh_per_day"]),
        "test_mse_net": _agg(lambda e: e["test"]["mse_net"]),
        "test_mse_pre_kw2": _agg(lambda e: e["test"]["mse_pre_kw2"]),
        "test_mse_post_kw2": _agg(lambda e: e["test"]["mse_post_kw2"]),
        "test_load_rmse_kw": _agg(lambda e: e["test"]["load_rmse_kw"]),
        "test_pv_rmse_kw": _agg(lambda e: e["test"]["pv_rmse_kw"]),
        "infer_ms_p50_mean": float(np.mean([seed_map[s]["test"]["infer_ms"]["p50"] for s in seeds])),
        "infer_ms_p95_mean": float(np.mean([seed_map[s]["test"]["infer_ms"]["p95"] for s in seeds])),
        "infer_ms_p99_mean": float(np.mean([seed_map[s]["test"]["infer_ms"]["p99"] for s in seeds])),
        "infer_ms_max": float(np.max([seed_map[s]["test"]["infer_ms"]["max"] for s in seeds])),
        "train_wall_min": _agg(lambda e: e["train"].get("wall_min", 0.0)),
        "train_ncand_mean": _agg(lambda e: e["train"].get("train_ncand_mean")),
        "train_nambig_mean": _agg(lambda e: e["train"].get("train_nambig_mean")),
        "train_skips_total": int(sum(e["train"].get("train_skips", 0) for e in seed_map.values())),
        "all_ev_raw_iso_audit_passed": bool(all(e["test"]["ev_raw_iso_audit"]["passed"] for e in seed_map.values())),
    }


def summarize_subset_decompositions(
    lag_eval_raw: Dict[str, Dict[int, Dict[str, Any]]],
    extreme_dates: set,
    common_peak_dates: set,
) -> Dict[str, Any]:
    subsets = {
        "all_365": lambda d: True,
        "normal_353": lambda d: d not in extreme_dates,
        "extreme_12": lambda d: d in extreme_dates,
        "common_peak_37": lambda d: d in common_peak_dates,
        "nonpeak_328": lambda d: d not in common_peak_dates,
    }
    out: Dict[str, Any] = {}
    for fam, smap in lag_eval_raw.items():
        all_p = [r for sd in sorted(smap) for r in (smap[sd]["_phys_pred_rows"] or [])]
        all_s = [r for sd in sorted(smap) for r in (smap[sd]["_phys_soft_rows"] or [])]
        all_d = [r for sd in sorted(smap) for r in (smap[sd]["_decomp_rows"] or [])]
        if not all_p:
            continue
        fam_rec: Dict[str, Any] = {"n_seeds_pooled": len(smap)}
        for sn, pred in subsets.items():
            sp = [r for r in all_p if pred(r["date"])]
            ss = [r for r in all_s if pred(r["date"])]
            sd_ = [r for r in all_d if pred(r["date"])]
            if not sp:
                continue
            def _mean_dict(rows):
                ks = [k for k in rows[0] if k != "date"]
                return {k: float(np.mean([r[k] for r in rows])) for k in ks}
            d_m = _mean_dict(sd_)
            d_m["max_obj_recon_err"] = float(np.max([r["obj_recon_err"] for r in sd_]))
            d_m["max_regret_recon_err"] = float(np.max([r["regret_recon_err"] for r in sd_]))
            fam_rec[sn] = {
                "n_seed_days": len(sp),
                "x_pred": _mean_dict(sp),
                "x_soft": _mean_dict(ss),
                "regret_decomposition_signed": d_m,
            }
        out[fam] = fam_rec
    return out


def compute_factorial_2x2_summary(
    eval_by_fam: Dict[str, Dict[int, Dict[str, Any]]],
    pilot_a_path: Path,
) -> Optional[Dict[str, Any]]:
    cells_spec = {
        "p0.00_tn0.005": ("sparse_soft_tp0.10_tn0.005", "sparse_soft_0.10_0.005_p0"),
        "p0.00_tn0.050": ("soft_p0.00_tn0.05", "soft_0.10_0.05_p0.00"),
        "p0.05_tn0.005": ("soft_p0.05_tn0.005", "soft_0.10_0.005_p0.05"),
        "p0.05_tn0.050": ("dense_soft_tp0.10_tn0.05_p0.05", "dense_soft_0.10_0.05_p0.05"),
    }
    if not all(f in eval_by_fam and all(s in eval_by_fam[f] for s in (42, 43, 44)) for f, _ in cells_spec.values()):
        return None
    pilot_methods = {}
    if pilot_a_path.exists():
        pilot_methods = json.loads(pilot_a_path.read_text(encoding="utf-8")).get("methods", {})

    def _cell_metric(fam: str, fn):
        return {str(s): float(fn(eval_by_fam[fam][s])) for s in (42, 43, 44)}

    cells: Dict[str, Any] = {}
    for ck, (fam, pkey) in cells_spec.items():
        rm = _cell_metric(fam, lambda e: e["test"]["regret_mean"])
        rn = _cell_metric(fam, lambda e: e["test"]["regret_normal_mean"])
        re_ = _cell_metric(fam, lambda e: e["test"]["regret_extreme_mean"])
        rt = _cell_metric(fam, lambda e: e["test"]["regret_top10_mean"])
        wm = _cell_metric(fam, lambda e: e["train"].get("wall_min", 0.0))
        nc = [e["train"].get("train_ncand_mean") for s in (42, 43, 44) for e in [eval_by_fam[fam][s]] if e["train"].get("train_ncand_mean") is not None]
        pm = pilot_methods.get(pkey) or pilot_methods.get(fam) or {}
        cells[ck] = {
            "family": fam,
            "regret_mean": float(np.mean(list(rm.values()))),
            "regret_sd": float(np.std(list(rm.values()), ddof=1)),
            "regret_per_seed": rm,
            "normal_mean": float(np.mean(list(rn.values()))),
            "extreme_mean": float(np.mean(list(re_.values()))),
            "tail_ps_mean": float(np.mean(list(rt.values()))),
            "train_wall_min_mean": float(np.mean(list(wm.values()))),
            "train_ncand_mean": float(np.mean(nc)) if nc else None,
            "pilot_brier_vs_pear": pm.get("brier_by_ref", {}).get("hard_pear_norm") if pm else None,
            "pilot_auroc_vs_pear": pm.get("auroc_by_ref", {}).get("hard_pear_norm") if pm else None,
        }

    # Factorial contrasts across seeds 42, 43, 44
    def _effect_stats(metric_key: str):
        c00 = np.array([eval_by_fam[cells_spec["p0.00_tn0.005"][0]][s]["test"][metric_key] for s in (42, 43, 44)], dtype=np.float64)
        c01 = np.array([eval_by_fam[cells_spec["p0.00_tn0.050"][0]][s]["test"][metric_key] for s in (42, 43, 44)], dtype=np.float64)
        c10 = np.array([eval_by_fam[cells_spec["p0.05_tn0.005"][0]][s]["test"][metric_key] for s in (42, 43, 44)], dtype=np.float64)
        c11 = np.array([eval_by_fam[cells_spec["p0.05_tn0.050"][0]][s]["test"][metric_key] for s in (42, 43, 44)], dtype=np.float64)
        eff_p0 = 0.5 * ((c10 - c00) + (c11 - c01))
        eff_tn = 0.5 * ((c01 - c00) + (c11 - c10))
        inter = (c11 - c10) - (c01 - c00)
        return {
            "main_effect_p0_0.05_minus_0.00": {"mean": float(np.mean(eff_p0)), "per_seed": {str(s): float(v) for s, v in zip((42, 43, 44), eff_p0)}},
            "main_effect_tau_neg_0.05_minus_0.005": {"mean": float(np.mean(eff_tn)), "per_seed": {str(s): float(v) for s, v in zip((42, 43, 44), eff_tn)}},
            "interaction_p0_x_tau_neg": {"mean": float(np.mean(inter)), "per_seed": {str(s): float(v) for s, v in zip((42, 43, 44), inter)}},
        }

    return {
        "seeds": [42, 43, 44],
        "tau_pos_fixed": 0.10,
        "rho_fixed": 1.0,
        "m2_enabled": False,
        "cells": cells,
        "effects_test_regret_mean": _effect_stats("regret_mean"),
        "effects_test_normal_mean": _effect_stats("regret_normal_mean"),
        "effects_test_extreme_mean": _effect_stats("regret_extreme_mean"),
        "effects_test_tail_ps": _effect_stats("regret_top10_mean"),
    }


# ==============================================================================
# Weather Noise Sensitivity (AR(1) phi=0.8 with EXACT Failure Logging)
# ==============================================================================

def run_weather_noise_v5(
    pipe_obs: Dict[str, Any],
    cache: MicrogridOracleCacheV5,
    obs_ckpts: Dict[str, Dict[int, Path]],
) -> Dict[str, Any]:
    print("\n================ STEP 4.4: WEATHER NOISE SENSITIVITY (AR(1) phi=0.8) ================")
    t0 = time.perf_counter()
    model, device, scalers, cfg = pipe_obs["model"], pipe_obs["device"], pipe_obs["scalers"], pipe_obs["cfg"]
    test_set, kf_cols = pipe_obs["test_set"], pipe_obs["kf_cols"]
    rad_idx = [kf_cols.index(c) for c in ("GHI", "DHI", "BNI") if c in kf_cols]
    temp_idx = [kf_cols.index("DBT")] if "DBT" in kf_cols else []
    xf_mean = scalers["x_fut"].mean_.reshape(-1)
    xf_std = scalers["x_fut"].std_.reshape(-1)

    regimes = [
        ("clean",         0.00, 0.0, 0.0),
        ("AR1_5pct_1C",   0.05, 1.0, 0.8),
        ("AR1_10pct_2C",  0.10, 2.0, 0.8),
        ("AR1_15pct_3C",  0.15, 3.0, 0.8),
        ("IID_10pct_2C",  0.10, 2.0, 0.0),
    ]
    noise_seeds = [101, 102, 103]

    def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
        eps = rng.standard_normal(n)
        if phi <= 0.0:
            return eps
        z = np.empty(n, dtype=np.float64)
        sc = np.sqrt(1.0 - phi ** 2)
        z[0] = eps[0]
        for t in range(1, n):
            z[t] = phi * z[t - 1] + sc * eps[t]
        return z

    base_samples = [test_set[i] for i in range(len(test_set))]
    perturbed_xf: Dict[Tuple[str, int], List[torch.Tensor]] = {}
    for rname, rad_sig, temp_sig, phi in regimes:
        for nseed in ([101] if rname == "clean" else noise_seeds):
            rng = np.random.default_rng(nseed * 1009 + int(rad_sig * 1000) + int(phi * 100))
            xf_list = []
            for samp in base_samples:
                xf_s = samp[2].numpy().astype(np.float64).copy()
                if rad_sig > 0.0 or temp_sig > 0.0:
                    xf_raw = xf_s * xf_std[None, :] + xf_mean[None, :]
                    if rad_sig > 0.0 and rad_idx:
                        zr = _ar1(rng, T_STEPS, phi)
                        for ci in rad_idx:
                            xf_raw[:, ci] = np.maximum(0.0, xf_raw[:, ci] * (1.0 + rad_sig * zr))
                    if temp_sig > 0.0 and temp_idx:
                        zt = _ar1(rng, T_STEPS, phi)
                        for ci in temp_idx:
                            xf_raw[:, ci] = xf_raw[:, ci] + temp_sig * zt
                    xf_s = (xf_raw - xf_mean[None, :]) / xf_std[None, :]
                xf_list.append(torch.from_numpy(xf_s.astype(np.float32)))
            perturbed_xf[(rname, nseed)] = xf_list

    eval_fams = ["stage1_mse", "hard_kkt_raw", "hard_pear_norm", "damped_hard_kkt_g0.001", "sparse_soft_tp0.10_tn0.005"]
    # Store per-(fam, rname, model_seed, noise_seed, date) outcomes to compute common-success sensitivity
    all_failures: List[Dict[str, Any]] = []
    per_entry_reg: Dict[Tuple[str, str, int, int, str], float] = {}
    results: Dict[str, Any] = {
        "ar1_phi": 0.8,
        "regimes": [{"name": r[0], "rad_sigma": r[1], "temp_sigma_C": r[2], "ar1_phi": r[3]} for r in regimes],
        "noise_seeds": noise_seeds,
        "methods": {},
        "failure_logs": all_failures,
    }

    for fam in eval_fams:
        smap = obs_ckpts.get(fam, {})
        if not smap:
            continue
        results["methods"][fam] = {}
        for rname, _, _, _ in regimes:
            ns_list = [101] if rname == "clean" else noise_seeds
            seed_means, em_totals = [], []
            n_opt_tot = n_all_tot = 0
            for sd, ckpt in sorted(smap.items()):
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model_state"], strict=True)
                model.eval()
                ns_means = []
                for nseed in ns_list:
                    xf_list = perturbed_xf[(rname, nseed)]
                    regs = []
                    em_sum = 0.0
                    with torch.no_grad():
                        for i, samp in enumerate(base_samples):
                            mod_samp = (samp[0], samp[1], xf_list[i]) + samp[3:]
                            day0, xi_hat, _, _ = forward_model_sample_v4(model, mod_samp, scalers, cfg, device)
                            sqp = cache.get_qp(day0)
                            ora = cache.oracle[day0]
                            res = solve_pred_and_soft_fast_v5(
                                sqp, xi_hat.detach().cpu().numpy().astype(np.float64), ora["xi_true"], ora["F_perf"],
                                need_pred_duals=False,
                            )
                            n_all_tot += 1
                            if res["valid"]:
                                n_opt_tot += 1
                                rv = float(res["regret"])
                                regs.append(rv)
                                per_entry_reg[(fam, rname, sd, nseed, day0)] = rv
                                sx_s = sqp.split_x(res["x_soft"])
                                em_sum += float(DT_H * np.sum(np.maximum(sx_s["p_em"], 0.0)))
                            else:
                                stage = "pred" if res["attempted_recourse"] == 0 else "recourse"
                                all_failures.append({
                                    "method": fam,
                                    "regime": rname,
                                    "model_seed": int(sd),
                                    "noise_seed": int(nseed),
                                    "date": str(day0),
                                    "stage": stage,
                                    "gurobi_status": str(res["reason"]),
                                })
                    ns_means.append(float(np.mean(regs)) if regs else float("nan"))
                    em_totals.append(em_sum)
                seed_means.append(float(np.nanmean(ns_means)))

            results["methods"][fam][rname] = {
                "regret_mean": float(np.mean(seed_means)),
                "regret_sd_across_model_seeds": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
                "per_model_seed_mean": {str(sd): v for sd, v in zip(sorted(smap.keys()), seed_means)},
                "n_optimal": int(n_opt_tot),
                "n_total": int(n_all_tot),
                "raw_feasibility_rate": float(n_opt_tot / max(n_all_tot, 1)),
                "em_kwh_total_mean": float(np.mean(em_totals)),
            }
            print(f"  [NOISE] {fam:<26} | {rname:<13} | reg={results['methods'][fam][rname]['regret_mean']:6.2f} | feas={n_opt_tot}/{n_all_tot}")

    # Common-success subset sensitivity per regime
    common_sens: Dict[str, Any] = {}
    present_fams = [f for f in eval_fams if f in obs_ckpts and obs_ckpts[f]]
    for rname, _, _, _ in regimes:
        ns_list = [101] if rname == "clean" else noise_seeds
        common_keys = set()
        for idx_f, fam in enumerate(present_fams):
            f_keys = {(sd, ns, d) for (ff, rr, sd, ns, d) in per_entry_reg if ff == fam and rr == rname}
            common_keys = f_keys if idx_f == 0 else (common_keys & f_keys)
        if common_keys:
            common_sens[rname] = {
                "n_common_tuples": len(common_keys),
                "means": {
                    fam: float(np.mean([per_entry_reg[(fam, rname, sd, ns, d)] for (sd, ns, d) in common_keys]))
                    for fam in present_fams
                },
            }
    results["common_success_sensitivity"] = common_sens
    results["n_total_failures"] = len(all_failures)
    results["wall_sec"] = float(time.perf_counter() - t0)
    return results


# ==============================================================================
# Build docs/ROUND4_V5_SUMMARY.md (5 GO/NO-GO Questions)
# ==============================================================================

def write_go_nogo_summary_md(
    lag_json: Dict[str, Any],
    obs_json: Dict[str, Any],
    strat_json: Dict[str, Any],
    serial_json: Dict[str, Any],
    ts_json: Optional[Dict[str, Any]],
    audit_json: Optional[Dict[str, Any]],
    pilot_json: Optional[Dict[str, Any]],
    ext_json: Optional[Dict[str, Any]],
    step0_json: Optional[Dict[str, Any]],
) -> None:
    def _fmt(v, fmt=".2f"):
        return "n/a" if v is None else format(float(v), fmt)

    lines: List[str] = [
        "# Paper 2 (`NC-SASP`) Round 4 Clean Re-Run Summary (`v5`, Route A)",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S %z')}  ",
        "**Locked Recipe:** `total_loss = (reg_loss / 100.0) + 0.1 * mse_net`, `AdamW(lr=3e-4, wd=1e-5)`, `15 epochs`, best checkpoint by 2021 val regret mean, `top_k=8`, non-finite grad skip (no zero-fill). Zero squared-loss runs included.",
        "",
    ]
    if step0_json:
        lines += [
            f"- **Step 0.1 Equivalence (`probe_v4_a2` vs `v5`):** `equivalence_all_passed = {step0_json.get('equivalence_all_passed')}` (dataset max diff = `{step0_json.get('dataset_tensor_max_abs_diff_v3_vs_v4')}`).",
        ]
    if audit_json:
        lines += [f"- **Step 4.1 Audit Unit Tests (`T1–T6`):** `all_passed = {audit_json.get('all_passed')}`."]
    if ts_json:
        bma = ts_json.get("diffs", {}).get("B_minus_A", {})
        cma = ts_json.get("diffs", {}).get("C_minus_A", {})
        lines += [f"- **Step 0.3 Timestamp Shift Diagnostic:** Tariff/shed shift (B−A) `Δem_2022 = {_fmt(bma.get('delta_em_total_2022_kwh'), '+.4f')} kWh` (`Δobj_2022 = {_fmt(bma.get('delta_obj_mean_2022'), '+.2f')} EUR`); full stream shift (C−A) `Δem_2022 = {_fmt(cma.get('delta_em_total_2022_kwh'), '+.4f')} kWh` (`Δobj_2022 = {_fmt(cma.get('delta_obj_mean_2022'), '+.2f')} EUR`)."]
    lines.append("")

    # Table 1: Protocol I chrono_lag ALL methods (pure linear objective)
    lines += [
        "## 1. Objective-Purity Check (`chrono_lag`, Pure Linear Objective)",
        "",
        "| Method | n | Origins | Test Mean ± SD | Normal-353 | Extreme-12 | CPeak-37 | Tail_ps | MSE_net | EV Raw-ISO |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    lag_fs = lag_json.get("family_summaries", {})
    for fam in [
        "stage1_mse", "mse_only_p15", "hard_kkt_raw", "hard_pear_raw", "hard_pear_norm",
        "damped_hard_kkt_g0.001", "dense_soft_tp0.10_tn0.05_p0.05",
        "soft_p0.00_tn0.05", "soft_p0.05_tn0.005",
        "sparse_soft_tp0.10_tn0.005", "sparse_gated_tp0.10_tn0.005",
        "sparse_fixed_eta", "sparse_random_nb",
    ]:
        if fam not in lag_fs:
            continue
        f = lag_fs[fam]
        lines.append(
            f"| `{fam}` | {f['n_seeds']} | {','.join(f.get('origins', []))} | "
            f"{_fmt(f['test_regret_mean']['mean'])} ± {_fmt(f['test_regret_mean']['sd'])} | "
            f"{_fmt(f['test_normal_mean']['mean'])} | {_fmt(f['test_extreme_mean']['mean'], '.1f')} | "
            f"{_fmt(f['test_common_high_netload_10pct']['mean'], '.1f')} | "
            f"{_fmt(f['test_top10_per_seed']['mean'], '.1f')} | "
            f"{_fmt(f['test_mse_net']['mean'], '.4f')} | {'PASS' if f['all_ev_raw_iso_audit_passed'] else 'FAIL'} |"
        )
    lines += ["", "### Paired Primary & Key Contrasts (`chrono_lag`, `B=5000, seed=2026`)", "",
              "| Contrast (A − B) | Role | n | Mean Δ | Tail_ps Δ | Month 95% CI (Mean) | Month 95% CI (Tail_ps) | w/o s42 Δ | Holm Month p |",
              "| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |"]
    for pk, pt in lag_json.get("paired_tests", {}).items():
        mci = pt["month_boot_95ci_mean"]
        tci = pt["month_boot_95ci_tail_ps"]
        ws42 = pt["without_seed42"]["mean_diff"] if pt.get("without_seed42") else None
        hp = pt.get("holm_monthly_p", pt.get("wilcoxon_monthly_p"))
        lines.append(
            f"| `{pk}` | {pt['contrast_role']} | {pt['n_seeds_paired']} | "
            f"{_fmt(pt['mean_diff'], '+.2f')} | {_fmt(pt['tail_ps_diff'], '+.2f')} | "
            f"[{_fmt(mci[0], '+.2f')}, {_fmt(mci[1], '+.2f')}] | "
            f"[{_fmt(tci[0], '+.2f')}, {_fmt(tci[1], '+.2f')}] | "
            f"{_fmt(ws42, '+.2f')} | {_fmt(hp, '.4f')} |"
        )
    lines.append("")

    # Table 2: 2x2 factorial
    lines += ["## 2. 2×2 Causal Pruning Check (`p0 × tau_neg`, `tau_pos=0.10`, `s42–44`)", ""]
    f2x2 = lag_json.get("factorial_2x2_p0_x_tau_neg")
    if f2x2:
        lines += ["| Cell (`p0`, `tau_neg`) | Mean ± SD | Normal | Extreme | Tail_ps | Wall (min) | `|C|` | Pilot Brier | Pilot AUROC |",
                  "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for ck, c in f2x2["cells"].items():
            lines.append(
                f"| `{ck}` | {_fmt(c['regret_mean'])} ± {_fmt(c['regret_sd'])} | {_fmt(c['normal_mean'])} | "
                f"{_fmt(c['extreme_mean'], '.1f')} | {_fmt(c['tail_ps_mean'], '.1f')} | "
                f"{_fmt(c['train_wall_min_mean'], '.1f')} | {_fmt(c['train_ncand_mean'], '.1f')} | "
                f"{_fmt(c['pilot_brier_vs_pear'], '.4f')} | {_fmt(c['pilot_auroc_vs_pear'], '.4f')} |"
            )
        em_ = f2x2["effects_test_regret_mean"]
        lines += [
            "",
            f"- **Main effect `p0` (`0.05 − 0.00`):** `{em_['main_effect_p0_0.05_minus_0.00']['mean']:+.2f} EUR`",
            f"- **Main effect `tau_neg` (`0.05 − 0.005`):** `{em_['main_effect_tau_neg_0.05_minus_0.005']['mean']:+.2f} EUR`",
            f"- **Interaction (`p0 × tau_neg`):** `{em_['interaction_p0_x_tau_neg']['mean']:+.2f} EUR`",
            "",
        ]
    else:
        lines += ["_Missing cells for 2×2 summary._", ""]

    # Table 3: Serial timing
    lines += ["## 3. Clean Serial Timing (`MaxParallel=1, GUROBI_THREADS=4`, `chrono_lag` s42)", "",
              "| Run | Wall (min) | Gurobi Pred (s) | Gurobi Rec (s) | LinAlg Bwd (s) | PyTorch (s) | Warm (s / QPs) | RSS (MiB / GiB) | VRAM (MiB) |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |"]
    for nm, sj in sorted(serial_json.get("runs", {}).items()):
        tb = sj.get("timing_breakdown", {}) or {}
        sa = sj.get("solve_accounting", {}) or {}
        mem = sj.get("memory", {}) or {}
        lines.append(
            f"| `{nm}` | {_fmt(tb.get('total_wall_min'), '.2f')} | {_fmt(tb.get('gurobi_pred_sec'), '.1f')} | "
            f"{_fmt(tb.get('gurobi_recourse_sec'), '.1f')} | {_fmt(tb.get('linalg_backward_sec'), '.1f')} | "
            f"{_fmt(tb.get('pytorch_step_sec'), '.1f')} | {_fmt(tb.get('warm_cache_sec'), '.1f')} / {sa.get('warm_cache_qp_solves', 'n/a')} | "
            f"{_fmt(mem.get('cpu_peak_rss_mib'), '.0f')} / {_fmt(mem.get('cpu_peak_rss_gib'), '.2f')} | "
            f"{_fmt(mem.get('gpu_peak_vram_mib'), '.1f')} |"
        )
    lines.append("")

    # Table 4: Protocol II & III quick snapshots
    lines += ["## 4. `chrono_obs` & `stratified` Snapshots (Pure Linear Objective)", ""]
    for label, ej in [("chrono_obs", obs_json), ("stratified", strat_json)]:
        lines += [f"### {label}", "", "| Method | n | Test Mean ± SD | Normal | Extreme | Tail_ps |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
        for fam, f in ej.get("family_summaries", {}).items():
            lines.append(
                f"| `{fam}` | {f['n_seeds']} | {_fmt(f['test_regret_mean']['mean'])} ± {_fmt(f['test_regret_mean']['sd'])} | "
                f"{_fmt(f['test_normal_mean']['mean'])} | {_fmt(f['test_extreme_mean']['mean'], '.1f')} | "
                f"{_fmt(f['test_top10_per_seed']['mean'], '.1f')} |"
            )
        lines.append("")

    # Section 5: External solvers placeholder / summary
    lines += ["## 5. External Differentiable QP Probe (`OptNet/qpth`, `dQP`, `dXPP`)", ""]
    if ext_json:
        lines.append(f"- Loaded `external_diffqp_probe_v5.json` (`created_at={ext_json.get('created_at')}`). See JSON for per-day `(n, p, m)`, status, timing, memory, and API gap analysis.")
    else:
        lines.append("- Pending/separate local isolated-env run (`results/stage2_v5/external_diffqp_probe_v5.json`).")
    lines += [
        "",
        "## 6. GO / NO-GO Decision Gate (Stop Here — Awaiting Review)",
        "",
        "1. **Objective-purity ranking (`chrono_lag`):** Inspect Section 1 above (no squared-loss mixing; `n=5` primary linear models).",
        "2. **2×2 causal pruning (`p0 × tau_neg`):** Inspect Section 2 main effects and interaction.",
        "3. **M2 & baseline checks:** Compare `sparse_gated` vs `sparse_fixed_eta` & `sparse_random_nb`, `hard_pear_norm` vs `hard_pear_raw`, and DFL vs `mse_only_p15` in Section 1.",
        "4. **Scalability / external solvers:** Combine Section 3 serial timing with `external_diffqp_probe_v5.json`.",
        "5. **Next-step choice (`Route A-Close` / `Route B-Upgrade` / `Route C-Reframe`):** Confirm after reviewing all 5 metrics above. Manuscript NOT modified yet.",
        "",
    ]
    SUMMARY_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    z_chk = verify_zero_opfc_imports()
    assert z_chk["zero_opfc_import_passed"], f"26_op-fc import leak detected: {z_chk}"
    t_all = time.perf_counter()
    STAGE2_V5_ROOT.mkdir(parents=True, exist_ok=True)

    # Check Step 0.1 equivalence verdict strictly
    step0_path = STAGE2_V5_ROOT / "step0_equivalence_check_v5.json"
    step0_json = json.loads(step0_path.read_text(encoding="utf-8")) if step0_path.exists() else None
    allow_a2_reuse = bool(step0_json and step0_json.get("equivalence_all_passed", False))
    print(f"[EVAL V5] Step 0.1 equivalence_all_passed={allow_a2_reuse} -> probe_v4_a2 read-only reuse={allow_a2_reuse}")

    # Load independent raw-ISO EV calendar via stdlib CSV parser
    raw_ev_by_date = load_raw_ev_calendar_stdlib(ROOT / "data_v3" / "ev_calendar_v3.csv")

    # Shared 729-day read-only Oracle cache
    pipe_lag = build_pipeline_v4("chrono", get_scaler_dir("chrono_lag"), causal_lag_weather=True, load_scalers_if_exists=True, save_scalers=False)
    extreme_26 = identify_extreme_26_days(pipe_lag["ts_all"], pipe_lag["model_cfg"])
    target_days = sorted(d.isoformat() for d in pipe_lag["ts_all"].index.normalize().unique().date if d.isoformat() >= "2021-01-02")
    cache = MicrogridOracleCacheV5(
        model_cfg=pipe_lag["model_cfg"],
        ts_all=pipe_lag["ts_all"],
        ev_all=pipe_lag["ev_all"],
        cache_dir=PROBE_V4_ROOT / "cache",
        eps_ev_veh=1e-4,
        keep_zero_shed_vars=False,
    )
    cache.preload_all(target_days)
    cache.load_or_build_oracle(target_days)

    manifest_rows: List[Dict[str, Any]] = []
    npz_arrays: Dict[str, np.ndarray] = {}
    obs_ckpts_for_noise: Dict[str, Dict[int, Path]] = {}
    eval_outputs: Dict[str, Dict[str, Any]] = {}

    proto_specs = [
        ("chrono_lag", True,  [42, 43, 44, 45, 46], "eval_chrono_lag_v5.json"),
        ("chrono_obs", False, [42, 43, 44],          "eval_chrono_obs_v5.json"),
        ("stratified", False, [42, 43, 44],          "eval_stratified_v5.json"),
    ]

    for proto, is_lag, seeds_all, out_fname in proto_specs:
        print(f"\n================ STEP 4.4: EVALUATING {proto.upper()} ================")
        proto_mode, _ = parse_protocol(proto)
        pipe = build_pipeline_v4(proto_mode, get_scaler_dir(proto), causal_lag_weather=is_lag, load_scalers_if_exists=True, save_scalers=False)
        model, device, scalers, cfg = pipe["model"], pipe["device"], pipe["scalers"], pipe["cfg"]
        val_set, test_set = pipe["val_set"], pipe["test_set"]
        test_day_ids = [str(test_set[i][0]) for i in range(len(test_set))]
        common_peak_list = compute_common_high_netload_subset(test_day_ids, cache, frac=0.10)
        common_peak_set = set(common_peak_list)
        common_peak_mask = np.array([d in common_peak_set for d in test_day_ids], dtype=bool)
        npz_arrays[f"{proto}__day_ids"] = np.asarray(test_day_ids, dtype="U10")

        fam_defs: List[Tuple[str, List[int]]] = [
            ("stage1_mse", seeds_all),
            ("hard_kkt_raw", seeds_all),
            ("hard_pear_norm", seeds_all),
            ("damped_hard_kkt_g0.001", seeds_all),
            ("sparse_soft_tp0.10_tn0.005", seeds_all),
        ]
        if proto == "chrono_lag":
            fam_defs.extend([
                ("mse_only_p15", [42, 43, 44, 45, 46]),
                ("hard_pear_raw", [42, 43, 44]),
                ("dense_soft_tp0.10_tn0.05_p0.05", [42, 43, 44]),
                ("soft_p0.00_tn0.05", [42, 43, 44]),
                ("soft_p0.05_tn0.005", [42, 43, 44]),
                ("sparse_gated_tp0.10_tn0.005", [42, 43, 44, 45, 46]),
                ("sparse_fixed_eta", [42, 43, 44]),
                ("sparse_random_nb", [42, 43, 44]),
            ])

        eval_by_fam: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for fam, s_list in fam_defs:
            eval_by_fam[fam] = {}
            for sd in s_list:
                if fam == "stage1_mse":
                    try:
                        ckpt = resolve_stage1_ckpt(proto, sd)
                    except FileNotFoundError:
                        continue
                    tmeta = {
                        "protocol": proto, "method": fam, "seed": int(sd),
                        "origin": "stage1_mse_pretrained", "source_dir": str(ckpt.parent),
                        "best_pt_sha256": sha256_file(ckpt), "stage1_sha256": sha256_file(ckpt),
                        "loss_formula": "stage1_mse_net", "train_skips": 0, "wall_min": 0.0, "best_epoch": 0,
                    }
                else:
                    rdir, origin = resolve_clean_linear_run_dir(proto, f"{fam}_s{sd}", allow_a2_reuse=allow_a2_reuse)
                    if rdir is None or origin is None:
                        print(f"  [SKIP MISSING] {proto}/{fam}_s{sd}")
                        continue
                    ckpt = rdir / "best.pt"
                    tmeta = load_run_provenance(rdir, origin, proto, fam, sd)

                if proto == "chrono_obs":
                    obs_ckpts_for_noise.setdefault(fam, {})[sd] = ckpt

                ev = eval_checkpoint_v5(
                    model, ckpt, val_set, test_set, scalers, cfg, device, cache,
                    raw_ev_by_date, extreme_26, common_peak_set, collect_phys=(proto == "chrono_lag"),
                )
                ev["train"] = tmeta
                eval_by_fam[fam][sd] = ev
                manifest_rows.append(tmeta)
                t = ev["test"]
                print(
                    f"  [{proto:<10}] {fam:<30} s{sd} ({tmeta['origin'][:14]:<14}) | "
                    f"Val={ev['val']['regret_mean']:6.2f} | Test={t['regret_mean']:6.2f} "
                    f"(N={t['regret_normal_mean']:6.2f}, E={t['regret_extreme_mean']:6.1f}, "
                    f"CP={t['common_high_netload_10pct_mean']:6.1f}, Top10={t['regret_top10_mean']:6.1f}) | EV={t['ev_raw_iso_audit']['passed']}"
                )

            if eval_by_fam[fam]:
                s_sorted = sorted(eval_by_fam[fam].keys())
                npz_arrays[f"{proto}__{fam}"] = np.stack([np.asarray(eval_by_fam[fam][s]["_daily_regrets"], dtype=np.float64) for s in s_sorted], axis=0)
                npz_arrays[f"{proto}__{fam}__seeds"] = np.asarray(s_sorted, dtype=np.int64)

        fam_summaries = {fam: aggregate_family_v5(smap) for fam, smap in eval_by_fam.items() if smap}

        # Separate locked primary contrasts vs exploratory contrasts
        primary_pairs = [
            ("sparse_soft_tp0.10_tn0.005", "hard_kkt_raw"),
            ("sparse_soft_tp0.10_tn0.005", "hard_pear_norm"),
            ("sparse_soft_tp0.10_tn0.005", "damped_hard_kkt_g0.001"),
            ("hard_pear_norm", "hard_kkt_raw"),
        ]
        exploratory_pairs: List[Tuple[str, str]] = [
            ("hard_kkt_raw", "stage1_mse"),
            ("sparse_soft_tp0.10_tn0.005", "stage1_mse"),
        ]
        if proto == "chrono_lag":
            primary_pairs.extend([
                ("sparse_soft_tp0.10_tn0.005", "dense_soft_tp0.10_tn0.05_p0.05"),
                ("sparse_gated_tp0.10_tn0.005", "sparse_soft_tp0.10_tn0.005"),
            ])
            exploratory_pairs.extend([
                ("sparse_gated_tp0.10_tn0.005", "sparse_fixed_eta"),
                ("sparse_gated_tp0.10_tn0.005", "sparse_random_nb"),
                ("hard_pear_norm", "hard_pear_raw"),
                ("sparse_soft_tp0.10_tn0.005", "mse_only_p15"),
                ("hard_kkt_raw", "mse_only_p15"),
                ("hard_pear_norm", "mse_only_p15"),
                ("sparse_gated_tp0.10_tn0.005", "hard_kkt_raw"),
                ("sparse_gated_tp0.10_tn0.005", "hard_pear_norm"),
                ("soft_p0.00_tn0.05", "sparse_soft_tp0.10_tn0.005"),
                ("soft_p0.05_tn0.005", "sparse_soft_tp0.10_tn0.005"),
                ("dense_soft_tp0.10_tn0.05_p0.05", "soft_p0.00_tn0.05"),
                ("dense_soft_tp0.10_tn0.05_p0.05", "soft_p0.05_tn0.005"),
            ])

        paired_tests: Dict[str, Dict[str, Any]] = {}
        primary_keys, expl_keys = [], []
        for role, plist, kbucket in [("primary_locked", primary_pairs, primary_keys), ("exploratory", exploratory_pairs, expl_keys)]:
            for fa, fb in plist:
                if fa in eval_by_fam and fb in eval_by_fam:
                    cs = sorted(set(eval_by_fam[fa].keys()) & set(eval_by_fam[fb].keys()))
                    if cs:
                        a_arrs = [np.asarray(eval_by_fam[fa][s]["_daily_regrets"], dtype=np.float64) for s in cs]
                        b_arrs = [np.asarray(eval_by_fam[fb][s]["_daily_regrets"], dtype=np.float64) for s in cs]
                        pk = f"{fa}_vs_{fb}"
                        paired_tests[pk] = compute_paired_stats_v5(
                            test_day_ids, cs, a_arrs, b_arrs, fa, fb, common_peak_mask,
                            contrast_role=role, n_boot=5000, seed=2026,
                        )
                        kbucket.append(pk)
        apply_holm_bonferroni(paired_tests, primary_keys)
        apply_holm_bonferroni(paired_tests, expl_keys)

        # Keep complete daily_regrets in JSON runs too (never strip!)
        clean_runs = {
            fam: {
                str(sd): {
                    **{k: v for k, v in ev.items() if not k.startswith("_")},
                    "daily_regrets": ev["_daily_regrets"],
                }
                for sd, ev in smap.items()
            }
            for fam, smap in eval_by_fam.items() if smap
        }
        eval_out: Dict[str, Any] = {
            "protocol": proto,
            "causal_lag_weather": bool(is_lag),
            "locked_loss_formula": "total_loss = (reg_loss / 100.0) + 0.1 * mse_net",
            "allow_probe_v4_a2_reuse": allow_a2_reuse,
            "n_train_days": len(pipe["train_days"]),
            "n_val_days": len(pipe["val_days"]),
            "n_test_days": len(test_day_ids),
            "test_day_ids": test_day_ids,
            "extreme_test_dates": sorted(d for d in test_day_ids if d in extreme_26),
            "common_high_netload_10pct_dates": common_peak_list,
            "family_summaries": fam_summaries,
            "paired_tests": paired_tests,
            "primary_locked_contrast_keys": primary_keys,
            "exploratory_contrast_keys": expl_keys,
            "runs": clean_runs,
        }
        if proto == "chrono_lag":
            eval_out["physical_decompositions_by_subset"] = summarize_subset_decompositions(eval_by_fam, extreme_26, common_peak_set)
            eval_out["factorial_2x2_p0_x_tau_neg"] = compute_factorial_2x2_summary(eval_by_fam, STAGE2_V5_ROOT / "pilot_a_v5.json")

        dump_json_strict(STAGE2_V5_ROOT / out_fname, eval_out)
        eval_outputs[proto] = eval_out
        print(f"[SAVED] {STAGE2_V5_ROOT / out_fname}")

    # Save complete daily_seed_matrix_v5.npz
    npz_path = STAGE2_V5_ROOT / "daily_seed_matrix_v5.npz"
    np.savez_compressed(npz_path, **npz_arrays)
    print(f"[SAVED] {npz_path} ({len(npz_arrays)} arrays)")

    # Weather noise AR(1)=0.8
    pipe_obs = build_pipeline_v4("chrono", get_scaler_dir("chrono_obs"), causal_lag_weather=False, load_scalers_if_exists=True, save_scalers=False)
    noise_json = run_weather_noise_v5(pipe_obs, cache, obs_ckpts_for_noise)
    dump_json_strict(STAGE2_V5_ROOT / "weather_noise_v5.json", noise_json)
    print(f"[SAVED] {STAGE2_V5_ROOT / 'weather_noise_v5.json'}")

    # Serial timing JSON
    serial_runs: Dict[str, Any] = {}
    st_dir = STAGE2_V5_ROOT / "serial_timing_v5"
    if st_dir.exists():
        for d in sorted(st_dir.iterdir()):
            sp = d / "summary.json"
            if d.is_dir() and sp.exists():
                serial_runs[d.name] = json.loads(sp.read_text(encoding="utf-8"))
    serial_json = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "MaxParallel=1, GUROBI_THREADS=4, chrono_lag seed 42, cold-start --no-warm-cache",
        "n_runs": len(serial_runs),
        "runs": serial_runs,
    }
    dump_json_strict(STAGE2_V5_ROOT / "serial_timing_v5.json", serial_json)
    print(f"[SAVED] {STAGE2_V5_ROOT / 'serial_timing_v5.json'}")

    # Manifest JSON
    input_files = {
        "prepared_v3.parquet": ROOT / "data_v3" / "prepared_v3.parquet",
        "sim_timeseries_v3.csv": ROOT / "data_v3" / "sim_timeseries_v3.csv",
        "ev_calendar_v3.csv": ROOT / "data_v3" / "ev_calendar_v3.csv",
        "oracle_cache_v4_dered.pkl": PROBE_V4_ROOT / "cache" / "oracle_cache_v4_dered.pkl",
        "model_v4.yaml": ROOT / "configs" / "model_v4.yaml",
    }
    manifest = {
        "version": "v5_route_a_clean_rerun",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "zero_opfc_import_verification": verify_zero_opfc_imports(),
        "zero_opfc_import_passed": bool(verify_zero_opfc_imports()["zero_opfc_import_passed"]),
        "locked_loss_formula": "total_loss = (reg_loss / 100.0) + 0.1 * mse_net",
        "allow_probe_v4_a2_reuse": allow_a2_reuse,
        "c_em_voll_eur_kwh": float(C_EM_VOLL_EUR_KWH),
        "eps_em_quad": float(EPS_EM_QUAD),
        "env": collect_env_meta_v5(),
        "input_sha256": {k: sha256_file(p) for k, p in input_files.items() if p.exists()},
        "n_runs_evaluated": len(manifest_rows),
        "runs": manifest_rows,
        "eval_total_wall_sec": float(time.perf_counter() - t_all),
    }
    dump_json_strict(STAGE2_V5_ROOT / "manifest_v5.json", manifest)
    print(f"[SAVED] {STAGE2_V5_ROOT / 'manifest_v5.json'}")

    # Generate docs/ROUND4_V5_SUMMARY.md
    def _opt_load(p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    write_go_nogo_summary_md(
        eval_outputs["chrono_lag"],
        eval_outputs["chrono_obs"],
        eval_outputs["stratified"],
        serial_json,
        _opt_load(STAGE2_V5_ROOT / "timestamp_alignment_sensitivity_v5.json"),
        _opt_load(STAGE2_V5_ROOT / "audit_unit_tests_v5.json"),
        _opt_load(STAGE2_V5_ROOT / "pilot_a_v5.json"),
        _opt_load(STAGE2_V5_ROOT / "external_diffqp_probe_v5.json"),
        step0_json,
    )
    print(f"[SAVED] {SUMMARY_MD_PATH}")
    print(f"\n[EVAL STAGE-2 V5 COMPLETE] ({manifest['eval_total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
