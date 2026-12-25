# -*- coding: utf-8 -*-
"""
P0-5 Upgraded Deterministic Zero-Leakage Feasibility Projection (v3).

Upgrades over v2:
  1. DualReductions=0 disambiguation: whenever the initial predicted-QP solve
     returns non-OPTIMAL (e.g. Status 4 INF_OR_UNBD), automatically re-solves
     with DualReductions=0 to separate true primal infeasibility (Status 3)
     from unbounded/numerical failure, logging both codes.
  2. Three-way MSE + physical kW RMSE reporting:
       - mse_net         : standardized network output BEFORE nonneg/cap (passed in)
       - mse_pre_repair  : standardized MSE of xi_raw entering QP (after nonneg/cap)
       - mse_post_repair : standardized MSE of xi_used after bisection repair
                           (asserted equal to mse_pre_repair within 1e-12 when scale=1)
       - rmse_load_kw_pre / rmse_pv_kw_pre / rmse_load_kw_post / rmse_pv_kw_post
  3. Deployment latency instrumentation: records initial pred_solve_ms and
     total_deploy_ms (including bisection retries) for P0-5 quantile reporting.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from qp_microgrid_v3 import (
    SparseQPV3,
    solve_sparse_qp_gurobi_v3,
)


def compute_std_mse_and_rmse(
    xi_pred: np.ndarray,
    xi_true: np.ndarray,
    y_mean: Optional[np.ndarray] = None,
    y_std: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    T = xi_pred.size // 2
    L_p, PV_p = xi_pred[:T], xi_pred[T:]
    L_t, PV_t = xi_true[:T], xi_true[T:]
    out = {
        "rmse_load_kw": float(np.sqrt(np.mean((L_p - L_t) ** 2))),
        "rmse_pv_kw": float(np.sqrt(np.mean((PV_p - PV_t) ** 2))),
        "rmse_combined_kw": float(np.sqrt(np.mean((xi_pred - xi_true) ** 2))),
    }
    if y_mean is not None and y_std is not None:
        yp = np.stack([L_p, PV_p], axis=-1)
        yt = np.stack([L_t, PV_t], axis=-1)
        yp_s = (yp - y_mean) / np.maximum(y_std, 1e-12)
        yt_s = (yt - y_mean) / np.maximum(y_std, 1e-12)
        out["mse_std"] = float(np.mean((yp_s - yt_s) ** 2))
    return out


def feasible_load_projection_v3(
    sqp: SparseQPV3,
    xi_hat: np.ndarray,
    n_bisect: int = 18,
    a_lo: float = 0.0,
    need_duals: bool = False,
) -> Dict[str, Any]:
    """Deterministic zero-leakage feasibility projection with DualReductions=0 disambiguation."""
    t_start = time.perf_counter()
    xi_raw = np.asarray(xi_hat, dtype=np.float64).reshape(-1)
    bp, hp = sqp.rhs(xi_raw)

    t_p0 = time.perf_counter()
    sp_raw = solve_sparse_qp_gurobi_v3(
        sqp.P_sp, sqp.q, sqp.A_sp, bp, sqp.G_sp, hp,
        need_duals=need_duals, dual_reductions_retry=True,
    )
    pred_initial_ms = (time.perf_counter() - t_p0) * 1000.0

    if sp_raw["status"] == "optimal":
        return {
            "valid": True,
            "raw_feasible": True,
            "repaired": False,
            "raw_status": int(sp_raw.get("initial_status", 2)),
            "raw_status_disambiguated": int(sp_raw.get("disambiguated_status", 2)),
            "scale": 1.0,
            "xi_used": xi_raw,
            "sol_pred": sp_raw,
            "n_extra_solves": 0,
            "pred_initial_ms": pred_initial_ms,
            "pred_total_ms": (time.perf_counter() - t_start) * 1000.0,
        }

    raw_status = int(sp_raw.get("gurobi_status", -1))
    raw_status_disamb = int(sp_raw.get("disambiguated_status", raw_status))
    T = xi_raw.size // 2
    lo = float(a_lo)
    hi = 1.0
    best_a = None
    best_sp = None
    best_xi = None

    xi_lo = xi_raw.copy()
    xi_lo[:T] *= lo
    bp_lo, hp_lo = sqp.rhs(xi_lo)
    sp_lo = solve_sparse_qp_gurobi_v3(
        sqp.P_sp, sqp.q, sqp.A_sp, bp_lo, sqp.G_sp, hp_lo, need_duals=False,
    )
    if sp_lo["status"] == "optimal":
        best_a = lo
        best_sp = sp_lo
        best_xi = xi_lo

    n_extra = 1
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo + hi)
        xi_try = xi_raw.copy()
        xi_try[:T] *= mid
        bp_m, hp_m = sqp.rhs(xi_try)
        sp_m = solve_sparse_qp_gurobi_v3(
            sqp.P_sp, sqp.q, sqp.A_sp, bp_m, sqp.G_sp, hp_m, need_duals=False,
        )
        n_extra += 1
        if sp_m["status"] == "optimal":
            lo = mid
            best_a = mid
            best_sp = sp_m
            best_xi = xi_try
        else:
            hi = mid

    if best_sp is None or best_xi is None or best_a is None:
        return {
            "valid": False,
            "raw_feasible": False,
            "repaired": False,
            "raw_status": raw_status,
            "raw_status_disambiguated": raw_status_disamb,
            "scale": float("nan"),
            "xi_used": xi_raw,
            "sol_pred": sp_raw,
            "n_extra_solves": n_extra,
            "pred_initial_ms": pred_initial_ms,
            "pred_total_ms": (time.perf_counter() - t_start) * 1000.0,
        }

    if need_duals:
        bp_f, hp_f = sqp.rhs(best_xi)
        best_sp = solve_sparse_qp_gurobi_v3(
            sqp.P_sp, sqp.q, sqp.A_sp, bp_f, sqp.G_sp, hp_f, need_duals=True,
        )
        n_extra += 1

    return {
        "valid": True,
        "raw_feasible": False,
        "repaired": True,
        "raw_status": raw_status,
        "raw_status_disambiguated": raw_status_disamb,
        "scale": float(best_a),
        "xi_used": best_xi,
        "sol_pred": best_sp,
        "n_extra_solves": n_extra,
        "pred_initial_ms": pred_initial_ms,
        "pred_total_ms": (time.perf_counter() - t_start) * 1000.0,
    }


def evaluate_day_with_projection_v3(
    sqp: SparseQPV3,
    xi_hat: np.ndarray,
    xi_true: np.ndarray,
    F_perf: float,
    mse_net: Optional[float] = None,
    y_mean: Optional[np.ndarray] = None,
    y_std: Optional[np.ndarray] = None,
    n_bisect: int = 18,
    need_pred_duals: bool = False,
) -> Dict[str, Any]:
    """Full deterministic single-day evaluation with three-way MSE + kW RMSE + status disambiguation."""
    xi_raw = np.asarray(xi_hat, dtype=np.float64).reshape(-1)
    xi_t = np.asarray(xi_true, dtype=np.float64).reshape(-1)

    proj = feasible_load_projection_v3(sqp, xi_raw, n_bisect=n_bisect, need_duals=need_pred_duals)
    if not proj["valid"]:
        return {
            "valid": False,
            "raw_feasible": False,
            "repaired": False,
            "raw_status": proj["raw_status"],
            "raw_status_disambiguated": proj["raw_status_disambiguated"],
            "scale": float("nan"),
            "pred_initial_ms": proj["pred_initial_ms"],
            "pred_total_ms": proj["pred_total_ms"],
            "reason": "projection_failed",
        }

    sp = proj["sol_pred"]
    xi_used = proj["xi_used"]
    if "slack" in sp and sp["slack"] is not None:
        slack_pred = sp["slack"]
    else:
        _, hp_used = sqp.rhs(xi_used)
        slack_pred = np.maximum(hp_used - sqp.G_sp @ sp["x"], 0.0)

    r_hat = sqp.R @ sp["x"]
    q_soft = sqp.q - sqp.RM @ r_hat
    const_soft = 0.5 * float(r_hat @ (sqp.M @ r_hat))

    bt, ht = sqp.rhs(xi_t)
    ss = solve_sparse_qp_gurobi_v3(
        sqp.P_soft_sp, q_soft, sqp.A_sp, bt, sqp.G_sp, ht,
        need_duals=False, dual_reductions_retry=True,
    )
    if ss["status"] != "optimal":
        return {
            "valid": False,
            "raw_feasible": proj["raw_feasible"],
            "repaired": proj["repaired"],
            "raw_status": proj["raw_status"],
            "raw_status_disambiguated": proj["raw_status_disambiguated"],
            "soft_status": int(ss["gurobi_status"]),
            "soft_status_disambiguated": int(ss["disambiguated_status"]),
            "scale": proj["scale"],
            "reason": "soft_failed",
        }

    F_soft = float(ss["obj"]) + const_soft
    regret = max(0.0, F_soft - float(F_perf))

    pre_m = compute_std_mse_and_rmse(xi_raw, xi_t, y_mean=y_mean, y_std=y_std)
    post_m = compute_std_mse_and_rmse(xi_used, xi_t, y_mean=y_mean, y_std=y_std)
    if proj["raw_feasible"] and y_mean is not None and y_std is not None:
        assert abs(post_m["mse_std"] - pre_m["mse_std"]) < 1e-12, "mse_post_repair mismatch on raw-feasible day!"

    out: Dict[str, Any] = {
        "valid": True,
        "raw_feasible": bool(proj["raw_feasible"]),
        "repaired": bool(proj["repaired"]),
        "raw_status": int(proj["raw_status"]),
        "raw_status_disambiguated": int(proj["raw_status_disambiguated"]),
        "scale": float(proj["scale"]),
        "n_extra_solves": int(proj["n_extra_solves"]),
        "pred_initial_ms": float(proj["pred_initial_ms"]),
        "pred_total_ms": float(proj["pred_total_ms"]),
        "regret": float(regret),
        "F_soft": float(F_soft),
        "F_perf": float(F_perf),
        "r_hat": r_hat,
        "x_pred": sp["x"],
        "x_soft": ss["x"],
        "slack_pred": slack_pred,
        "mu_pred": sp.get("mu"),
        "xi_raw": xi_raw,
        "xi_used": xi_used,
        "rmse_load_kw_pre": pre_m["rmse_load_kw"],
        "rmse_pv_kw_pre": pre_m["rmse_pv_kw"],
        "rmse_load_kw_post": post_m["rmse_load_kw"],
        "rmse_pv_kw_post": post_m["rmse_pv_kw"],
    }
    if mse_net is not None:
        out["mse_net"] = float(mse_net)
    if "mse_std" in pre_m:
        out["mse_pre_repair"] = float(pre_m["mse_std"])
        out["mse_post_repair"] = float(post_m["mse_std"])
    return out
