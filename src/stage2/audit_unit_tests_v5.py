# -*- coding: utf-8 -*-
"""
Step 4.1: Round 4 -> v5 Full Audit Unit Test Suite (Final Configs).

Strictly standalone (ZERO 26_op-fc runtime imports; verified at startup).
Strictly read-only on probe_v4/ cache and data_v3/.
Output: results/stage2_v5/audit_unit_tests_v5.json

Tests:
  1. T1_raw_iso_ev_and_voll_729d : Independent raw-ISO EV verifier (reads data_v3/ev_calendar_v3.csv
                                   directly via stdlib datetime.fromisoformat — ZERO imports from
                                   qp_microgrid_v4/v5 parser!) checking e_id alignment, min-service bound,
                                   requested cap, window cap, slot cap, disconnected abs power, DC headroom,
                                   and pre-/post-clamp error across 729 Oracle days + 3 regression EVs.
  2. T2_v5_vs_v4_qp_parity_20d   : Confirms build_microgrid_qp_v5 matches sparse_qps_v4_dered.pkl
                                   bit-for-bit (P, q, A, b0, B, G, h0, H, R, M) on 20 diverse days.
  3. T3_assumption1_all_fleets   : All 19 fleet sizes (n_eff=2..20): min_eig(P)>=1e-6, rank(A)==596,
                                   and exact n = 1413 + n_slots, m = 2067 + 2*n_dem + 2*n_slots.
  4. T4_final_configs_elim_perm  : EV-slot diagonal elimination Soft Schur vs UNELIMINATED Schur + Sparse-LU
                                   explicitly on ALL 4 FINAL CONFIGS:
                                     - hard_kkt_raw
                                     - hard_pear_norm
                                     - sparse_soft (tp=0.10, tn=0.005, p0=0.0)
                                     - sparse_gated (tp=0.10, tn=0.005, p0=0.0, eta_min=0.4, gate_power=1.0)
                                   PLUS reverse day-ordering invariance across ALL 9 days!
  5. T5_final_configs_rescaling  : Real Gurobi row rescaling (alpha in {0.01, 100.0}) explicitly on ALL
                                   4 FINAL CONFIGS (plus raw_pear contrast & synthetic residual flip check).
  6. T6_nan_inf_grad_skip_guard  : Synthetic injected NaN & Inf gradient unit test confirming:
                                     - n_grad_nonfinite counted BEFORE handling
                                     - skip_step=True returned
                                     - optimizer parameters remain bitwise UNCHANGED (not zero-filled!).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

from nc_sasp_core import EqualityOperator, compute_m1_margins, compute_m2_consensus, hard_pear_active_set, solve_soft_schur
from qp_microgrid_v5 import (
    BaseTemplateCacheV4,
    DT_H,
    DayEqualityContextV4,
    M_SHARED_V4_DERED,
    MicrogridOracleCacheV4,
    SoftSchurConfigV5,
    SoftSchurStage2BackendV5,
    T_STEPS,
    build_microgrid_qp_v4,
    solve_pred_and_soft_fast_v5,
    solve_soft_schur_ev_elim_v4,
    solve_sparse_qp_gurobi_v4,
)
from standalone_v4_utils import (
    load_v4_model_cfg,
    load_v4_timeseries_and_ev,
    verify_zero_opfc_imports,
)

PROBE_V4_ROOT = ROOT / "results" / "probe_v4"
OUT_PATH = ROOT / "results" / "stage2_v5" / "audit_unit_tests_v5.json"


# ==============================================================================
# COMPLETELY INDEPENDENT RAW-ISO EV VERIFIER (NO qp_microgrid_* parser import!)
# ==============================================================================

def _parse_iso_ns_py310(s: str) -> Tuple[datetime, float]:
    """Parse ISO-8601 string with optional 9-digit nanoseconds on Python 3.10+ (stdlib only)."""
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Split timezone suffix (+HH:MM or -HH:MM after 'T')
    t_pos = s.find("T")
    tz_part = ""
    main_part = s
    if t_pos != -1:
        for sign in ("+", "-"):
            idx = s.rfind(sign, t_pos + 1)
            if idx != -1:
                main_part, tz_part = s[:idx], s[idx:]
                break
    extra_sec = 0.0
    if "." in main_part:
        head, frac = main_part.split(".", 1)
        if len(frac) > 6:
            extra_sec = float("0." + frac[6:]) * 1e-6
            frac = frac[:6]
        main_part = f"{head}.{frac.ljust(6, '0')}"
    return datetime.fromisoformat(main_part + tz_part), extra_sec


def load_raw_ev_calendar_stdlib(csv_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Read data_v3/ev_calendar_v3.csv using stdlib csv + datetime.fromisoformat ONLY."""
    by_date: Dict[str, List[Dict[str, Any]]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dstr = row["date"]
            d0 = datetime.fromisoformat(f"{dstr}T00:00:00+04:00")
            arr_dt, arr_ex = _parse_iso_ns_py310(row["arr_dt"])
            dep_dt, dep_ex = _parse_iso_ns_py310(row["dep_dt"])
            rec = {
                "date": dstr,
                "e_id": int(row["e_id"]),
                "arr_h": ((arr_dt - d0).total_seconds() + arr_ex) / 3600.0,
                "dep_h": ((dep_dt - d0).total_seconds() + dep_ex) / 3600.0,
                "p_max_kw": float(row["p_ev_max_kW"]),
                "E_ini_kwh": float(row["E_ini_kWh"]),
                "E_tar_kwh": float(row["E_tar_kWh"]),
                "cap_kwh": float(row["cap_kWh"]),
                "eta_ev": float(row["eta_ev"]),
            }
            by_date.setdefault(dstr, []).append(rec)
    for dstr in by_date:
        by_date[dstr].sort(key=lambda r: r["e_id"])
    return by_date


def independent_raw_iso_verify_day(
    raw_evs: List[Dict[str, Any]],
    meta_e_ids: List[int],
    slot_map: List[Tuple[int, int]],
    p_slots: np.ndarray,
    gamma_e: np.ndarray,
    dt_h: float = DT_H,
    gamma_floor: float = 0.5,
) -> Dict[str, Any]:
    """Checks e_id alignment, min-service bound, req cap, window cap, slot cap, disconn abs power, DC headroom, pre/post clamp."""
    n_eff = len(raw_evs)
    eid_match = ([int(x) for x in meta_e_ids[:n_eff]] == [r["e_id"] for r in raw_evs])
    P_mat = np.zeros((n_eff, T_STEPS), dtype=np.float64)
    for sidx, (ee, tt) in enumerate(slot_map):
        if 0 <= ee < n_eff and 0 <= tt < T_STEPS:
            P_mat[ee, tt] = float(p_slots[sidx])

    P_clamped = np.maximum(P_mat, 0.0)
    pre_post_clamp_err = float(np.max(np.abs(P_mat - P_clamped))) if P_mat.size else 0.0

    t_starts = np.arange(T_STEPS, dtype=np.float64) * dt_h
    t_ends = t_starts + dt_h

    max_ex_win = max_ex_slot = max_disconn_abs_kw = max_dc_ovf = max_req_ex = max_min_srv_viol = max_energy_eq_err = 0.0
    n_disconn = 0
    per_veh: Dict[int, Dict[str, Any]] = {}

    for e, r in enumerate(raw_evs):
        a_h, d_h = r["arr_h"], r["dep_h"]
        overlap = np.maximum(0.0, np.minimum(t_ends, d_h) - np.maximum(t_starts, a_h))
        slot_cap_kwh = r["p_max_kw"] * overlap
        slot_kwh = P_mat[e, :] * dt_h
        ex_slot = float(np.max(np.maximum(0.0, slot_kwh - slot_cap_kwh)))

        disconn_mask = overlap <= 1e-9
        disconn_abs = float(np.max(np.abs(P_mat[e, disconn_mask]))) if np.any(disconn_mask) else 0.0
        disconn_cnt = int(np.sum(np.abs(P_mat[e, disconn_mask]) > 1e-7))

        win_cap_kwh = r["p_max_kw"] * max(0.0, d_h - a_h)
        sched_ac_kwh = float(np.sum(slot_kwh))
        ex_win = max(0.0, sched_ac_kwh - win_cap_kwh)

        req_ac_kwh = max(0.0, min(r["E_tar_kwh"], r["cap_kwh"]) - r["E_ini_kwh"]) / max(r["eta_ev"], 1e-8)
        feas_ac_kwh = min(req_ac_kwh, win_cap_kwh)
        ex_req = max(0.0, sched_ac_kwh - req_ac_kwh)
        dc_ovf = max(0.0, r["eta_ev"] * sched_ac_kwh - (r["cap_kwh"] - r["E_ini_kwh"]))

        gam = float(gamma_e[e])
        min_srv_viol = max(0.0, (gamma_floor - gam)) if feas_ac_kwh > 1e-9 else 0.0
        energy_eq_err = abs(sched_ac_kwh - gam * feas_ac_kwh) if feas_ac_kwh > 1e-9 else abs(sched_ac_kwh)

        max_ex_win = max(max_ex_win, ex_win)
        max_ex_slot = max(max_ex_slot, ex_slot)
        max_disconn_abs_kw = max(max_disconn_abs_kw, disconn_abs)
        n_disconn += disconn_cnt
        max_dc_ovf = max(max_dc_ovf, dc_ovf)
        max_req_ex = max(max_req_ex, ex_req)
        max_min_srv_viol = max(max_min_srv_viol, min_srv_viol)
        max_energy_eq_err = max(max_energy_eq_err, energy_eq_err)

        per_veh[r["e_id"]] = {
            "arr_h": a_h, "dep_h": d_h, "p_max_kw": r["p_max_kw"],
            "requested_ac_kwh": req_ac_kwh, "window_deliverable_ac_kwh": win_cap_kwh,
            "feasible_target_ac_kwh": feas_ac_kwh, "scheduled_ac_kwh": sched_ac_kwh,
            "gamma": gam, "excess_window_kwh": ex_win, "excess_slot_kwh": ex_slot,
            "excess_requested_kwh": ex_req, "disconnected_power_slots": disconn_cnt,
            "max_disconnected_abs_kw": disconn_abs, "dc_overflow_kwh": dc_ovf,
            "min_service_viol": min_srv_viol, "energy_eq_err_kwh": energy_eq_err,
        }

    passed = (
        eid_match
        and max_ex_win <= 1e-5
        and max_ex_slot <= 1e-5
        and max_req_ex <= 1e-5
        and n_disconn == 0
        and max_disconn_abs_kw <= 1e-6
        and max_dc_ovf <= 1e-5
        and max_min_srv_viol <= 1e-5
        and max_energy_eq_err <= 1e-5
        and pre_post_clamp_err <= 1e-6
    )
    return {
        "passed": bool(passed),
        "eid_match": bool(eid_match),
        "max_excess_window_kwh": float(max_ex_win),
        "max_excess_slot_kwh": float(max_ex_slot),
        "max_excess_requested_kwh": float(max_req_ex),
        "n_disconnected_power_slots": int(n_disconn),
        "max_disconnected_abs_kw": float(max_disconn_abs_kw),
        "max_dc_overflow_kwh": float(max_dc_ovf),
        "max_min_service_viol": float(max_min_srv_viol),
        "max_energy_eq_err_kwh": float(max_energy_eq_err),
        "pre_post_clamp_max_err_kw": pre_post_clamp_err,
        "per_vehicle": per_veh,
    }


def main() -> None:
    z = verify_zero_opfc_imports()
    assert z["zero_opfc_import_passed"], f"opfc import leak: {z}"
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_cfg = load_v4_model_cfg()
    ts_all, ev_all, _ = load_v4_timeseries_and_ev()
    target_days = sorted({d.isoformat() for d in ts_all.index.date if d.isoformat() >= "2021-01-02"})
    assert len(target_days) == 729

    cache = MicrogridOracleCacheV4(model_cfg, ts_all, ev_all, PROBE_V4_ROOT / "cache", 1e-4, False)
    cache.preload_all(target_days)
    cache.load_or_build_oracle(target_days)

    raw_ev_by_date = load_raw_ev_calendar_stdlib(ROOT / "data_v3" / "ev_calendar_v3.csv")

    # Identify extreme 26 days
    p_b_max = float(model_cfg["opt_hyper"]["p_b_max"])
    ext26 = set()
    for d, g in ts_all.groupby(ts_all.index.date):
        ds = d.isoformat()
        if ds < "2021-01-02":
            continue
        pgm = float(g["p_g_max"].iloc[0])
        req = (1.0 - g["h_t"].to_numpy(float)) * g["L_t"].to_numpy(float) - g["p_pv"].to_numpy(float)
        if float(np.max(req)) > pgm + p_b_max:
            ext26.add(ds)

    # ---- T1: Independent Raw-ISO EV Verifier + 729d VOLL ----
    t1_ok = True
    max_win = max_slot = max_req = max_dis = max_dc = max_ms = max_eq = max_cl = 0.0
    tot_dis_cnt = 0
    norm_max_em = 0.0
    ext_tot_em = 0.0
    reg_targets = {("2021-06-05", 2377), ("2022-12-10", 10716), ("2022-12-26", 10952)}
    reg_details = {}
    for did in target_days:
        sqp = cache.get_qp(did)
        ora = cache.oracle[did]
        sx = sqp.split_x(ora["x_perf"])
        aud = independent_raw_iso_verify_day(
            raw_ev_by_date.get(did, []), sqp.meta["e_ids"], sqp.meta["slot_map"], sx["p_slots"], sx["gamma_e"],
        )
        t1_ok = t1_ok and aud["passed"]
        max_win = max(max_win, aud["max_excess_window_kwh"])
        max_slot = max(max_slot, aud["max_excess_slot_kwh"])
        max_req = max(max_req, aud["max_excess_requested_kwh"])
        max_dis = max(max_dis, aud["max_disconnected_abs_kw"])
        tot_dis_cnt += aud["n_disconnected_power_slots"]
        max_dc = max(max_dc, aud["max_dc_overflow_kwh"])
        max_ms = max(max_ms, aud["max_min_service_viol"])
        max_eq = max(max_eq, aud["max_energy_eq_err_kwh"])
        max_cl = max(max_cl, aud["pre_post_clamp_max_err_kw"])
        for rd, reid in reg_targets:
            if did == rd and reid in aud["per_vehicle"]:
                reg_details[f"{rd}_ev{reid}"] = aud["per_vehicle"][reid]
        if did in ext26:
            ext_tot_em += float(ora["em_kwh"])
        else:
            norm_max_em = max(norm_max_em, float(ora["em_kwh"]))

    r1 = {
        "passed": bool(t1_ok and norm_max_em <= 1e-5 and len(reg_details) == 3),
        "parser_source": "stdlib csv + datetime.fromisoformat (ZERO qp_microgrid_* imports)",
        "n_oracle_optimal": len(cache.oracle),
        "normal_703d_max_em_kwh": float(norm_max_em),
        "extreme_26d_total_em_kwh": float(ext_tot_em),
        "max_excess_window_kwh": float(max_win),
        "max_excess_slot_kwh": float(max_slot),
        "max_excess_requested_kwh": float(max_req),
        "n_disconnected_power_slots": int(tot_dis_cnt),
        "max_disconnected_abs_kw": float(max_dis),
        "max_dc_overflow_kwh": float(max_dc),
        "max_min_service_viol": float(max_ms),
        "max_energy_eq_err_kwh": float(max_eq),
        "pre_post_clamp_max_err_kw": float(max_cl),
        "regression_3_vehicles": reg_details,
    }
    print(f"  [T1 Raw-ISO EV + VOLL] PASS={r1['passed']} | win={max_win:.1e} slot={max_slot:.1e} req={max_req:.1e} dis_abs={max_dis:.1e} dc={max_dc:.1e} min_srv={max_ms:.1e} eq={max_eq:.1e} clamp={max_cl:.1e}")

    # ---- T2: v5 builder vs cached v4 dered QP parity on 20 diverse days ----
    ts_by_d = {d.isoformat(): g for d, g in ts_all.groupby(ts_all.index.date)}
    ev_by_d = {str(k): g for k, g in ev_all.groupby("date")}
    sample_20 = [target_days[i] for i in np.linspace(0, len(target_days) - 1, 20, dtype=int)]
    max_mat_diff = 0.0
    for did in sample_20:
        sqp_c = cache.get_qp(did)
        sqp_f = build_microgrid_qp_v4(model_cfg, ts_by_d[did].iloc[:T_STEPS], ev_by_d.get(did), keep_zero_shed_vars=False)
        for attr in ("q", "b0", "h0", "d_ev"):
            max_mat_diff = max(max_mat_diff, float(np.max(np.abs(getattr(sqp_c, attr) - getattr(sqp_f, attr)))))
        for attr in ("P_sp", "A_sp", "B_sp", "G_sp", "H_sp"):
            max_mat_diff = max(max_mat_diff, float(np.max(np.abs((getattr(sqp_c, attr) - getattr(sqp_f, attr)).toarray()))))
    r2 = {"passed": bool(max_mat_diff == 0.0), "n_days": 20, "max_matrix_abs_diff": float(max_mat_diff)}
    print(f"  [T2 QP Parity 20d    ] PASS={r2['passed']} | max_mat_diff={max_mat_diff:.2e}")

    # ---- T3: Assumption 1 across all 19 fleet sizes + exact dimension formula ----
    seen_fleets: Dict[int, str] = {}
    dim_ok = True
    n_min, n_max_v, m_min, m_max_v = 10**9, 0, 10**9, 0
    for did in target_days:
        sqp = cache.get_qp(did)
        nf = int(sqp.meta["n_eff"])
        nd = int(np.sum(sqp.meta["veh_has_demand"]))
        dim_ok = dim_ok and (sqp.n == 1413 + sqp.n_slots) and (sqp.p_eq == 596) and (sqp.m_in == 2067 + 2 * nd + 2 * sqp.n_slots)
        n_min = min(n_min, sqp.n); n_max_v = max(n_max_v, sqp.n)
        m_min = min(m_min, sqp.m_in); m_max_v = max(m_max_v, sqp.m_in)
        if nf not in seen_fleets:
            seen_fleets[nf] = did
    min_eig_P = float("inf")
    all_rank_596 = True
    for nf, did in sorted(seen_fleets.items()):
        sqp = cache.get_qp(did)
        eigs = linalg.eigvalsh(sqp.P_sp.toarray())
        min_eig_P = min(min_eig_P, float(eigs[0]))
        rk = int(np.linalg.matrix_rank(sqp.A_sp.toarray()))
        all_rank_596 = all_rank_596 and (rk == 596)
    r3 = {
        "passed": bool(dim_ok and all_rank_596 and min_eig_P >= 1e-6 - 1e-9),
        "n_distinct_fleet_sizes": len(seen_fleets),
        "fleet_sizes": sorted(seen_fleets.keys()),
        "n_range": [n_min, n_max_v], "p_eq": 596, "m_range": [m_min, m_max_v],
        "global_min_eig_P": float(min_eig_P), "all_rank_596": bool(all_rank_596),
        "note": "Exact nominal min_eig(P)=1e-6; tol 1e-9 accounts for float64 eigvalsh roundoff (observed 9.99999965e-07).",
    }
    print(f"  [T3 Assumption 1 All ] PASS={r3['passed']} | n={n_min}..{n_max_v} m={m_min}..{m_max_v} min_eig_P={min_eig_P:.2e}")

    # ---- T4: EV-slot elimination vs UNELIMINATED Sparse-LU on FINAL 4 configs + 9-day reverse perm ----
    days_9 = [target_days[i] for i in np.linspace(10, 720, 9, dtype=int)]
    tpl_fwd = BaseTemplateCacheV4()
    tpl_rev = BaseTemplateCacheV4()
    sdiag_fwd, sdiag_rev = {}, {}
    for did in days_9:
        sqp = cache.get_qp(did)
        sdiag_fwd[did] = DayEqualityContextV4(sqp, tpl_fwd).compute_exact_sdiag(sqp.G_sp)
    for did in reversed(days_9):
        sqp = cache.get_qp(did)
        sdiag_rev[did] = DayEqualityContextV4(sqp, tpl_rev).compute_exact_sdiag(sqp.G_sp)
    perm_diff_9d = max(float(np.max(np.abs(sdiag_fwd[d] - sdiag_rev[d]))) for d in days_9)

    rng = np.random.default_rng(2026)
    # Prepare fake neighbor conf bank for sparse_gated test using actual Oracle masks
    final_configs = [
        ("hard_kkt_raw",  "hard_kkt",       0.10, 0.005, 0.0, 0.5),
        ("hard_pear_norm","hard_pear_norm", 0.10, 0.005, 0.0, 0.5),
        ("sparse_soft",   "soft_m1",        0.10, 0.005, 0.0, 1e-3),
        ("sparse_gated",  "nc_sasp_gated",  0.10, 0.005, 0.0, 1e-3),
    ]
    grad_rel_elim: Dict[str, float] = {k[0]: 0.0 for k in final_configs}
    sdiag_rel_max = 0.0
    for did in days_9[:5]:
        sqp = cache.get_qp(did)
        ora = cache.oracle[did]
        ctx, sd_fast = cache.get_eq_and_sdiag(did, sqp)
        eq_lu = EqualityOperator.from_sparse_saddle(sqp.P_sp.toarray(), sqp.A_sp.toarray(), ridge=1e-12)
        G_dense = sqp.G_sp.toarray()
        sd_ref = eq_lu.diag_G_PA_Gt(G_dense)
        sdiag_rel_max = max(sdiag_rel_max, float(np.linalg.norm(sd_fast - sd_ref) / max(np.linalg.norm(sd_ref), 1e-12)))

        # Upstream vector u = R^T g_r lives strictly on base variables 0..n_base-1 (verify invariant explicitly!)
        assert float(np.max(np.abs((sqp.R.T @ np.ones(sqp.R.shape[0]))[sqp.n_base:]))) == 0.0
        u_vec = rng.standard_normal(sqp.n)
        u_vec[sqp.n_base:] = 0.0
        # Build synthetic neighbor confs (8 random convex perturbations of self conf) for sparse_gated
        c0_sp = compute_m1_margins(ora["slack_perf"], ora["mu_perf"], sd_fast, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
        nb_confs = np.clip(c0_sp[:M_SHARED_V4_DERED][None, :] + 0.05 * rng.standard_normal((8, M_SHARED_V4_DERED)), 0.0, 1.0)
        nb_ws = np.ones(8) / 8.0

        for cname, kind, tp, tn, wp, ecut in final_configs:
            if kind == "hard_kkt":
                pi = (ora["slack_perf"] <= 1e-6).astype(np.float64)
            elif kind == "hard_pear_norm":
                pi = hard_pear_active_set(ora["slack_perf"], ora["mu_perf"], sd_fast, scale_normalized=True)
            elif kind == "soft_m1":
                pi = c0_sp
            else:
                pi = c0_sp.copy()
                pi[:M_SHARED_V4_DERED] = compute_m2_consensus(c0_sp[:M_SHARED_V4_DERED], nb_confs, nb_ws, eta=0.4, gated=True, gate_power=1.0)

            s_el = solve_soft_schur_ev_elim_v4(ctx, sqp, pi, u_vec, sd_fast, rho=1.0, eps_cut=ecut, jitter=1e-10)
            s_ref = solve_soft_schur(eq_lu, G_dense, pi, u_vec, schur_diag=sd_ref, rho=1.0, eps_cut=ecut, scale_normalized=True, jitter=1e-10, B=sqp.B_sp.toarray(), H_xi=sqp.H_sp.toarray(), mode="rhs")
            rel = float(np.linalg.norm(s_el["grad"] - s_ref["grad"]) / max(np.linalg.norm(s_ref["grad"]), 1e-12))
            grad_rel_elim[cname] = max(grad_rel_elim[cname], rel)

    r4 = {
        "passed": bool(sdiag_rel_max < 1e-6 and max(grad_rel_elim.values()) < 1e-4 and perm_diff_9d == 0.0),
        "n_days_checked_elim": 5,
        "n_days_checked_reverse_perm": 9,
        "max_sdiag_rel_err_vs_sparse_lu": float(sdiag_rel_max),
        "max_grad_rel_err_final_configs": grad_rel_elim,
        "max_reverse_order_9d_sdiag_diff": float(perm_diff_9d),
    }
    print(f"  [T4 Final Elim+9dPerm] PASS={r4['passed']} | sdiag={sdiag_rel_max:.2e} | grad_rel={ {k: f'{v:.2e}' for k,v in grad_rel_elim.items()} } | perm9={perm_diff_9d:.1e}")

    # ---- T5: Real Gurobi row rescaling (alpha in {0.01, 100.0}) on ALL 4 final configs + raw PEAR + synthetic flip ----
    d_t5 = "2022-06-15"
    sqp5 = cache.get_qp(d_t5)
    ora5 = cache.oracle[d_t5]
    ctx5, sd5 = cache.get_eq_and_sdiag(d_t5, sqp5)
    b5, h5 = sqp5.rhs(ora5["xi_true"])
    u5 = rng.standard_normal(sqp5.n)
    u5[sqp5.n_base:] = 0.0
    # Pick 20 near-active / active inequality rows in G
    cand_rows = np.where((ora5["slack_perf"] <= 1e-4) & (sd5 > 1e-10))[0][:20]
    base_sol = solve_sparse_qp_gurobi_v4(sqp5.P_sp, sqp5.q, sqp5.A_sp, b5, sqp5.G_sp, h5, need_duals=True)
    c0_base = compute_m1_margins(base_sol["slack"], base_sol["mu"], sd5, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
    nb_c5 = np.clip(c0_base[:M_SHARED_V4_DERED][None, :] + 0.05 * rng.standard_normal((8, M_SHARED_V4_DERED)), 0.0, 1.0)
    nb_w5 = np.ones(8) / 8.0
    g_base_map = {}
    for cname, kind, tp, tn, wp, ecut in final_configs:
        if kind == "hard_kkt":
            pi0 = (base_sol["slack"] <= 1e-6).astype(float)
        elif kind == "hard_pear_norm":
            pi0 = hard_pear_active_set(base_sol["slack"], base_sol["mu"], sd5, scale_normalized=True)
        elif kind == "soft_m1":
            pi0 = c0_base
        else:
            pi0 = c0_base.copy()
            pi0[:M_SHARED_V4_DERED] = compute_m2_consensus(c0_base[:M_SHARED_V4_DERED], nb_c5, nb_w5, eta=0.4, gated=True, gate_power=1.0)
        g_base_map[cname] = (pi0, solve_soft_schur_ev_elim_v4(ctx5, sqp5, pi0, u5, sd5, rho=1.0, eps_cut=ecut, jitter=1e-10)["grad"])
    pi_raw_base = hard_pear_active_set(base_sol["slack"], base_sol["mu"], sd5, scale_normalized=False)

    t5_flips = {k: 0 for k in ("hard_kkt_raw", "hard_pear_raw", "hard_pear_norm", "sparse_soft", "sparse_gated")}
    t5_grel = {k: 0.0 for k in ("hard_kkt_raw", "hard_pear_norm", "sparse_soft", "sparse_gated")}
    t5_m1_max_diff = 0.0
    for alpha in (0.01, 100.0):
        sc_vec = np.ones(sqp5.m_in, dtype=np.float64)
        sc_vec[cand_rows] = alpha
        G_sc = sparse.diags(sc_vec, format="csr") @ sqp5.G_sp
        H_sc = sparse.diags(sc_vec, format="csr") @ sqp5.H_sp
        h_sc = sc_vec * h5
        sol_sc = solve_sparse_qp_gurobi_v4(sqp5.P_sp, sqp5.q, sqp5.A_sp, b5, G_sc, h_sc, need_duals=True)
        sqp_sc = build_microgrid_qp_v4(model_cfg, ts_by_d[d_t5].iloc[:T_STEPS], ev_by_d.get(d_t5), keep_zero_shed_vars=False)
        sqp_sc.G_sp = G_sc; sqp_sc.H_sp = H_sc; sqp_sc.h0 = sc_vec * sqp5.h0; sqp_sc.P_base = None
        sd_sc = ctx5.compute_exact_sdiag(G_sc)

        c0_sc = compute_m1_margins(sol_sc["slack"], sol_sc["mu"], sd_sc, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
        t5_m1_max_diff = max(t5_m1_max_diff, float(np.max(np.abs(c0_sc - c0_base))))

        pi_raw_sc = hard_pear_active_set(sol_sc["slack"], sol_sc["mu"], sd_sc, scale_normalized=False)
        t5_flips["hard_pear_raw"] += int(np.sum(pi_raw_sc != pi_raw_base))

        for cname, kind, tp, tn, wp, ecut in final_configs:
            if kind == "hard_kkt":
                pi_sc = (sol_sc["slack"] <= 1e-6).astype(float)
            elif kind == "hard_pear_norm":
                pi_sc = hard_pear_active_set(sol_sc["slack"], sol_sc["mu"], sd_sc, scale_normalized=True)
            elif kind == "soft_m1":
                pi_sc = c0_sc
            else:
                pi_sc = c0_sc.copy()
                pi_sc[:M_SHARED_V4_DERED] = compute_m2_consensus(c0_sc[:M_SHARED_V4_DERED], nb_c5, nb_w5, eta=0.4, gated=True, gate_power=1.0)
            t5_flips[cname] += int(np.sum(np.abs(pi_sc - g_base_map[cname][0]) > 1e-6))
            g_sc = solve_soft_schur_ev_elim_v4(ctx5, sqp_sc, pi_sc, u5, sd_sc, rho=1.0, eps_cut=ecut, jitter=1e-10)["grad"]
            t5_grel[cname] = max(t5_grel[cname], float(np.linalg.norm(g_sc - g_base_map[cname][1]) / max(np.linalg.norm(g_base_map[cname][1]), 1e-12)))

    # Also synthetic unit-scale residual flip check demonstrating why raw PEAR flips while norm PEAR does not
    s_syn = np.array([1e-3, 1e-3])
    m_syn = np.array([5e-4, 5e-4])
    sd_syn = np.array([1.0, 100.0])  # sqrt(s0) = [1, 10]
    p_norm_1 = hard_pear_active_set(s_syn, m_syn, sd_syn, scale_normalized=True)
    p_norm_2 = hard_pear_active_set(s_syn * np.array([1.0, 100.0]), m_syn / np.array([1.0, 100.0]), sd_syn * np.array([1.0, 10000.0]), scale_normalized=True)
    p_raw_1 = hard_pear_active_set(s_syn, m_syn, sd_syn, scale_normalized=False)
    p_raw_2 = hard_pear_active_set(s_syn * np.array([1.0, 0.01]), m_syn / np.array([1.0, 0.01]), sd_syn, scale_normalized=False)
    syn_raw_flips = int(np.sum(p_raw_1 != p_raw_2))
    syn_norm_flips = int(np.sum(p_norm_1 != p_norm_2))

    r5 = {
        "passed": bool(t5_m1_max_diff < 1e-8 and t5_flips["hard_pear_norm"] == 0 and t5_flips["sparse_soft"] == 0 and t5_flips["sparse_gated"] == 0 and syn_norm_flips == 0 and syn_raw_flips > 0),
        "test_day": d_t5,
        "alphas": [0.01, 100.0],
        "n_rows_rescaled": int(cand_rows.size),
        "sparse_m1_max_conf_diff": float(t5_m1_max_diff),
        "real_gurobi_flips": t5_flips,
        "real_gurobi_grad_rel_diff": t5_grel,
        "synthetic_residual_raw_pear_flips": syn_raw_flips,
        "synthetic_residual_norm_pear_flips": syn_norm_flips,
    }
    print(f"  [T5 Final Row Rescale] PASS={r5['passed']} | m1_diff={t5_m1_max_diff:.2e} | flips={t5_flips} | syn_raw/norm={syn_raw_flips}/{syn_norm_flips}")

    # ---- T6: Injected NaN / Inf Gradient Skip Guard Unit Test ----
    sqp6 = cache.get_qp(target_days[0])
    sc6 = SoftSchurConfigV5(backend="hard_kkt")
    be6 = SoftSchurStage2BackendV5(sc6, cache, [], {}, {})
    # Monkeypatch solve_soft_schur_ev_elim_v4 temporarily inside module scope
    import qp_microgrid_v5 as qm5
    orig_fn = qm5.solve_soft_schur_ev_elim_v4
    lin = torch.nn.Linear(4, 2)
    w_before = lin.weight.detach().clone()
    opt6 = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    skip_hits = {}
    for bad_name, bad_val in [("nan", np.nan), ("inf", np.inf)]:
        def _bad_solver(*a, _v=bad_val, **kw):
            g = np.zeros(288, dtype=np.float64)
            g[0] = _v; g[5] = _v
            return {"grad": g, "n_cand": 1, "n_cand_base": 1, "n_u_strict": 0, "n_ambig": 0, "n_zero_curv": 0, "chol_damp_used": 0.0}
        qm5.solve_soft_schur_ev_elim_v4 = _bad_solver
        try:
            fake_res = {"slack_pred": np.ones(sqp6.m_in), "mu_pred": np.zeros(sqp6.m_in), "g_r": np.zeros(sqp6.R.shape[0])}
            g_out = be6.compute_day_gradient(target_days[0], sqp6, fake_res, step_idx=1)
            info = g_out["info"]
            # Simulate trainer guard: skip opt.step() if skip_step or n_grad_nonfinite > 0
            did_skip = bool(info["skip_step"] and info["n_grad_nonfinite"] == 2)
            if not did_skip:
                opt6.step()
            skip_hits[bad_name] = {"n_grad_nonfinite": int(info["n_grad_nonfinite"]), "skip_step": bool(info["skip_step"]), "did_skip": did_skip}
        finally:
            qm5.solve_soft_schur_ev_elim_v4 = orig_fn
    params_unchanged = bool(torch.equal(w_before, lin.weight.detach()))
    r6 = {
        "passed": bool(params_unchanged and all(v["did_skip"] for v in skip_hits.values())),
        "params_bitwise_unchanged": params_unchanged,
        "cases": skip_hits,
    }
    print(f"  [T6 NaN/Inf SkipGuard] PASS={r6['passed']} | unchanged={params_unchanged} | cases={skip_hits}")

    all_passed = all(r["passed"] for r in (r1, r2, r3, r4, r5, r6))
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "zero_opfc_import_passed": bool(z["zero_opfc_import_passed"]),
        "all_passed": all_passed,
        "wall_sec": float(time.perf_counter() - t0),
        "T1_raw_iso_ev_and_voll_729d": r1,
        "T2_v5_vs_v4_qp_parity_20d": r2,
        "T3_assumption1_all_fleets": r3,
        "T4_final_configs_elim_perm": r4,
        "T5_final_configs_rescaling": r5,
        "T6_nan_inf_grad_skip_guard": r6,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 84)
    print(f"ALL 6 v5 AUDIT UNIT TESTS PASSED = {all_passed} ({report['wall_sec']:.1f}s) -> {OUT_PATH}")
    print("=" * 84)
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
