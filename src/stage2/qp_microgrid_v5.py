# -*- coding: utf-8 -*-
"""
Paper 2 (NC-SASP) Round 3 -> v4 Core Microgrid QP & Exact Soft-Schur Engine.

Strictly isolated from v2/v3 and 26_op-fc (read-only). NO ASCG code.
Implements all 4 mandatory Round-3 fixes:
  - Fix 1: Exact continuous arrival/departure slot overlap l_{e,t} in [0, dt]
           parsed directly from ev_calendar_v3.csv arr_dt/dep_dt; active slot
           variables created ONLY where l_{e,t} > 1e-9 and R_{e,feas}^{AC} > 1e-9,
           with box upper bound p_max_e * (l_{e,t} / dt). Explicit positive-demand
           normalizer n_dem = max(1, |D_d|). Independent external timestamp verifier.
  - Fix 2: Eliminates 72 deterministic h_shed=0 load-shedding variables and their
           144 opposite-normal zero-bound rows (keep_zero_shed_vars=False default;
           keep_zero_shed_vars=True retained ONLY for T_DERED equivalence and
           before/after Pilot A diagnostic comparison).
  - Fix 3: Built-in unified VOLL emergency slack p_em[t] >= 0 (c_em = 5.0 EUR/kWh,
           eps_em = 1e-4) in EVERY day's Oracle, Predicted, and Soft-Recourse QP,
           guaranteeing 729/729 (100%) permanent feasibility, 0 skips, 0 repairs.
  - Fix 4: Counts non-finite gradient entries BEFORE nan_to_num/clipping; exact
           unclipped spectrum diagnostics (eig_min_raw, eig_min_norm, rank_M,
           rank_deficit_M, cond_M_norm); memory-compact template cache (~3 GB/proc).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Automatically use Gurobi 14 renewed academic license on Windows desktop
if sys.platform.startswith("win") and not os.environ.get("GRB_LICENSE_FILE"):
    _g14_lic = Path(r"C:\gurobi1400\win64\bin\gurobi.lic")
    if _g14_lic.exists():
        os.environ["GRB_LICENSE_FILE"] = str(_g14_lic)

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
from scipy import linalg, sparse

ROOT = Path(__file__).resolve().parents[2]
GUROBI_THREADS = int(os.environ.get("GUROBI_THREADS", "4"))

sys.path.insert(0, str(ROOT / "src" / "pilot"))

from nc_sasp_core import (
    compute_m1_margins,
    compute_m2_consensus,
    hard_pear_active_set,
)

T_STEPS = 144
H_HOURS = 24
DT_H = 10.0 / 60.0
C_EM_VOLL_EUR_KWH = 10000.0  # Calibrated exact-penalty VOLL (alpha_g*c_em*dt = 916.7 EUR/kW > max normal-day shadow price ~800 EUR/kW from unscaled c_dev=15.0; ensures 0/703 normal-day activation, max_em <= 1.2e-12 kWh)
EPS_EM_QUAD = 1e-4
M_SHARED_V4_DERED = 2067   # 288(curt)+144(shed72)+288(grid)+288(cap)+576(batt_p)+289(batt_E)+48(qh)+2(K)+144(p_em)
M_SHARED_V4_REDUND = 2211  # Same + 144 redundant zero-shed bounds


def get_shared_constraint_groups_v4(keep_zero_shed_vars: bool = False) -> Dict[str, slice]:
    """Row slices for the cross-day aligned shared inequality block."""
    T, H = T_STEPS, H_HOURS
    t_shed = T if keep_zero_shed_vars else 72
    groups: Dict[str, slice] = {}
    pos = 0

    def add(name: str, count: int):
        nonlocal pos
        groups[name] = slice(pos, pos + count)
        pos += count

    add("pv_curt", 2 * T)
    add("load_shed", 2 * t_shed)
    add("grid_power", 2 * T)
    add("contract_cap", 2 * T)
    add("batt_power", 4 * T)
    add("batt_soc", 2 * T + 1)
    add("qh_bounds", 2 * H)
    add("K_bounds", 2)
    add("em_nonneg", T)
    expected = M_SHARED_V4_REDUND if keep_zero_shed_vars else M_SHARED_V4_DERED
    assert pos == expected, f"Expected m_shared={expected}, got {pos}"
    return groups


def _hash_sparse(M: sparse.spmatrix) -> str:
    h = hashlib.sha256()
    h.update(str(M.shape).encode("ascii"))
    h.update(np.ascontiguousarray(M.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(M.indices, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(M.data, dtype=np.float64).tobytes())
    return h.hexdigest()


def parse_continuous_ev_hours(ev_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse raw continuous arrival/departure hours a_e, d_e in [0, 24] directly
    from arr_dt and dep_dt ISO timestamps relative to local day 00:00.
    """
    if len(ev_df) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    arr_ts = pd.to_datetime(ev_df["arr_dt"])
    dep_ts = pd.to_datetime(ev_df["dep_dt"])
    d0_ts = pd.to_datetime(ev_df["date"]).dt.tz_localize(arr_ts.dt.tz)
    a_h = ((arr_ts - d0_ts).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)
    d_h = ((dep_ts - d0_ts).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)
    return a_h, d_h


def verify_ev_continuous_timestamps(
    ev_day_df: Optional[pd.DataFrame],
    slot_map: List[Tuple[int, int]],
    p_slots: np.ndarray,
    n_max: int = 20,
    dt_h: float = DT_H,
) -> Dict[str, Any]:
    """
    INDEPENDENT EXTERNAL VERIFIER (Fix 1 mandatory audit):
    NEVER reads QP builder masks or cached bounds! Re-parses raw arr_dt/dep_dt,
    p_ev_max_kW, cap_kWh, E_ini_kWh, E_tar_kWh, eta_ev directly from ev_day_df
    and verifies 0.0 kWh excess across:
      - whole-window continuous stay energy limit p_max * (d_e - a_e),
      - per-slot exact overlap energy limit p_max * l_{e,t},
      - zero charging power in completely disconnected slots (l_{e,t} <= 1e-9),
      - per-vehicle DC battery headroom (cap_e - E_ini).
    """
    if ev_day_df is None or len(ev_day_df) == 0:
        return {
            "passed": True,
            "n_present": 0,
            "max_excess_window_kwh": 0.0,
            "max_excess_slot_kwh": 0.0,
            "n_disconnected_power_slots": 0,
            "max_disconnected_kw": 0.0,
            "max_dc_overflow_kwh": 0.0,
            "per_vehicle": {},
        }

    ev = ev_day_df.sort_values("e_id").reset_index(drop=True).iloc[:n_max]
    n_eff = len(ev)
    a_h, d_h = parse_continuous_ev_hours(ev)
    pmax_e = ev["p_ev_max_kW"].to_numpy(dtype=np.float64)
    cap_e = ev["cap_kWh"].to_numpy(dtype=np.float64)
    E_ini = ev["E_ini_kWh"].to_numpy(dtype=np.float64)
    E_tar = ev["E_tar_kWh"].to_numpy(dtype=np.float64)
    eta_e = ev["eta_ev"].to_numpy(dtype=np.float64)
    e_ids = ev["e_id"].to_numpy(dtype=int)

    # Reconstruct full (n_eff, T) power matrix purely from (slot_map, p_slots)
    P_mat = np.zeros((n_eff, T_STEPS), dtype=np.float64)
    p_slots = np.asarray(p_slots, dtype=np.float64).reshape(-1)
    assert len(slot_map) == p_slots.size
    for sidx, (e, t) in enumerate(slot_map):
        P_mat[int(e), int(t)] = float(p_slots[sidx])

    t_starts = np.arange(T_STEPS, dtype=np.float64) * dt_h
    t_ends = t_starts + dt_h

    max_ex_win = 0.0
    max_ex_slot = 0.0
    n_disconn = 0
    max_disconn_kw = 0.0
    max_dc_ovf = 0.0
    per_veh: Dict[int, Dict[str, float]] = {}

    for e in range(n_eff):
        overlap = np.maximum(0.0, np.minimum(t_ends, d_h[e]) - np.maximum(t_starts, a_h[e]))
        slot_cap_kwh = pmax_e[e] * overlap
        slot_sched_kwh = P_mat[e, :] * dt_h
        slot_ex = np.maximum(0.0, slot_sched_kwh - slot_cap_kwh)
        ev_max_slot_ex = float(np.max(slot_ex))

        disconn_mask = overlap <= 1e-9
        ev_disconn_cnt = int(np.sum(P_mat[e, disconn_mask] > 1e-7))
        ev_max_disconn_kw = float(np.max(np.abs(P_mat[e, disconn_mask]))) if np.any(disconn_mask) else 0.0

        win_cap_kwh = float(pmax_e[e] * max(0.0, d_h[e] - a_h[e]))
        sched_ac_kwh = float(np.sum(slot_sched_kwh))
        ev_win_ex = max(0.0, sched_ac_kwh - win_cap_kwh)

        req_ac_kwh = float(max(0.0, min(E_tar[e], cap_e[e]) - E_ini[e]) / max(eta_e[e], 1e-8))
        dc_added = float(eta_e[e] * sched_ac_kwh)
        dc_headroom = float(cap_e[e] - E_ini[e])
        dc_ovf = max(0.0, dc_added - dc_headroom)

        max_ex_win = max(max_ex_win, ev_win_ex)
        max_ex_slot = max(max_ex_slot, ev_max_slot_ex)
        n_disconn += ev_disconn_cnt
        max_disconn_kw = max(max_disconn_kw, ev_max_disconn_kw)
        max_dc_ovf = max(max_dc_ovf, dc_ovf)

        per_veh[int(e_ids[e])] = {
            "arr_h": float(a_h[e]),
            "dep_h": float(d_h[e]),
            "stay_h": float(d_h[e] - a_h[e]),
            "p_max_kw": float(pmax_e[e]),
            "requested_ac_kwh": req_ac_kwh,
            "window_deliverable_ac_kwh": win_cap_kwh,
            "feasible_target_ac_kwh": min(req_ac_kwh, win_cap_kwh),
            "scheduled_ac_kwh": sched_ac_kwh,
            "excess_window_kwh": ev_win_ex,
            "excess_slot_kwh": ev_max_slot_ex,
            "disconnected_power_slots": ev_disconn_cnt,
            "dc_headroom_margin_kwh": float(dc_added - dc_headroom),
            "dc_overflow_kwh": dc_ovf,
        }

    passed = (
        max_ex_win <= 1e-5
        and max_ex_slot <= 1e-5
        and n_disconn == 0
        and max_dc_ovf <= 1e-5
    )
    return {
        "passed": bool(passed),
        "n_present": n_eff,
        "max_excess_window_kwh": float(max_ex_win),
        "max_excess_slot_kwh": float(max_ex_slot),
        "n_disconnected_power_slots": int(n_disconn),
        "max_disconnected_kw": float(max_disconn_kw),
        "max_dc_overflow_kwh": float(max_dc_ovf),
        "per_vehicle": per_veh,
    }


@dataclass
class SoftSchurConfigV5:
    """Clean v5 gradient backend config (NO ASCG, adds hard_pear_raw & mse_only)."""
    backend: str = "soft_m1"         # hard_kkt | damped_hard_kkt | hard_pear_raw | hard_pear_norm | soft_m1 | nc_sasp_fixed | nc_sasp_gated | mse_only
    tau_pos: float = 0.10
    tau_neg: float = 0.005
    weak_prior: float = 0.0
    eta_min: float = 0.4
    gate_power: float = 1.0
    rho: float = 1.0
    eps_cut: float = 1e-3
    damped_kkt_gamma: float = 0.001
    grad_clip_abs: float = 1e6


SoftSchurConfigV4 = SoftSchurConfigV5


@dataclass
class SparseQPV4:
    n: int
    n_base: int
    n_slots: int
    p_eq: int
    m_in: int
    m_shared: int
    m_base: int
    P_base: Optional[np.ndarray]
    d_ev: np.ndarray
    P_sp: sparse.csc_matrix
    P_soft_sp: sparse.csc_matrix
    q: np.ndarray
    A_sp: sparse.csr_matrix
    b0: np.ndarray
    B_sp: sparse.csr_matrix
    G_sp: sparse.csr_matrix
    h0: np.ndarray
    H_sp: sparse.csr_matrix
    R: np.ndarray
    M: np.ndarray
    RM: np.ndarray
    meta: Dict[str, Any]
    pa_key: str = ""
    g_key: str = ""

    def get_keys(self) -> Tuple[str, str]:
        if not self.pa_key:
            self.P_sp.eliminate_zeros(); self.P_sp.sort_indices()
            self.A_sp.eliminate_zeros(); self.A_sp.sort_indices()
            self.pa_key = _hash_sparse(self.P_sp) + ":" + _hash_sparse(self.A_sp)
        if not self.g_key:
            self.G_sp.eliminate_zeros(); self.G_sp.sort_indices()
            self.g_key = _hash_sparse(self.G_sp)
        return self.pa_key, self.g_key

    def rhs(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xi = np.asarray(xi, dtype=np.float64).reshape(-1)
        return self.b0 + self.B_sp @ xi, self.h0 + self.H_sp @ xi

    def split_x(self, x: np.ndarray) -> Dict[str, Any]:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        m = self.meta
        T, H, n_max = int(m["T"]), int(m["H"]), int(m["n_max"])
        shed_slots = m["shed_active_slots"]
        n_shed = len(shed_slots)
        p_shed_full = np.zeros(T, dtype=np.float64)
        p_shed_act = x[T : T + n_shed]
        p_shed_full[shed_slots] = p_shed_act

        off = T + n_shed
        p_curt = x[off + 0 * T : off + 1 * T]
        p_b_ch = x[off + 1 * T : off + 2 * T]
        p_b_dis = x[off + 2 * T : off + 3 * T]
        E_b = x[off + 3 * T : off + 4 * T]
        p_ev = x[off + 4 * T : off + 5 * T]
        s_cap = x[off + 5 * T : off + 6 * T]
        q_t = x[off + 6 * T : off + 7 * T]
        p_em = x[off + 7 * T : off + 8 * T]
        b2 = off + 8 * T
        q_h = x[b2 : b2 + H]
        K = float(x[b2 + H])
        g_start = b2 + H + 1
        gamma_e = x[g_start : g_start + n_max]
        p_slots = x[self.n_base :]
        return {
            "p_g": x[0:T],
            "p_shed": p_shed_full,
            "p_shed_active": p_shed_act,
            "p_curt": p_curt,
            "p_b_ch": p_b_ch,
            "p_b_dis": p_b_dis,
            "E_b": E_b,
            "p_ev": p_ev,
            "s_cap": s_cap,
            "q_t": q_t,
            "p_em": p_em,
            "q_h": q_h,
            "K": K,
            "gamma_e": gamma_e,
            "p_slots": p_slots,
        }


def build_microgrid_qp_v4(
    model_cfg: Dict[str, Any],
    day_df: pd.DataFrame,
    ev_day_df: Optional[pd.DataFrame],
    eps_ev_veh: float = 1e-4,
    n_max: int = 20,
    keep_zero_shed_vars: bool = False,
    c_em_eur_kwh: float = C_EM_VOLL_EUR_KWH,
    eps_em_quad: float = EPS_EM_QUAD,
) -> SparseQPV4:
    """
    Build Round-3 fixed v4 microgrid QP with:
      - Fix 1: Exact continuous EV slot overlaps l_{e,t} and box caps p_max * l_{e,t}/dt
      - Fix 2: Eliminated h_shed=0 zero-shed variables & redundant opposite bounds
      - Fix 3: Built-in VOLL emergency slack p_em[t] >= 0 (c_em=5.0, eps_em=1e-4)
    """
    T = T_STEPS
    H = H_HOURS
    dt = DT_H
    opt = dict(model_cfg["opt_hyper"])
    costs = dict(model_cfg["costs"])
    ab, ae, ag = float(opt["alpha_b"]), float(opt["alpha_e"]), float(opt["alpha_g"])

    assert len(day_df) == T, f"Expected T={T} rows, got {len(day_df)}"
    hours = np.asarray(day_df.index.hour, dtype=int)
    assert np.array_equal(hours, np.arange(T) // 6), f"Local +04:00 hour alignment broken: {hours[:12]}"

    c_DA = day_df["c_buy"].to_numpy(dtype=np.float64)[:T]
    h_shed = day_df["h_t"].to_numpy(dtype=np.float64)[:T]
    p_g_max = float(day_df["p_g_max"].iloc[0])

    # Fix 2: active shedding slots only (72 daytime slots where h_shed > 0)
    if keep_zero_shed_vars:
        shed_active_slots = list(range(T))
    else:
        shed_active_slots = [t for t in range(T) if h_shed[t] > 1e-12]
    t_to_shed_idx = {t: k for k, t in enumerate(shed_active_slots)}
    n_shed = len(shed_active_slots)

    # Fix 1: Continuous EV arrival/departure overlap l_{e,t} in [0, dt]
    g_min = float(opt["gamma_floor"])
    t_starts = np.arange(T, dtype=np.float64) * dt
    t_ends = t_starts + dt

    if ev_day_df is None or len(ev_day_df) == 0:
        n_eff = 0
        e_ids = np.zeros(0, dtype=int)
        a_h = np.zeros(0, dtype=np.float64)
        d_h = np.zeros(0, dtype=np.float64)
        pmax_e = np.zeros(0, dtype=np.float64)
        E_ini = np.zeros(0, dtype=np.float64)
        E_tar = np.zeros(0, dtype=np.float64)
        cap_e = np.zeros(0, dtype=np.float64)
        eta_ev = np.zeros(0, dtype=np.float64)
        R_e_req_AC = np.zeros(n_max, dtype=np.float64)
        W_e_window_AC = np.zeros(n_max, dtype=np.float64)
        R_e_feas_AC = np.zeros(n_max, dtype=np.float64)
        m_e = np.zeros(n_max, dtype=np.float64)
        l_mat = np.zeros((0, T), dtype=np.float64)
    else:
        ev = ev_day_df.sort_values("e_id").reset_index(drop=True).iloc[:n_max]
        n_eff = len(ev)
        e_ids = ev["e_id"].to_numpy(dtype=int)
        a_h, d_h = parse_continuous_ev_hours(ev)
        pmax_e = ev["p_ev_max_kW"].to_numpy(dtype=np.float64)
        E_ini = ev["E_ini_kWh"].to_numpy(dtype=np.float64)
        E_tar = ev["E_tar_kWh"].to_numpy(dtype=np.float64)
        cap_e = ev["cap_kWh"].to_numpy(dtype=np.float64)
        eta_ev = ev["eta_ev"].to_numpy(dtype=np.float64)

        l_mat = np.maximum(0.0, np.minimum(t_ends[None, :], d_h[:, None]) - np.maximum(t_starts[None, :], a_h[:, None]))
        deltaE_dc = np.maximum(0.0, np.minimum(E_tar, cap_e) - E_ini)
        req_ac = deltaE_dc / np.maximum(eta_ev, 1e-8)
        win_ac = pmax_e * np.sum(l_mat, axis=1)
        feas_ac = np.minimum(req_ac, win_ac)

        R_e_req_AC = np.zeros(n_max, dtype=np.float64)
        W_e_window_AC = np.zeros(n_max, dtype=np.float64)
        R_e_feas_AC = np.zeros(n_max, dtype=np.float64)
        m_e = np.zeros(n_max, dtype=np.float64)
        R_e_req_AC[:n_eff] = req_ac
        W_e_window_AC[:n_eff] = win_ac
        R_e_feas_AC[:n_eff] = feas_ac
        m_e[:n_eff] = 1.0

    # Active (e, t) slots strictly where l_{e,t} > 1e-9 and R_e_feas_AC[e] > 1e-9
    slot_map: List[Tuple[int, int]] = []
    slot_p_upper: List[float] = []
    ev_to_slot_indices: List[List[int]] = [[] for _ in range(n_max)]
    t_to_slot_indices: List[List[int]] = [[] for _ in range(T)]
    veh_has_demand = np.zeros(n_max, dtype=bool)

    for e in range(n_eff):
        if R_e_feas_AC[e] > 1e-9:
            active_ts = np.where(l_mat[e, :] > 1e-9)[0]
            if active_ts.size > 0:
                veh_has_demand[e] = True
                for t in active_ts:
                    sidx = len(slot_map)
                    slot_map.append((int(e), int(t)))
                    slot_p_upper.append(float(pmax_e[e] * (l_mat[e, t] / dt)))
                    ev_to_slot_indices[e].append(sidx)
                    t_to_slot_indices[int(t)].append(sidx)

    n_dem = max(1, int(np.sum(veh_has_demand)))
    n_slots = len(slot_map)

    # Base variable layout:
    #   p_g(T), p_shed_act(n_shed), p_curt(T), p_b_ch(T), p_b_dis(T), E_b(T),
    #   p_ev(T), s_cap(T), q_t(T), p_em(T), q_h(H), K(1), gamma_e(n_max)
    off = T + n_shed
    b2 = off + 8 * T
    n_base = b2 + H + 1 + n_max
    n = n_base + n_slots
    d_xi = 2 * T

    def idx_pg(t):       return t
    def idx_pshed(k):    return T + k
    def idx_pcurt(t):    return off + 0 * T + t
    def idx_pbch(t):     return off + 1 * T + t
    def idx_pbdis(t):    return off + 2 * T + t
    def idx_Eb(t):       return off + 3 * T + t
    def idx_pev(t):      return off + 4 * T + t
    def idx_scap(t):     return off + 5 * T + t
    def idx_qt(t):       return off + 6 * T + t
    def idx_pem(t):      return off + 7 * T + t
    def idx_qh(h):       return b2 + h
    idx_K = b2 + H
    gamma_start = b2 + H + 1
    def idx_gamma(e):    return gamma_start + e
    def idx_pveh(sidx):  return n_base + sidx

    # ---- Objective P_base, d_ev, q ----
    P_base = np.zeros((n_base, n_base), dtype=np.float64)
    q = np.zeros(n, dtype=np.float64)

    def add_quad_b(i: int, j: int, coef: float):
        c = float(coef)
        if c == 0.0:
            return
        if i == j:
            P_base[i, i] += 2.0 * c
        else:
            P_base[i, j] += c
            P_base[j, i] += c

    # Battery terms
    kappa = float(opt["kappa_pb"])
    if kappa != 0.0:
        c = ab * kappa
        for t in range(T):
            i, j = idx_pbch(t), idx_pbdis(t)
            add_quad_b(i, i, c); add_quad_b(j, j, c); add_quad_b(i, j, 2.0 * c)
    omega_end = float(opt["omega_end"])
    E_b_ini = float(opt["E_b0"])
    if omega_end != 0.0:
        i_ET = idx_Eb(T - 1)
        add_quad_b(i_ET, i_ET, ab * (omega_end / 2.0))
        q[i_ET] += ab * (-omega_end) * E_b_ini
    lam_b_ramp = float(opt.get("lambda_b_ramp", 0.0))
    if lam_b_ramp > 0.0:
        lb = ab * lam_b_ramp
        for t in range(1, T):
            for fidx in (idx_pbdis, idx_pbch):
                i1, i2 = fidx(t), fidx(t - 1)
                add_quad_b(i1, i1, lb); add_quad_b(i2, i2, lb); add_quad_b(i1, i2, -2.0 * lb)
    eps_bcd = float(opt["eps_bcd"])
    if eps_bcd != 0.0:
        for t in range(T):
            add_quad_b(idx_pbch(t), idx_pbch(t), ab * eps_bcd)
            add_quad_b(idx_pbdis(t), idx_pbdis(t), ab * eps_bcd)

    # EV terms (normalized explicitly by positive-demand count n_dem)
    c_gamma = float(opt["c_gamma"])
    if c_gamma != 0.0:
        cg = ae * c_gamma / float(n_dem)
        for e in range(n_max):
            if veh_has_demand[e]:
                ig = idx_gamma(e)
                add_quad_b(ig, ig, cg)
                q[ig] += -2.0 * cg
    lam_ev_ramp = float(opt["lambda_ev_ramp"])
    if lam_ev_ramp > 0.0:
        le = ae * lam_ev_ramp / float(n_dem)
        for t in range(T - 1):
            i1, i2 = idx_pev(t), idx_pev(t + 1)
            add_quad_b(i1, i1, le); add_quad_b(i2, i2, le); add_quad_b(i1, i2, -2.0 * le)
    eps_ev = float(opt["eps_EV"])
    if eps_ev != 0.0:
        for t in range(T):
            add_quad_b(idx_pev(t), idx_pev(t), ae * eps_ev)

    # Grid terms + built-in VOLL emergency slack p_em (Fix 3)
    c_shed = float(costs["c_shed"])
    c_curt = float(costs["c_curt"])
    for t in range(T):
        q[idx_qt(t)] += ag * dt * float(c_DA[t])
        q[idx_pcurt(t)] += ag * dt * c_curt
        q[idx_pem(t)] += ag * dt * float(c_em_eur_kwh)
        add_quad_b(idx_pem(t), idx_pem(t), ag * float(eps_em_quad))
    for k in range(n_shed):
        q[idx_pshed(k)] += ag * dt * c_shed
        add_quad_b(idx_pshed(k), idx_pshed(k), ag * float(opt["eps_shed"]))

    c_dev = float(opt["c_dev"])
    if c_dev != 0.0:
        c = ag * c_dev
        for t in range(T):
            ipg, iqt = idx_pg(t), idx_qt(t)
            add_quad_b(ipg, ipg, c); add_quad_b(iqt, iqt, c); add_quad_b(ipg, iqt, -2.0 * c)
    q[idx_K] += ag * float(opt["c_cap"])
    c_exc = float(opt["c_exc"])
    for t in range(T):
        add_quad_b(idx_scap(t), idx_scap(t), ag * c_exc)
    c_ramp = float(opt["c_ramp"])
    if c_ramp > 0.0:
        cr = ag * c_ramp
        for t in range(T - 1):
            i1, i2 = idx_pg(t), idx_pg(t + 1)
            add_quad_b(i1, i1, cr); add_quad_b(i2, i2, cr); add_quad_b(i1, i2, -2.0 * cr)
    for t in range(T):
        add_quad_b(idx_pg(t), idx_pg(t), ag * float(opt["eps_g"]))
        add_quad_b(idx_qt(t), idx_qt(t), ag * float(opt["eps_q"]))
        add_quad_b(idx_pcurt(t), idx_pcurt(t), ag * float(opt["eps_curt"]))
    add_quad_b(idx_K, idx_K, ag * float(opt["eps_K"]))

    sigma_reg = float(opt["sigma_reg"])
    P_base += sigma_reg * np.eye(n_base, dtype=np.float64)
    P_base = 0.5 * (P_base + P_base.T)

    d_ev = np.full(n_slots, 2.0 * ae * float(eps_ev_veh) + sigma_reg, dtype=np.float64)
    P_sp = sparse.block_diag([sparse.csc_matrix(P_base), sparse.diags(d_ev, format="csc")], format="csc")
    P_sp.eliminate_zeros()
    P_sp.sort_indices()

    # ---- Equalities A x = b0 + B xi ----
    A_r, A_c, A_v = [], [], []
    b0_list: List[float] = []
    B_r, B_c, B_v = [], [], []
    eq_row = 0

    def add_eq(entries: List[Tuple[int, float]], rhs0: float, b_ent: List[Tuple[int, float]] = ()):
        nonlocal eq_row
        for col, val in entries:
            A_r.append(eq_row); A_c.append(col); A_v.append(val)
        b0_list.append(float(rhs0))
        for col, val in b_ent:
            B_r.append(eq_row); B_c.append(col); B_v.append(val)
        eq_row += 1

    # (1) Power balance with built-in p_em[t] and active-only p_shed[t]
    for t in range(T):
        ent = [
            (idx_pbdis(t), 1.0), (idx_pg(t), 1.0), (idx_pem(t), 1.0),
            (idx_pev(t), -1.0), (idx_pbch(t), -1.0), (idx_pcurt(t), -1.0),
        ]
        if t in t_to_shed_idx:
            ent.append((idx_pshed(t_to_shed_idx[t]), 1.0))
        add_eq(ent, 0.0, [(t, 1.0), (T + t, -1.0)])

    # (2) Battery energy balance
    eta_ch = float(opt["eta_b_ch"])
    eta_dis = float(opt["eta_b_dis"])
    for t in range(T):
        ent = [(idx_Eb(t), 1.0), (idx_pbch(t), -eta_ch * dt), (idx_pbdis(t), (1.0 / eta_dis) * dt)]
        if t == 0:
            add_eq(ent, E_b_ini)
        else:
            ent.append((idx_Eb(t - 1), -1.0))
            add_eq(ent, 0.0)

    # (3) Baseline link q_t = S q_h
    for t in range(T):
        add_eq([(idx_qt(t), 1.0), (idx_qh(t // 6), -1.0)], 0.0)

    # (4) Aggregate EV power link
    for t in range(T):
        ent = [(idx_pev(t), 1.0)]
        for sidx in t_to_slot_indices[t]:
            ent.append((idx_pveh(sidx), -1.0))
        add_eq(ent, 0.0)

    # (5) Per-vehicle exact energy conservation
    for e in range(n_max):
        if veh_has_demand[e]:
            ent = [(idx_pveh(sidx), dt) for sidx in ev_to_slot_indices[e]]
            ent.append((idx_gamma(e), -float(R_e_feas_AC[e])))
            add_eq(ent, 0.0)
        elif e < n_eff:
            add_eq([(idx_gamma(e), 1.0)], 1.0)
        else:
            add_eq([(idx_gamma(e), 1.0)], 0.0)

    p_eq = eq_row
    assert p_eq == 4 * T + n_max
    A_sp = sparse.csr_matrix((A_v, (A_r, A_c)), shape=(p_eq, n), dtype=np.float64)
    A_sp.eliminate_zeros(); A_sp.sort_indices()
    b0 = np.array(b0_list, dtype=np.float64)
    B_sp = sparse.csr_matrix((B_v, (B_r, B_c)), shape=(p_eq, d_xi), dtype=np.float64)

    # ---- Inequalities G x <= h0 + H xi ----
    G_r, G_c, G_v = [], [], []
    h0_list: List[float] = []
    H_r, H_c, H_v = [], [], []
    in_row = 0

    def add_in(entries: List[Tuple[int, float]], rhs0: float, h_ent: List[Tuple[int, float]] = ()):
        nonlocal in_row
        for col, val in entries:
            G_r.append(in_row); G_c.append(col); G_v.append(val)
        h0_list.append(float(rhs0))
        for col, val in h_ent:
            H_r.append(in_row); H_c.append(col); H_v.append(val)
        in_row += 1

    # Shared block (cross-day aligned)
    for t in range(T):
        add_in([(idx_pcurt(t), -1.0)], 0.0)
        add_in([(idx_pcurt(t), 1.0)], 0.0, [(T + t, 1.0)])
    for k, t in enumerate(shed_active_slots):
        add_in([(idx_pshed(k), -1.0)], 0.0)
        if h_shed[t] > 0.0:
            add_in([(idx_pshed(k), 1.0)], 0.0, [(t, float(h_shed[t]))])
        else:
            add_in([(idx_pshed(k), 1.0)], 0.0)
    for t in range(T):
        add_in([(idx_pg(t), -1.0)], 0.0)
        add_in([(idx_pg(t), 1.0)], p_g_max)
    for t in range(T):
        add_in([(idx_pg(t), 1.0), (idx_K, -1.0), (idx_scap(t), -1.0)], 0.0)
        add_in([(idx_scap(t), -1.0)], 0.0)
    p_b_max = float(opt["p_b_max"])
    for t in range(T):
        add_in([(idx_pbch(t), -1.0)], 0.0)
        add_in([(idx_pbch(t), 1.0)], p_b_max)
        add_in([(idx_pbdis(t), -1.0)], 0.0)
        add_in([(idx_pbdis(t), 1.0)], p_b_max)
    E_b_min, E_b_max = float(opt["E_b_min"]), float(opt["E_b_max"])
    for t in range(T):
        add_in([(idx_Eb(t), -1.0)], -E_b_min)
        add_in([(idx_Eb(t), 1.0)], E_b_max)
    add_in([(idx_Eb(T - 1), -1.0)], -E_b_ini)
    for h in range(H):
        add_in([(idx_qh(h), -1.0)], 0.0)
        add_in([(idx_qh(h), 1.0), (idx_K, -1.0)], 0.0)
    add_in([(idx_K, -1.0)], 0.0)
    add_in([(idx_K, 1.0)], p_g_max)
    for t in range(T):
        add_in([(idx_pem(t), -1.0)], 0.0)

    m_shared = in_row
    expected_m_shared = M_SHARED_V4_REDUND if keep_zero_shed_vars else M_SHARED_V4_DERED
    assert m_shared == expected_m_shared, f"m_shared={m_shared} != {expected_m_shared}"

    # Day-specific gamma_e bounds (base variables only)
    for e in range(n_max):
        if veh_has_demand[e]:
            add_in([(idx_gamma(e), -1.0)], -g_min)
            add_in([(idx_gamma(e), 1.0)], 1.0)
    m_base = in_row

    # Day-specific per-vehicle slot power box bounds: 0 <= p_{e,t} <= p_max_e * (l_{e,t} / dt)
    for sidx in range(n_slots):
        add_in([(idx_pveh(sidx), -1.0)], 0.0)
        add_in([(idx_pveh(sidx), 1.0)], float(slot_p_upper[sidx]))

    m_in = in_row
    assert m_base + 2 * n_slots == m_in
    G_sp = sparse.csr_matrix((G_v, (G_r, G_c)), shape=(m_in, n), dtype=np.float64)
    G_sp.eliminate_zeros(); G_sp.sort_indices()
    h0 = np.array(h0_list, dtype=np.float64)
    H_sp = sparse.csr_matrix((H_v, (H_r, H_c)), shape=(m_in, d_xi), dtype=np.float64)

    # Anchor R (45 x n) and M (45 x 45)
    p_anchor = 1 + H + n_max
    R = np.zeros((p_anchor, n), dtype=np.float64)
    R[0, idx_K] = 1.0
    for h in range(H):
        R[1 + h, idx_qh(h)] = 1.0
    for e in range(n_max):
        R[1 + H + e, idx_gamma(e)] = 1.0
    M = np.zeros((p_anchor, p_anchor), dtype=np.float64)
    M[0, 0] = float(opt["mu_K_lock"])
    for h in range(H):
        M[1 + h, 1 + h] = float(opt["mu_q_lock"])
    for e in range(n_max):
        M[1 + H + e, 1 + H + e] = float(opt["mu_gamma_lock"])
    RM = R.T @ M
    P_soft_sp = (P_sp + sparse.csc_matrix(RM @ R)).tocsc()
    P_soft_sp.eliminate_zeros(); P_soft_sp.sort_indices()

    meta = {
        "T": T, "H": H, "n_max": n_max, "dt": dt,
        "n_present": n_eff, "n_eff": n_eff, "n_dem": n_dem,
        "keep_zero_shed_vars": bool(keep_zero_shed_vars),
        "shed_active_slots": shed_active_slots,
        "p_g_max": p_g_max, "g_min": g_min, "eps_ev_veh": float(eps_ev_veh),
        "c_em_eur_kwh": float(c_em_eur_kwh), "eps_em_quad": float(eps_em_quad),
        "c_DA": c_DA.copy(), "h_shed": h_shed.copy(),
        "e_ids": e_ids.copy(), "a_h": a_h.copy(), "d_h": d_h.copy(),
        "m_e": m_e.copy(), "veh_has_demand": veh_has_demand.copy(),
        "R_e_req_AC": R_e_req_AC.copy(),
        "W_e_window_AC": W_e_window_AC.copy(),
        "R_e_feas_AC": R_e_feas_AC.copy(),
        "pmax_e": pmax_e.copy(), "E_ini": E_ini.copy(), "E_tar": E_tar.copy(),
        "cap_e": cap_e.copy(), "eta_ev": eta_ev.copy(),
        "slot_map": slot_map,
        "slot_p_upper": np.array(slot_p_upper, dtype=np.float64),
        "ev_to_slot_indices": ev_to_slot_indices,
        "t_to_slot_indices": t_to_slot_indices,
        "opt_effective": opt, "costs_effective": costs,
    }

    sqp = SparseQPV4(
        n=n, n_base=n_base, n_slots=n_slots, p_eq=p_eq,
        m_in=m_in, m_shared=m_shared, m_base=m_base,
        P_base=P_base, d_ev=d_ev, P_sp=P_sp, P_soft_sp=P_soft_sp,
        q=q, A_sp=A_sp, b0=b0, B_sp=B_sp,
        G_sp=G_sp, h0=h0, H_sp=H_sp, R=R, M=M, RM=RM, meta=meta,
    )
    sqp.get_keys()
    return sqp


# ==============================================================================
# Gurobi Matrix-API Solvers (with DualReductions=0 Disambiguation)
# ==============================================================================

def _solve_gurobi_once_v4(
    P_sp: sparse.csc_matrix,
    q: np.ndarray,
    A_sp: sparse.csr_matrix,
    b: np.ndarray,
    G_sp: sparse.csr_matrix,
    h: np.ndarray,
    need_duals: bool = True,
    dual_reductions: int = 1,
) -> Dict[str, Any]:
    n = P_sp.shape[0]
    m_eq = A_sp.shape[0]
    m_in = G_sp.shape[0]
    model = gp.Model()
    try:
        model.Params.OutputFlag = 0
        model.Params.Method = 2
        model.Params.Crossover = 1
        model.Params.OptimalityTol = 1e-8
        model.Params.FeasibilityTol = 1e-8
        model.Params.BarConvTol = 1e-10
        model.Params.DualReductions = int(dual_reductions)
        model.Params.Threads = GUROBI_THREADS

        x = model.addMVar(shape=n, lb=-GRB.INFINITY, ub=GRB.INFINITY)
        model.setMObjective(0.5 * P_sp, q, 0.0, None, None, x, GRB.MINIMIZE)
        if m_eq > 0:
            model.addMConstr(A_sp, x, GRB.EQUAL, b)
        c_in = model.addMConstr(G_sp, x, GRB.LESS_EQUAL, h) if m_in > 0 else None
        model.optimize()
        st = int(model.Status)
        if st != GRB.OPTIMAL:
            return {"status": "failed", "gurobi_status": st}

        x_sol = np.asarray(x.X, dtype=np.float64)
        out: Dict[str, Any] = {
            "status": "optimal",
            "gurobi_status": st,
            "x": x_sol,
            "obj": float(model.ObjVal),
        }
        if need_duals and c_in is not None:
            out["mu"] = np.maximum(-np.asarray(c_in.Pi, dtype=np.float64), 0.0)
            out["slack"] = np.maximum(h - (G_sp @ x_sol), 0.0)
        return out
    finally:
        model.dispose()


def solve_sparse_qp_gurobi_v4(
    P_sp: sparse.csc_matrix,
    q: np.ndarray,
    A_sp: sparse.csr_matrix,
    b: np.ndarray,
    G_sp: sparse.csr_matrix,
    h: np.ndarray,
    need_duals: bool = True,
    dual_reductions_retry: bool = True,
) -> Dict[str, Any]:
    res = _solve_gurobi_once_v4(P_sp, q, A_sp, b, G_sp, h, need_duals=need_duals, dual_reductions=1)
    if res["status"] == "optimal":
        res["disambiguated_status"] = int(GRB.OPTIMAL)
        return res
    init_st = int(res["gurobi_status"])
    if dual_reductions_retry:
        res2 = _solve_gurobi_once_v4(P_sp, q, A_sp, b, G_sp, h, need_duals=need_duals, dual_reductions=0)
        if res2["status"] == "optimal":
            res2["initial_status"] = init_st
            res2["disambiguated_status"] = int(GRB.OPTIMAL)
            return res2
        res["disambiguated_status"] = int(res2["gurobi_status"])
    else:
        res["disambiguated_status"] = init_st
    return res


def solve_pred_and_soft_fast_v5(
    sqp: SparseQPV4,
    xi_hat: np.ndarray,
    xi_true: np.ndarray,
    F_perf: float,
    need_pred_duals: bool = True,
) -> Dict[str, Any]:
    """Unified permanently-feasible Pred + Soft-Recourse solve with EXACT attempt & timing accounting."""
    b_pred, h_pred = sqp.rhs(xi_hat)
    tp0 = time.perf_counter()
    sol_pred = solve_sparse_qp_gurobi_v4(
        sqp.P_sp, sqp.q, sqp.A_sp, b_pred, sqp.G_sp, h_pred,
        need_duals=need_pred_duals, dual_reductions_retry=True,
    )
    gurobi_pred_ms = (time.perf_counter() - tp0) * 1000.0
    if sol_pred["status"] != "optimal":
        return {
            "valid": False,
            "reason": f"pred_failed_st{sol_pred['disambiguated_status']}",
            "gurobi_status": int(sol_pred["gurobi_status"]),
            "disambiguated_status": int(sol_pred["disambiguated_status"]),
            "attempted_pred": 1,
            "attempted_recourse": 0,
            "gurobi_pred_ms": float(gurobi_pred_ms),
            "gurobi_recourse_ms": 0.0,
        }

    r_hat = sqp.R @ sol_pred["x"]
    q_soft = sqp.q - sqp.RM @ r_hat
    const_soft = 0.5 * float(r_hat @ (sqp.M @ r_hat))

    b_true, h_true = sqp.rhs(xi_true)
    tr0 = time.perf_counter()
    sol_soft = solve_sparse_qp_gurobi_v4(
        sqp.P_soft_sp, q_soft, sqp.A_sp, b_true, sqp.G_sp, h_true,
        need_duals=False, dual_reductions_retry=True,
    )
    gurobi_rec_ms = (time.perf_counter() - tr0) * 1000.0
    if sol_soft["status"] != "optimal":
        return {
            "valid": False,
            "reason": f"soft_failed_st{sol_soft['disambiguated_status']}",
            "gurobi_status": int(sol_soft["gurobi_status"]),
            "disambiguated_status": int(sol_soft["disambiguated_status"]),
            "attempted_pred": 1,
            "attempted_recourse": 1,
            "gurobi_pred_ms": float(gurobi_pred_ms),
            "gurobi_recourse_ms": float(gurobi_rec_ms),
        }

    F_soft = float(sol_soft["obj"]) + const_soft
    regret = max(0.0, F_soft - float(F_perf))
    g_r = -sqp.M @ (sqp.R @ sol_soft["x"] - r_hat)

    out: Dict[str, Any] = {
        "valid": True,
        "regret": regret,
        "F_soft": F_soft,
        "F_perf": float(F_perf),
        "r_hat": r_hat,
        "g_r": g_r,
        "x_pred": sol_pred["x"],
        "x_soft": sol_soft["x"],
        "attempted_pred": 1,
        "attempted_recourse": 1,
        "gurobi_pred_ms": float(gurobi_pred_ms),
        "gurobi_recourse_ms": float(gurobi_rec_ms),
    }
    if need_pred_duals:
        out["slack_pred"] = sol_pred["slack"]
        out["mu_pred"] = sol_pred["mu"]
    else:
        out["slack_pred"] = np.maximum(h_pred - (sqp.G_sp @ sol_pred["x"]), 0.0)
        out["mu_pred"] = None
    return out


solve_pred_and_soft_fast_v4 = solve_pred_and_soft_fast_v5


# ==============================================================================
# Memory-Compact Block-Schur Equality Operator & Exact EV-Slot Elimination
# ==============================================================================

class BaseTemplateCacheV4:
    """Memory-compact cache sharing P_base_inv & Pinv_Afix_T across days (~3 GB RAM/proc)."""
    def __init__(self, ridge: float = 1e-12):
        self.ridge = float(ridge)
        self._cache: Dict[bytes, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_base_ops_compact(
        self,
        P_base: np.ndarray,
        A_base_sp: sparse.csr_matrix,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_fixed = 4 * T_STEPS
        h = hashlib.sha256()
        h.update(str(P_base.shape).encode("ascii"))
        h.update(np.ascontiguousarray(P_base, dtype=np.float64).tobytes())
        kbytes = h.digest()

        if kbytes not in self._cache:
            n_base = P_base.shape[0]
            cb, lb = linalg.cho_factor(P_base + self.ridge * np.eye(n_base), lower=True, check_finite=False)
            P_base_inv = linalg.cho_solve((cb, lb), np.eye(n_base), check_finite=False)
            A_fix = A_base_sp[:n_fixed, :].tocsr()
            Pinv_Afix_T = P_base_inv @ A_fix.T.toarray()
            S_fix = A_fix @ Pinv_Afix_T
            self._cache[kbytes] = (P_base_inv, Pinv_Afix_T, S_fix)

        P_base_inv, Pinv_Afix_T, S_fix = self._cache[kbytes]
        p_eq = A_base_sp.shape[0]
        A_tail = A_base_sp[n_fixed:, :].tocsr()
        Pinv_Atail_T = P_base_inv @ A_tail.T.toarray()

        S_base = np.empty((p_eq, p_eq), dtype=np.float64)
        S_base[:n_fixed, :n_fixed] = S_fix
        S_ft = A_base_sp[:n_fixed, :] @ Pinv_Atail_T
        S_base[:n_fixed, n_fixed:] = S_ft
        S_base[n_fixed:, :n_fixed] = S_ft.T
        S_base[n_fixed:, n_fixed:] = A_tail @ Pinv_Atail_T
        S_base = 0.5 * (S_base + S_base.T)
        return P_base_inv, Pinv_Afix_T, Pinv_Atail_T, S_base


class DayEqualityContextV4:
    def __init__(
        self,
        sqp: SparseQPV4,
        template_cache: BaseTemplateCacheV4,
        ridge: float = 1e-12,
    ):
        self.n_base = sqp.n_base
        self.n_slots = sqp.n_slots
        self.p_eq = sqp.p_eq
        self.m_base = sqp.m_base
        self.ridge = float(ridge)

        self.A_base_sp = sqp.A_sp[:, :self.n_base].tocsr()
        self.A_ev_sp = sqp.A_sp[:, self.n_base:].tocsr()
        self.d_ev = sqp.d_ev
        self.d_ev_inv = 1.0 / (self.d_ev + self.ridge)

        P_b = sqp.P_base if sqp.P_base is not None else sqp.P_sp[:self.n_base, :self.n_base].toarray()
        self.P_base_inv, self.Pinv_Afix_T, self.Pinv_Atail_T, self.S_base = template_cache.get_base_ops_compact(
            P_b, self.A_base_sp,
        )
        # Drop dense per-day P_base once cached
        sqp.P_base = None

        if self.n_slots > 0:
            A_ev_sc = self.A_ev_sp.multiply(self.d_ev_inv[None, :])
            S_eq = self.S_base + (A_ev_sc @ self.A_ev_sp.T).toarray()
        else:
            S_eq = self.S_base.copy()
        S_eq = 0.5 * (S_eq + S_eq.T)
        self._cs, self._lows = linalg.cho_factor(S_eq + 1e-12 * np.eye(self.p_eq), lower=True, check_finite=False)

    def apply_Pinv_AB_T(self, Y: np.ndarray) -> np.ndarray:
        n_fixed = 4 * T_STEPS
        if Y.ndim == 1:
            return self.Pinv_Afix_T @ Y[:n_fixed] + self.Pinv_Atail_T @ Y[n_fixed:]
        return self.Pinv_Afix_T @ Y[:n_fixed, :] + self.Pinv_Atail_T @ Y[n_fixed:, :]

    def apply_G_Pinv_AB_T(self, G_sub: sparse.csr_matrix) -> np.ndarray:
        return np.hstack([G_sub @ self.Pinv_Afix_T, G_sub @ self.Pinv_Atail_T])

    def compute_exact_sdiag(self, G_sp: sparse.csr_matrix) -> np.ndarray:
        m = G_sp.shape[0]
        G_b = G_sp[:, :self.n_base].tocsr()
        G_e = G_sp[:, self.n_base:].tocsr()

        t1 = np.zeros(m, dtype=np.float64)
        nz_b = np.where(np.diff(G_b.indptr) > 0)[0]
        if nz_b.size > 0:
            Gb_nz = G_b[nz_b, :]
            Gb_Pinv = Gb_nz @ self.P_base_inv
            t1[nz_b] += np.asarray(Gb_nz.multiply(Gb_Pinv).sum(axis=1)).ravel()
        if self.n_slots > 0:
            nz_e = np.where(np.diff(G_e.indptr) > 0)[0]
            if nz_e.size > 0:
                Ge_nz = G_e[nz_e, :]
                t1[nz_e] += np.asarray(Ge_nz.multiply(Ge_nz).multiply(self.d_ev_inv[None, :]).sum(axis=1)).ravel()

        APinv_Gt = np.zeros((self.p_eq, m), dtype=np.float64)
        if nz_b.size > 0:
            APinv_Gt[:, nz_b] += self.apply_G_Pinv_AB_T(G_b[nz_b, :]).T
        if self.n_slots > 0 and nz_e.size > 0:
            A_ev_sc = self.A_ev_sp.multiply(self.d_ev_inv[None, :])
            APinv_Gt[:, nz_e] += (A_ev_sc @ G_e[nz_e, :].T).toarray()

        Z = linalg.solve_triangular(self._cs, APinv_Gt, lower=self._lows, check_finite=False)
        return np.maximum(t1 - np.sum(Z * Z, axis=0), 0.0)


def solve_soft_schur_ev_elim_v4(
    ctx: DayEqualityContextV4,
    sqp: SparseQPV4,
    pi: np.ndarray,
    u: np.ndarray,
    schur_diag: np.ndarray,
    rho: float = 1.0,
    eps_cut: float = 1e-3,
    jitter: float = 1e-10,
    extra_diag_damp: float = 0.0,
    compute_cond: bool = False,
    compute_active_rank: bool = False,
) -> Dict[str, Any]:
    """Exact EV-slot diagonal elimination Soft Schur solver for v4."""
    n_base = ctx.n_base
    n_slots = ctx.n_slots
    p_eq = ctx.p_eq
    m_base = ctx.m_base
    m_in = sqp.m_in

    u_b = np.asarray(u[:n_base], dtype=np.float64)
    pi = np.clip(np.asarray(pi, dtype=np.float64).reshape(-1), 0.0, 1.0)
    valid_curv = schur_diag > 1e-12
    n_zero_curv = int(np.sum(~valid_curv))

    # 1) Eliminate all 2*n_slots EV-slot box constraints into d_eff_inv
    if n_slots > 0:
        pi_ev = pi[m_base:]
        s0_ev = schur_diag[m_base:]
        cand_ev = (pi_ev > eps_cut) & (s0_ev > 1e-12)
        dreg_ev = rho * s0_ev * (1.0 - pi_ev) + (jitter + extra_diag_damp) * np.maximum(s0_ev, 1e-8)
        w_ev = np.where(cand_ev, pi_ev / np.maximum(dreg_ev, 1e-30), 0.0)
        w_slot = w_ev[0::2] + w_ev[1::2]
        d_eff_inv = 1.0 / (ctx.d_ev + ctx.ridge + w_slot)
        A_ev_sc = ctx.A_ev_sp.multiply(d_eff_inv[None, :])
        S_eq_eff = ctx.S_base + (A_ev_sc @ ctx.A_ev_sp.T).toarray()
        n_cand_ev = int(np.sum(cand_ev))
    else:
        S_eq_eff = ctx.S_base.copy()
        n_cand_ev = 0

    S_eq_eff = 0.5 * (S_eq_eff + S_eq_eff.T)
    cs_eff, low_eff = linalg.cho_factor(S_eq_eff + 1e-12 * np.eye(p_eq), lower=True, check_finite=False)

    # 2) Base-only Soft Schur (rows 0..m_base-1)
    pi_b = pi[:m_base]
    s0_b = schur_diag[:m_base]
    cand_b = np.where((pi_b > eps_cut) & (s0_b > 1e-12))[0]

    n_cand_total = int(cand_b.size + n_cand_ev)
    n_u_strict = int(np.sum((pi > 1e-9) & (pi < 1.0 - 1e-9) & valid_curv))
    n_ambig_mid = int(np.sum((pi > 0.05) & (pi < 0.95) & valid_curv))

    W_u = ctx.P_base_inv @ u_b
    LA_u = linalg.cho_solve((cs_eff, low_eff), ctx.A_base_sp @ W_u, check_finite=False)
    PA_u = W_u - ctx.apply_Pinv_AB_T(LA_u)

    alpha_nu_full = np.zeros(m_in, dtype=np.float64)
    cond_M = 1.0
    cond_M_norm = 1.0
    eig_min_raw = float("nan")
    eig_max_raw = float("nan")
    eig_min_norm = float("nan")
    eig_max_norm = float("nan")
    gram_eig_min_norm = float("nan")
    gram_rank_deficit = 0
    chol_damp_used = 0.0

    if cand_b.size > 0:
        Gcb = sqp.G_sp[cand_b, :n_base].tocsr()
        pi_c = pi_b[cand_b]
        sqrt_pi = np.sqrt(pi_c)
        s0_c = s0_b[cand_b]

        Gb_Pinv = Gcb @ ctx.P_base_inv
        Gram = Gb_Pinv @ Gcb.T
        APinv_Gct = ctx.apply_G_Pinv_AB_T(Gcb).T
        Z_b = linalg.solve_triangular(cs_eff, APinv_Gct, lower=low_eff, check_finite=False)
        Gram -= Z_b.T @ Z_b
        Gram = 0.5 * (Gram + Gram.T)

        M_soft = (sqrt_pi[:, None] * Gram) * sqrt_pi[None, :]
        diag_reg = rho * s0_c * (1.0 - pi_c) + (jitter + extra_diag_damp) * np.maximum(s0_c, 1e-8)
        M_soft[np.diag_indices_from(M_soft)] += diag_reg

        rhs = sqrt_pi * (Gcb @ PA_u)
        alpha_tilde = None
        for damp_mul in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
            M_try = M_soft.copy()
            if damp_mul > 0.0:
                M_try[np.diag_indices_from(M_try)] += damp_mul * np.maximum(s0_c, 1.0)
            try:
                cf, lo = linalg.cho_factor(M_try, lower=True, check_finite=False)
                alpha_tilde = linalg.cho_solve((cf, lo), rhs, check_finite=False)
                if np.all(np.isfinite(alpha_tilde)):
                    chol_damp_used = float(damp_mul)
                    break
            except linalg.LinAlgError:
                continue
        if alpha_tilde is None or not np.all(np.isfinite(alpha_tilde)):
            alpha_tilde, *_ = linalg.lstsq(M_soft, rhs)
            chol_damp_used = -1.0

        alpha_nu_b = sqrt_pi * alpha_tilde
        alpha_nu_full[cand_b] = alpha_nu_b
        alpha_lambda = LA_u - linalg.cho_solve((cs_eff, low_eff), APinv_Gct @ alpha_nu_b, check_finite=False)

        if compute_cond and cand_b.size <= 3000:
            try:
                # Exact UNCLIPPED eigenvalues of M_soft and normalized M_norm!
                ev_r = linalg.eigvalsh(M_soft)
                eig_min_raw = float(ev_r[0])
                eig_max_raw = float(ev_r[-1])
                cond_M = float(eig_max_raw / eig_min_raw) if eig_min_raw > 0.0 else float("inf")

                inv_sqrt_s0 = 1.0 / np.sqrt(np.maximum(s0_c, 1e-12))
                M_norm = (inv_sqrt_s0[:, None] * M_soft) * inv_sqrt_s0[None, :]
                M_norm = 0.5 * (M_norm + M_norm.T)
                ev_n = linalg.eigvalsh(M_norm)
                eig_min_norm = float(ev_n[0])
                eig_max_norm = float(ev_n[-1])
                cond_M_norm = float(eig_max_norm / eig_min_norm) if eig_min_norm > 0.0 else float("inf")

                # Also unregularized normalized Gram spectrum (without jitter/soft diag) for true rank deficit!
                G_norm = (inv_sqrt_s0[:, None] * ((sqrt_pi[:, None] * Gram) * sqrt_pi[None, :])) * inv_sqrt_s0[None, :]
                G_norm = 0.5 * (G_norm + G_norm.T)
                ev_g = linalg.eigvalsh(G_norm)
                gram_eig_min_norm = float(ev_g[0])
                tol_rk = max(G_norm.shape[0] * np.finfo(np.float64).eps * max(float(ev_g[-1]), 1.0), 1e-10)
                gram_rank_deficit = int(np.sum(ev_g <= tol_rk))
            except Exception:
                cond_M = float("nan")
                cond_M_norm = float("nan")
    else:
        alpha_lambda = LA_u

    grad = np.asarray(sqp.B_sp.T @ alpha_lambda, dtype=np.float64).reshape(-1)
    if cand_b.size > 0:
        grad = grad + np.asarray(sqp.H_sp[cand_b, :].T @ alpha_nu_full[cand_b], dtype=np.float64).reshape(-1)

    out: Dict[str, Any] = {
        "grad": grad,
        "alpha_lambda": alpha_lambda,
        "alpha_nu": alpha_nu_full,
        "n_cand": n_cand_total,
        "n_cand_base": int(cand_b.size),
        "n_u_strict": n_u_strict,
        "n_ambig": n_ambig_mid,
        "n_zero_curv": n_zero_curv,
        "chol_damp_used": chol_damp_used,
        "cond_M": cond_M,
        "cond_M_norm": cond_M_norm,
        "eig_min_raw": eig_min_raw,
        "eig_max_raw": eig_max_raw,
        "eig_min_norm": eig_min_norm,
        "eig_max_norm": eig_max_norm,
        "gram_eig_min_norm": gram_eig_min_norm,
        "gram_rank_deficit": gram_rank_deficit,
    }
    if compute_active_rank:
        a1 = np.where((pi >= 1.0 - 1e-9) & valid_curv)[0]
        if a1.size > 0:
            M_rk = sparse.vstack([sqp.A_sp, sqp.G_sp[a1, :]], format="csr").toarray()
            rk = int(np.linalg.matrix_rank(M_rk))
            out["certain_active_count"] = int(a1.size)
            out["certain_active_full_rank"] = rk
            out["certain_active_rows_total"] = int(p_eq + a1.size)
            out["certain_active_rank_deficit"] = int(p_eq + a1.size - rk)
        else:
            out["certain_active_count"] = 0
            out["certain_active_full_rank"] = int(p_eq)
            out["certain_active_rows_total"] = int(p_eq)
            out["certain_active_rank_deficit"] = 0
    return out


# ==============================================================================
# Isolated v4 Oracle & SparseQP Cache (results/probe_v4/cache/)
# ==============================================================================

class MicrogridOracleCacheV4:
    """Isolated v4 cache (NEVER reads or writes v3 caches)."""
    def __init__(
        self,
        model_cfg: Dict[str, Any],
        ts_all: pd.DataFrame,
        ev_all: pd.DataFrame,
        cache_dir: Path,
        eps_ev_veh: float = 1e-4,
        keep_zero_shed_vars: bool = False,
    ):
        self.model_cfg = model_cfg
        self.ts_all = ts_all
        self.ev_all = ev_all
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tag = "redund" if keep_zero_shed_vars else "dered"
        self.sqp_disk_path = self.cache_dir / f"sparse_qps_v4_{tag}.pkl"
        self.oracle_disk_path = self.cache_dir / f"oracle_cache_v4_{tag}.pkl"
        self.eps_ev_veh = float(eps_ev_veh)
        self.keep_zero_shed_vars = bool(keep_zero_shed_vars)

        self.oracle: Dict[str, Dict[str, Any]] = {}
        self._sqp_cache: Dict[str, SparseQPV4] = {}
        self._tpl_cache = BaseTemplateCacheV4(ridge=1e-12)
        self._eq_cache: Dict[str, DayEqualityContextV4] = {}
        self._sdiag_cache: Dict[str, np.ndarray] = {}
        self._ev_by_date = {str(k): g.copy() for k, g in ev_all.groupby("date")}
        self._ts_by_date = {d.isoformat(): g.copy() for d, g in ts_all.groupby(ts_all.index.date)}

    def get_qp(self, day_id: str) -> Optional[SparseQPV4]:
        if day_id in self._sqp_cache:
            return self._sqp_cache[day_id]
        day_df = self._ts_by_date.get(day_id)
        if day_df is None or len(day_df) < T_STEPS:
            return None
        ev_df = self._ev_by_date.get(day_id)
        sqp = build_microgrid_qp_v4(
            self.model_cfg, day_df.iloc[:T_STEPS], ev_df,
            eps_ev_veh=self.eps_ev_veh,
            keep_zero_shed_vars=self.keep_zero_shed_vars,
        )
        self._sqp_cache[day_id] = sqp
        return sqp

    def get_eq_and_sdiag(self, day_id: str, sqp: Optional[SparseQPV4] = None) -> Tuple[DayEqualityContextV4, np.ndarray]:
        if day_id in self._eq_cache and day_id in self._sdiag_cache:
            return self._eq_cache[day_id], self._sdiag_cache[day_id]
        if sqp is None:
            sqp = self.get_qp(day_id)
            assert sqp is not None, f"Missing QP for {day_id}"
        ctx = DayEqualityContextV4(sqp, self._tpl_cache, ridge=1e-12)
        if day_id not in self._sdiag_cache:
            self._sdiag_cache[day_id] = ctx.compute_exact_sdiag(sqp.G_sp)
        self._eq_cache[day_id] = ctx
        return ctx, self._sdiag_cache[day_id]

    def preload_all(self, day_ids: List[str]) -> None:
        if self.sqp_disk_path.exists() and not self._sqp_cache:
            t0 = time.perf_counter()
            with open(self.sqp_disk_path, "rb") as f:
                loaded = pickle.load(f)
            for _sqp in loaded["sqps"].values():
                _sqp.P_base = None
            self._sqp_cache.update(loaded["sqps"])
            if "sdiags" in loaded:
                self._sdiag_cache.update(loaded["sdiags"])
            print(f"[SparseQPCacheV4] Loaded {len(self._sqp_cache)} days from {self.sqp_disk_path.name} ({time.perf_counter()-t0:.1f}s)")

        missing_sqp = [d for d in day_ids if d not in self._sqp_cache]
        missing_sd = [d for d in day_ids if d not in self._sdiag_cache]
        if not missing_sqp and not missing_sd:
            return

        t0 = time.perf_counter()
        for d in missing_sqp:
            self.get_qp(d)
        for d in missing_sd:
            sqp = self.get_qp(d)
            if sqp is not None:
                self.get_eq_and_sdiag(d, sqp)
        tmp = self.sqp_disk_path.with_name(f"{self.sqp_disk_path.name}.tmp.{os.getpid()}")
        with open(tmp, "wb") as f:
            pickle.dump({"sqps": self._sqp_cache, "sdiags": self._sdiag_cache}, f)
        try:
            os.replace(tmp, self.sqp_disk_path)
        except OSError:
            tmp.unlink(missing_ok=True)
        print(f"[SparseQPCacheV4] Built & saved {len(self._sqp_cache)} days ({time.perf_counter()-t0:.1f}s)")

    def load_or_build_oracle(self, day_ids: List[str]) -> None:
        if self.oracle_disk_path.exists() and not self.oracle:
            with open(self.oracle_disk_path, "rb") as f:
                self.oracle = pickle.load(f)
        missing = [d for d in day_ids if d not in self.oracle]
        if not missing:
            return

        print(f"[OracleCacheV4] Solving unified VOLL Oracle QPs for {len(missing)} days (expecting 100% OPTIMAL)...")
        t0 = time.perf_counter()
        n_done = 0
        for did in missing:
            sqp = self.get_qp(did)
            assert sqp is not None, f"Missing day_df for {did}"
            day_df = self._ts_by_date[did].iloc[:T_STEPS]
            xi_true = np.concatenate([
                day_df["L_t"].to_numpy(dtype=np.float64),
                day_df["p_pv"].to_numpy(dtype=np.float64),
            ])
            b_t, h_t = sqp.rhs(xi_true)
            sol = solve_sparse_qp_gurobi_v4(
                sqp.P_sp, sqp.q, sqp.A_sp, b_t, sqp.G_sp, h_t,
                need_duals=True, dual_reductions_retry=True,
            )
            assert sol["status"] == "optimal", f"Unified VOLL Oracle FAILED on {did}: status={sol}"

            sx = sqp.split_x(sol["x"])
            ev_df = self._ev_by_date.get(did)
            ext_aud = verify_ev_continuous_timestamps(ev_df, sqp.meta["slot_map"], sx["p_slots"])
            assert ext_aud["passed"], f"External EV continuous timestamp audit FAILED on {did}: {ext_aud}"

            _, sdiag = self.get_eq_and_sdiag(did, sqp)
            act_perf = hard_pear_active_set(sol["slack"], sol["mu"], sdiag, scale_normalized=True)
            act_tol_perf = (sol["slack"] <= 1e-6).astype(np.float64)
            em_kwh = float(DT_H * np.sum(np.maximum(sx["p_em"], 0.0)))
            self.oracle[did] = {
                "F_perf": float(sol["obj"]),
                "x_perf": sol["x"].astype(np.float64),
                "xi_true": xi_true.astype(np.float64),
                "act_perf": act_perf.astype(np.uint8),
                "act_tol_perf": act_tol_perf.astype(np.uint8),
                "slack_perf": sol["slack"].astype(np.float32),
                "mu_perf": sol["mu"].astype(np.float32),
                "em_kwh": em_kwh,
                "max_p_em_kw": float(np.max(np.maximum(sx["p_em"], 0.0))),
                "shed_kwh": float(DT_H * np.sum(sx["p_shed"])),
                "curt_kwh": float(DT_H * np.sum(sx["p_curt"])),
                "ev_ext_audit_summary": {k: v for k, v in ext_aud.items() if k != "per_vehicle"},
            }
            n_done += 1
            if n_done % 100 == 0:
                print(f"  [OracleCacheV4] {n_done}/{len(missing)} ({time.perf_counter()-t0:.1f}s)")

        tmp_p = self.oracle_disk_path.with_name(f"{self.oracle_disk_path.name}.tmp.{os.getpid()}")
        with open(tmp_p, "wb") as f:
            pickle.dump(self.oracle, f)
        try:
            os.replace(tmp_p, self.oracle_disk_path)
        except OSError:
            tmp_p.unlink(missing_ok=True)
        print(f"[OracleCacheV4] Saved {len(self.oracle)}/729 OPTIMAL days ({time.perf_counter()-t0:.1f}s)")


# ==============================================================================
# Clean v4 Stage-2 Gradient Backend (NO ASCG, Fix 4 nonfinite pre-count)
# ==============================================================================

class SoftSchurStage2BackendV5:
    def __init__(
        self,
        cfg: SoftSchurConfigV5,
        oracle_cache: MicrogridOracleCacheV4,
        day_ids_bank: List[str],
        nb_indices: Dict[str, List[str]],
        nb_weights: Dict[str, np.ndarray],
    ):
        self.cfg = cfg
        self.oracle_cache = oracle_cache
        self.day_ids_bank = day_ids_bank
        self.nb_indices = nb_indices
        self.nb_weights = nb_weights
        self.m_shared = M_SHARED_V4_REDUND if oracle_cache.keep_zero_shed_vars else M_SHARED_V4_DERED
        self.conf_cache_shared: Dict[str, np.ndarray] = {}
        self.conf_cache_step: Dict[str, int] = {}

    def update_conf_cache(
        self,
        day_id: str,
        slack_pred: np.ndarray,
        mu_pred: np.ndarray,
        sdiag: np.ndarray,
        step_idx: int = 0,
    ) -> np.ndarray:
        c0 = compute_m1_margins(
            slack_pred, mu_pred, sdiag,
            tau=self.cfg.tau_pos,
            tau_neg=self.cfg.tau_neg,
            weak_prior=self.cfg.weak_prior,
            scale_normalized=True,
        )["conf"]
        self.conf_cache_shared[day_id] = c0[:self.m_shared].copy()
        self.conf_cache_step[day_id] = int(step_idx)
        return c0

    def get_active_prob(
        self,
        day_id: str,
        slack_pred: np.ndarray,
        mu_pred: np.ndarray,
        sdiag: np.ndarray,
        step_idx: int = 0,
    ) -> Tuple[np.ndarray, float, float, int, Optional[Dict[str, float]]]:
        b = self.cfg.backend
        pear_mu_diff = 0
        if b == "hard_kkt":
            return (slack_pred <= 1e-6).astype(np.float64), 0.5, 0.0, 0, None
        if b == "damped_hard_kkt":
            return (slack_pred <= 1e-6).astype(np.float64), 0.5, float(self.cfg.damped_kkt_gamma), 0, None
        if b == "hard_pear_raw":
            return hard_pear_active_set(slack_pred, mu_pred, sdiag, scale_normalized=False), 0.5, 0.0, 0, None
        if b == "hard_pear_norm":
            # Exact pure scale-invariant rule (matches nc_sasp_core.py L363-380, no mu_tilde > 1e-7 cutoff)
            pi_pure = hard_pear_active_set(slack_pred, mu_pred, sdiag, scale_normalized=True)
            valid = sdiag > 1e-12
            d = np.sqrt(np.where(valid, sdiag, 1.0))
            mu_tilde = np.where(valid, np.maximum(mu_pred, 0.0) * d, 0.0)
            pi_cut = ((pi_pure > 0.5) & (mu_tilde > 1e-7)).astype(np.float64)
            pear_mu_diff = int(np.sum(pi_pure != pi_cut))
            return pi_pure, 0.5, 0.0, pear_mu_diff, None

        c0 = self.update_conf_cache(day_id, slack_pred, mu_pred, sdiag, step_idx=step_idx)
        if b == "soft_m1":
            return c0, float(self.cfg.eps_cut), 0.0, 0, None

        if b in ("nc_sasp_fixed", "nc_sasp_gated"):
            nbs = self.nb_indices.get(day_id, [])
            ws = self.nb_weights.get(day_id, np.zeros(0))
            valid_confs, valid_ws, ages = [], [], []
            for k_i, nb_id in enumerate(nbs):
                if nb_id in self.conf_cache_shared:
                    valid_confs.append(self.conf_cache_shared[nb_id])
                    valid_ws.append(float(ws[k_i]))
                    ages.append(int(step_idx) - int(self.conf_cache_step.get(nb_id, 0)))
            pi = c0.copy()
            m2_diag = None
            if valid_confs:
                nb_arr = np.stack(valid_confs, axis=0)
                w_arr = np.array(valid_ws, dtype=np.float64)
                w_arr = w_arr / max(float(w_arr.sum()), 1e-12)
                c_nb_avg = w_arr @ nb_arr
                c0_sh = c0[:self.m_shared]
                pi_sh = compute_m2_consensus(
                    c0_sh, nb_arr, w_arr,
                    eta=self.cfg.eta_min,
                    shared_mask=None,
                    gated=(b == "nc_sasp_gated"),
                    gate_power=self.cfg.gate_power,
                )
                pi[:self.m_shared] = pi_sh
                # M2 diagnostics (neighbor correlation, bias, cache age, pruned-row override count)
                if np.std(c0_sh) > 1e-12 and np.std(c_nb_avg) > 1e-12:
                    corr = float(np.corrcoef(c0_sh, c_nb_avg)[0, 1])
                else:
                    corr = float("nan")
                n_pruned_ovr = int(np.sum((c0_sh <= self.cfg.eps_cut) & (pi_sh > self.cfg.eps_cut)))
                m2_diag = {
                    "nb_score_corr": corr,
                    "nb_mean_bias": float(np.mean(c_nb_avg - c0_sh)),
                    "cache_age_mean": float(np.mean(ages)) if ages else 0.0,
                    "n_pruned_overridden": n_pruned_ovr,
                }
            return pi, float(self.cfg.eps_cut), 0.0, 0, m2_diag

        raise ValueError(f"Unknown v5 backend: {b}")

    def compute_day_gradient(
        self,
        day_id: str,
        sqp: SparseQPV4,
        res_day: Dict[str, Any],
        step_idx: int = 0,
    ) -> Dict[str, Any]:
        tl0 = time.perf_counter()
        ctx, sdiag = self.oracle_cache.get_eq_and_sdiag(day_id, sqp)
        pi, eps_cut, extra_damp, pear_mu_diff, m2_diag = self.get_active_prob(
            day_id, res_day["slack_pred"], res_day["mu_pred"], sdiag, step_idx=step_idx,
        )
        u_rhs = sqp.R.T @ res_day["g_r"]
        sol = solve_soft_schur_ev_elim_v4(
            ctx, sqp, pi, u_rhs, sdiag,
            rho=self.cfg.rho,
            eps_cut=eps_cut,
            jitter=1e-10,
            extra_diag_damp=extra_damp,
            compute_cond=False,
        )
        linalg_ms = (time.perf_counter() - tl0) * 1000.0
        raw_grad = np.asarray(sol["grad"], dtype=np.float64)
        # Strict Round 4 non-finite gradient guard: count BEFORE handling, flag skip_step=True (NO silent zero-fill!)
        n_nonfinite = int(np.sum(~np.isfinite(raw_grad)))
        if n_nonfinite > 0:
            return {
                "grad": raw_grad,
                "info": {
                    "n_cand": int(sol["n_cand"]),
                    "n_cand_base": int(sol["n_cand_base"]),
                    "n_u_strict": int(sol["n_u_strict"]),
                    "n_ambig": int(sol["n_ambig"]),
                    "n_zero_curv": int(sol["n_zero_curv"]),
                    "chol_damp_used": float(sol["chol_damp_used"]),
                    "n_grad_nonfinite": n_nonfinite,
                    "n_grad_clipped": 0,
                    "skip_step": True,
                    "pear_mu_le_1e7_row_diff": int(pear_mu_diff),
                    "linalg_backward_ms": float(linalg_ms),
                    "m2_diag": m2_diag,
                },
            }

        n_clipped = int(np.sum(np.abs(raw_grad) > self.cfg.grad_clip_abs)) if self.cfg.grad_clip_abs > 0 else 0
        grad_clean = np.clip(raw_grad, -self.cfg.grad_clip_abs, self.cfg.grad_clip_abs) if self.cfg.grad_clip_abs > 0 else raw_grad

        return {
            "grad": grad_clean,
            "info": {
                "n_cand": int(sol["n_cand"]),
                "n_cand_base": int(sol["n_cand_base"]),
                "n_u_strict": int(sol["n_u_strict"]),
                "n_ambig": int(sol["n_ambig"]),
                "n_zero_curv": int(sol["n_zero_curv"]),
                "chol_damp_used": float(sol["chol_damp_used"]),
                "n_grad_nonfinite": 0,
                "n_grad_clipped": n_clipped,
                "skip_step": False,
                "pear_mu_le_1e7_row_diff": int(pear_mu_diff),
                "linalg_backward_ms": float(linalg_ms),
                "m2_diag": m2_diag,
            },
        }


SoftSchurStage2BackendV4 = SoftSchurStage2BackendV5
