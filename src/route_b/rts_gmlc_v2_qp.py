# -*- coding: utf-8 -*-
"""
Paper 2 (NC-SASP) Route B Final: Zero-Leakage Pattern-Cached RTS-GMLC 73-Bus N-1 SC-DC-OPF.

Fixes BOTH subtle probe caveats cleanly while keeping ZERO 26_op-fc imports & strict read-only
isolation from all prior v2..v5 and probe directories:
  1. ZERO xi_rt leakage into Stage-1 DA QP or backward differentiation:
     - All 51 load buses have strictly positive load (>19.6 MW) across all 8,784 hours (static mask).
     - Active renewable curtailment mask is computed strictly from the input xi itself
       (xi_hat for Stage-1 DA; xi_rt for Stage-2 RT), eliminating ALL dummy 0<=p_curt<=0 rows.
     - Structural matrices (A, G, P_A, L_A, sdiag) and Gurobi models are LRU-cached by the
       21-bus active renewable mask (~112 patterns across all 8,784 hours -> <200 MB RAM/worker!).
  2. Exact official differentiation baselines:
     - diff_rhs_dqp_lsq      : exact cwmagoon/dQP (NeurIPS 2025) reduced KKT + LSQ fallback
     - diff_rhs_dxpp_official: exact mmmmmmlinghu/dXPP (ICML 2026) penalty-smoothed Hessian
                               (BOTH weight_ineq AND weight_eq via cho_factor / lu_factor)
     - diff_rhs_schur        : symmetric reduced Schur (supports Adaptive Hard, PEAR, Damped,
                               Capped Soft M1, and Gated M2)
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gurobipy as gp
import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.sparse.linalg import splu
from scipy.special import expit as _sigmoid

ROOT = Path(__file__).resolve().parents[2]
RTS_DATA = ROOT / "route_b_probe" / "RTS-GMLC" / "RTS_Data"
S_BASE = 100.0
C_SHED_USD_MWH = 3000.0


def make_gurobi_env(threads: int = 1) -> gp.Env:
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("Threads", int(threads))
    env.start()
    return env


@dataclass
class RTSNetworkData:
    n_bus: int
    n_br: int
    n_gen: int
    n_th: int
    n_xi: int
    n_n1: int
    bus_ids: np.ndarray
    bus_areas: np.ndarray
    B_ns: sparse.csc_matrix
    Bf_ns: sparse.csc_matrix
    C_n1_sp: sparse.csc_matrix
    C_g: sparse.csc_matrix
    f_cont: np.ndarray
    f_lte: np.ndarray
    p_max: np.ndarray
    c_lin: np.ndarray
    M_load_map: np.ndarray   # (73, 3)
    M_ren_map: np.ndarray    # (73, 10)
    ld_idx: np.ndarray       # static 51 load buses (>19.6 MW all year)
    xi_da: np.ndarray        # (8784, 13)
    xi_rt: np.ndarray        # (8784, 13)
    xi_names: List[str]
    timestamps: pd.DatetimeIndex
    crit_pairs: List[Tuple[int, int]]


def load_rts_network(n_n1_pairs: int = 80, lte_scale: float = 1.0, cont_scale: float = 1.0) -> RTSNetworkData:
    bus = pd.read_csv(RTS_DATA / "SourceData" / "bus.csv").sort_values("Bus ID").reset_index(drop=True)
    br = pd.read_csv(RTS_DATA / "SourceData" / "branch.csv").reset_index(drop=True)
    gen = pd.read_csv(RTS_DATA / "SourceData" / "gen.csv").reset_index(drop=True)

    ren_types = {"PV", "RTPV", "WIND"}
    disp_gen = gen[~gen["Unit Type"].isin(ren_types | {"SYNC_COND", "STORAGE"})].reset_index(drop=True)
    ren_gen = gen[gen["Unit Type"].isin(ren_types)].reset_index(drop=True)

    def _lin_cost(row):
        fp = row["Fuel Price $/MMBTU"]
        hr = row["HR_avg_0"]
        vom = row["VOM"] if pd.notna(row["VOM"]) else 0.0
        if pd.isna(fp) or pd.isna(hr) or fp == 0:
            return float(vom)
        return float(fp) * (float(hr) / 1000.0) + float(vom)

    c_lin = disp_gen.apply(_lin_cost, axis=1).to_numpy(dtype=np.float64)
    p_max = disp_gen["PMax MW"].to_numpy(dtype=np.float64)

    bus_ids = bus["Bus ID"].to_numpy(dtype=int)
    bus_areas = bus["Area"].to_numpy(dtype=int)
    b2i = {int(b): i for i, b in enumerate(bus_ids)}
    n_bus, n_br, n_gen = len(bus), len(br), len(disp_gen)

    b_r, b_c, b_v, bf_r, bf_c, bf_v = [], [], [], [], [], []
    fr = np.zeros(n_br, dtype=int)
    to = np.zeros(n_br, dtype=int)
    for l_idx, row in br.iterrows():
        i, j = b2i[int(row["From Bus"])], b2i[int(row["To Bus"])]
        fr[l_idx], to[l_idx] = i, j
        x = float(row["X"])
        tap = float(row["Tr Ratio"])
        tap = 1.0 if tap == 0.0 else tap
        sus = S_BASE / (x * tap)
        bf_r.extend([l_idx, l_idx]); bf_c.extend([i, j]); bf_v.extend([sus, -sus])
        b_r.extend([i, j, i, j]); b_c.extend([i, j, j, i]); b_v.extend([sus, sus, -sus, -sus])

    B_bus = sparse.csc_matrix((b_v, (b_r, b_c)), shape=(n_bus, n_bus))
    B_f = sparse.csc_matrix((bf_v, (bf_r, bf_c)), shape=(n_br, n_bus))
    keep = [i for i in range(n_bus) if i != 0]
    B_ns = B_bus[:, keep].tocsc()
    Bf_ns = B_f[:, keep].tocsc()

    B_inv = np.zeros((n_bus, n_bus), dtype=np.float64)
    B_inv[np.ix_(keep, keep)] = np.linalg.inv(B_bus[np.ix_(keep, keep)].toarray())
    PTDF = B_f.toarray() @ B_inv
    H_br = PTDF[:, fr] - PTDF[:, to]
    denom = 1.0 - np.diag(H_br)
    non_island = np.abs(denom) > 1e-4
    LODF = np.zeros((n_br, n_br), dtype=np.float64)
    for l in range(n_br):
        if non_island[l]:
            LODF[:, l] = H_br[:, l] / denom[l]
            LODF[l, l] = 0.0

    f_cont = cont_scale * br["Cont Rating"].to_numpy(dtype=np.float64)
    f_lte = lte_scale * br["LTE Rating"].to_numpy(dtype=np.float64)
    pairs = []
    for l in range(n_br):
        if not non_island[l]:
            continue
        for k in range(n_br):
            if k != l and abs(LODF[k, l]) > 0.25:
                pairs.append((abs(LODF[k, l]) * (f_cont[l] / max(f_lte[k], 1.0)), k, l))
    pairs.sort(reverse=True)
    crit_pairs = [(k, l) for _, k, l in pairs[:n_n1_pairs]]
    Bf_arr = Bf_ns.toarray()
    C_n1_sp = sparse.csc_matrix(np.vstack([Bf_arr[k] + LODF[k, l] * Bf_arr[l] for k, l in crit_pairs]))
    C_g = sparse.csc_matrix((np.ones(n_gen), ([b2i[int(b)] for b in disp_gen["Bus ID"]], np.arange(n_gen))), shape=(n_bus, n_gen))

    M_load_map = np.zeros((n_bus, 3), dtype=np.float64)
    for a_idx, area in enumerate((1, 2, 3)):
        mask = (bus_areas == area)
        tot = float(bus.loc[mask, "MW Load"].sum())
        M_load_map[mask, a_idx] = bus.loc[mask, "MW Load"].to_numpy(dtype=np.float64) / tot
    ld_idx = np.where(M_load_map.sum(axis=1) > 0.0)[0]

    wind_uids = ["122_WIND_1", "303_WIND_1", "309_WIND_1", "317_WIND_1"]
    M_ren_map = np.zeros((n_bus, 10), dtype=np.float64)
    ren_g = ren_gen.copy()
    ren_g["Area"] = [bus_areas[b2i[int(b)]] for b in ren_g["Bus ID"]]
    for ch, utype in [(0, "PV"), (3, "RTPV")]:
        for a_idx, area in enumerate((1, 2, 3)):
            sub = ren_g[(ren_g["Unit Type"] == utype) & (ren_g["Area"] == area)]
            tot = float(sub["PMax MW"].sum())
            for _, rr in sub.iterrows():
                M_ren_map[b2i[int(rr["Bus ID"])], ch + a_idx] += float(rr["PMax MW"]) / max(tot, 1e-12)
    for w_idx, wuid in enumerate(wind_uids):
        rr = ren_g[ren_g["GEN UID"] == wuid].iloc[0]
        M_ren_map[b2i[int(rr["Bus ID"])], 6 + w_idx] = 1.0

    ts = RTS_DATA / "timeseries_data_files"

    def _load_agg(path: Path, is_rt: bool) -> pd.DataFrame:
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c not in ("Year", "Month", "Day", "Period")]
        if is_rt:
            return df.groupby(df.index // 12)[cols].mean().reset_index(drop=True)
        return df[cols].reset_index(drop=True)

    da_l_raw = pd.read_csv(ts / "Load" / "DAY_AHEAD_regional_Load.csv")
    timestamps = pd.to_datetime(
        dict(
            year=da_l_raw["Year"].astype(int),
            month=da_l_raw["Month"].astype(int),
            day=da_l_raw["Day"].astype(int),
            hour=(da_l_raw["Period"].astype(int) - 1),
        )
    )

    def _build_xi(is_rt: bool) -> np.ndarray:
        tag = "REAL_TIME" if is_rt else "DAY_AHEAD"
        dl = _load_agg(ts / "Load" / f"{tag}_regional_Load.csv", is_rt)
        dp = _load_agg(ts / "PV" / f"{tag}_pv.csv", is_rt)
        dr = _load_agg(ts / "RTPV" / f"{tag}_rtpv.csv", is_rt)
        dw = _load_agg(ts / "WIND" / f"{tag}_wind.csv", is_rt)
        xi = np.zeros((len(dl), 13), dtype=np.float64)
        for a_idx, area in enumerate((1, 2, 3)):
            xi[:, a_idx] = dl[str(area)].to_numpy(dtype=np.float64)
            pv_cols = [c for c in ren_g[(ren_g["Unit Type"] == "PV") & (ren_g["Area"] == area)]["GEN UID"] if c in dp.columns]
            rtpv_cols = [c for c in ren_g[(ren_g["Unit Type"] == "RTPV") & (ren_g["Area"] == area)]["GEN UID"] if c in dr.columns]
            xi[:, 3 + a_idx] = dp[pv_cols].sum(axis=1).to_numpy(dtype=np.float64)
            xi[:, 6 + a_idx] = dr[rtpv_cols].sum(axis=1).to_numpy(dtype=np.float64)
        for w_idx, wuid in enumerate(wind_uids):
            xi[:, 9 + w_idx] = dw[wuid].to_numpy(dtype=np.float64)
        return xi

    xi_da = _build_xi(False)
    xi_rt = _build_xi(True)
    xi_names = ["L_A1", "L_A2", "L_A3", "PV_A1", "PV_A2", "PV_A3", "RTPV_A1", "RTPV_A2", "RTPV_A3"] + wind_uids

    return RTSNetworkData(
        n_bus=n_bus, n_br=n_br, n_gen=n_gen, n_th=n_bus - 1, n_xi=13, n_n1=len(crit_pairs),
        bus_ids=bus_ids, bus_areas=bus_areas, B_ns=B_ns, Bf_ns=Bf_ns, C_n1_sp=C_n1_sp, C_g=C_g,
        f_cont=f_cont, f_lte=f_lte, p_max=p_max, c_lin=c_lin,
        M_load_map=M_load_map, M_ren_map=M_ren_map, ld_idx=ld_idx,
        xi_da=xi_da, xi_rt=xi_rt, xi_names=xi_names,
        timestamps=pd.DatetimeIndex(timestamps), crit_pairs=crit_pairs,
    )


class RTSPatternQP:
    """One structural QP pattern for a fixed active renewable-bus mask (zero dummy rows)."""

    def __init__(self, net: RTSNetworkData, ren_idx: np.ndarray, eps_quad: float = 1e-4, mu_adj: float = 0.5):
        self.net = net
        self.ren_idx = np.asarray(ren_idx, dtype=int)
        self.ld_idx = net.ld_idx
        self.eps_quad = float(eps_quad)
        self.mu_adj = float(mu_adj)

        self.n_c = len(self.ren_idx)
        self.n_s = len(self.ld_idx)
        self.n_g = net.n_gen
        self.n_th = net.n_th
        self.n = self.n_g + self.n_th + self.n_c + self.n_s
        self.p = net.n_bus

        C_curt = sparse.csc_matrix((-np.ones(self.n_c), (self.ren_idx, np.arange(self.n_c))), shape=(net.n_bus, self.n_c))
        C_shed = sparse.csc_matrix((np.ones(self.n_s), (self.ld_idx, np.arange(self.n_s))), shape=(net.n_bus, self.n_s))
        self.A = sparse.hstack([net.C_g, -net.B_ns, C_curt, C_shed], format="csc")
        self.A_d = self.A.toarray()
        self.B_xi = np.hstack([net.M_load_map, -net.M_ren_map])

        n_br, n_n1, n_g, n_th, n_c, n_s = net.n_br, net.n_n1, self.n_g, self.n_th, self.n_c, self.n_s
        self.G = sparse.vstack([
            sparse.hstack([sparse.csc_matrix((n_br, n_g)), net.Bf_ns, sparse.csc_matrix((n_br, n_c + n_s))]),
            sparse.hstack([sparse.csc_matrix((n_br, n_g)), -net.Bf_ns, sparse.csc_matrix((n_br, n_c + n_s))]),
            sparse.hstack([sparse.csc_matrix((n_n1, n_g)), net.C_n1_sp, sparse.csc_matrix((n_n1, n_c + n_s))]),
            sparse.hstack([sparse.csc_matrix((n_n1, n_g)), -net.C_n1_sp, sparse.csc_matrix((n_n1, n_c + n_s))]),
            sparse.hstack([sparse.eye(n_g), sparse.csc_matrix((n_g, n_th + n_c + n_s))]),
            sparse.hstack([-sparse.eye(n_g), sparse.csc_matrix((n_g, n_th + n_c + n_s))]),
            sparse.hstack([sparse.csc_matrix((n_c, n_g + n_th)), sparse.eye(n_c), sparse.csc_matrix((n_c, n_s))]),
            sparse.hstack([sparse.csc_matrix((n_c, n_g + n_th)), -sparse.eye(n_c), sparse.csc_matrix((n_c, n_s))]),
            sparse.hstack([sparse.csc_matrix((n_s, n_g + n_th + n_c)), sparse.eye(n_s)]),
            sparse.hstack([sparse.csc_matrix((n_s, n_g + n_th + n_c)), -sparse.eye(n_s)]),
        ], format="csc")
        self.G_d = self.G.toarray()
        self.m = self.G.shape[0]
        self.n_pre_rows = 2 * n_br
        self.n_line_rows = 2 * n_br + 2 * n_n1

        self.h_n1 = np.array([net.f_lte[k] for k, _ in net.crit_pairs], dtype=np.float64)
        self.h0 = np.concatenate([
            net.f_cont, net.f_cont, self.h_n1, self.h_n1,
            net.p_max, np.zeros(n_g),
            np.zeros(n_c), np.zeros(n_c),
            np.zeros(n_s), np.zeros(n_s),
        ])
        self.H_xi = np.zeros((self.m, net.n_xi), dtype=np.float64)
        off_c = self.n_line_rows + 2 * n_g
        if n_c > 0:
            self.H_xi[off_c:off_c + n_c, 3:] = net.M_ren_map[self.ren_idx, :]
        off_s = off_c + 2 * n_c
        self.H_xi[off_s:off_s + n_s, :3] = net.M_load_map[self.ld_idx, :]

        p_diag = np.concatenate([
            np.full(n_g, eps_quad),
            np.full(n_th, 1e-6),
            np.full(n_c, max(1e-3, eps_quad)),
            np.full(n_s, max(1e-2, eps_quad)),
        ])
        self.P_diag = p_diag
        self.P = sparse.diags(p_diag, format="csc")
        self.P_d = np.diag(p_diag)
        p_rt_diag = p_diag.copy()
        p_rt_diag[:n_g] += mu_adj
        self.P_rt = sparse.diags(p_rt_diag, format="csc")
        self.q = np.concatenate([net.c_lin, np.zeros(n_th), np.zeros(n_c), np.full(n_s, C_SHED_USD_MWH)])

        P_inv_d = 1.0 / p_diag
        APinv = self.A_d * P_inv_d[None, :]
        S_eq = 0.5 * (APinv @ self.A_d.T + (APinv @ self.A_d.T).T)
        cs, lo = linalg.cho_factor(S_eq + 1e-12 * np.eye(self.p), lower=True, check_finite=False)
        self.L_A = linalg.cho_solve((cs, lo), APinv, check_finite=False)
        self.P_A = np.diag(P_inv_d) - APinv.T @ self.L_A
        self.P_A = 0.5 * (self.P_A + self.P_A.T)
        self.sdiag = np.maximum(0.0, np.einsum("ij,ij->i", self.G_d @ self.P_A, self.G_d))

        self._env_id: Optional[int] = None
        self._m_da = None
        self._m_rt = None

    def dispose(self) -> None:
        if self._m_da is not None:
            self._m_da[0].dispose()
            self._m_da = None
        if self._m_rt is not None:
            self._m_rt[0].dispose()
            self._m_rt = None

    def _get_models(self, env: gp.Env):
        if self._m_da is not None and self._env_id == id(env):
            return self._m_da, self._m_rt
        self.dispose()
        md = gp.Model(env=env)
        md.setParam("FeasibilityTol", 1e-9)
        md.setParam("OptimalityTol", 1e-9)
        xd = md.addMVar(self.n, lb=-gp.GRB.INFINITY)
        md.setObjective(0.5 * (xd @ self.P @ xd) + self.q @ xd, gp.GRB.MINIMIZE)
        ced = md.addMConstr(self.A, xd, "=", np.zeros(self.p))
        cid = md.addMConstr(self.G, xd, "<=", self.h0)
        md.update()
        self._m_da = (md, xd, ced, cid)

        mr = gp.Model(env=env)
        mr.setParam("FeasibilityTol", 1e-9)
        mr.setParam("OptimalityTol", 1e-9)
        xr = mr.addMVar(self.n, lb=-gp.GRB.INFINITY)
        mr.setObjective(0.5 * (xr @ self.P_rt @ xr) + self.q @ xr, gp.GRB.MINIMIZE)
        cer = mr.addMConstr(self.A, xr, "=", np.zeros(self.p))
        cir = mr.addMConstr(self.G, xr, "<=", self.h0)
        mr.update()
        self._m_rt = (mr, xr, cer, cir)
        self._env_id = id(env)
        return self._m_da, self._m_rt

    def solve(
        self,
        env: gp.Env,
        xi_eff: np.ndarray,
        p_g_da: Optional[np.ndarray] = None,
        need_duals: bool = True,
        need_phys: bool = False,
    ) -> Dict[str, Any]:
        b = self.B_xi @ xi_eff
        h = self.h0 + self.H_xi @ xi_eff
        (md, xd, ced, cid), (mr, xr, cer, cir) = self._get_models(env)
        if p_g_da is None:
            mod, xv, ce, ci = md, xd, ced, cid
            const = 0.0
        else:
            mod, xv, ce, ci = mr, xr, cer, cir
            q_rt = self.q.copy()
            q_rt[:self.n_g] -= self.mu_adj * p_g_da
            xv.setAttr("Obj", q_rt)
            const = 0.5 * self.mu_adj * float(np.dot(p_g_da, p_g_da))
        ce.setAttr("RHS", b)
        ci.setAttr("RHS", h)
        mod.setParam("DualReductions", 1)
        mod.optimize()
        if mod.Status != gp.GRB.OPTIMAL:
            mod.setParam("DualReductions", 0)
            mod.optimize()
        if mod.Status != gp.GRB.OPTIMAL:
            return {"status": int(mod.Status), "valid": False}
        x = np.asarray(xv.X, dtype=np.float64)
        obj = float(mod.ObjVal) + const
        out: Dict[str, Any] = {
            "valid": True, "status": "optimal", "x": x, "p_g": x[:self.n_g], "obj": obj,
            "b": b, "h": h, "pat": self,
        }
        if need_duals:
            out["mu"] = np.maximum(-np.asarray(ci.Pi, dtype=np.float64), 0.0)
            out["lam"] = np.asarray(ce.Pi, dtype=np.float64)
            out["slack"] = np.maximum(h - self.G_d @ x, 0.0)
        if need_phys:
            off_c = self.n_g + self.n_th
            curt = float(np.sum(np.maximum(x[off_c:off_c + self.n_c], 0.0))) if self.n_c > 0 else 0.0
            shed = float(np.sum(np.maximum(x[off_c + self.n_c:], 0.0))) if self.n_s > 0 else 0.0
            gx = self.G_d @ x
            nb = self.net.n_br
            nn1 = self.net.n_n1
            f_pre = np.abs(gx[:nb]) / np.maximum(self.net.f_cont, 1e-6)
            f_n1 = np.abs(gx[2 * nb:2 * nb + nn1]) / np.maximum(self.h_n1, 1e-6)
            slk = np.maximum(h - gx, 0.0)
            out["curt_mw"] = curt
            out["shed_mw"] = shed
            out["max_pre_load"] = float(np.max(f_pre))
            out["max_n1_load"] = float(np.max(f_n1))
            out["n_bind_pre"] = int(np.sum(slk[:2 * nb] <= 1e-5))
            out["n_bind_n1"] = int(np.sum(slk[2 * nb:self.n_line_rows] <= 1e-5))
            if need_duals:
                mu = out["mu"]
                out["n_weak"] = int(np.sum((slk <= 1e-5) & (mu <= 1e-7)))
        return out

    def check_unreg_kkt_singular(self, slack: np.ndarray) -> bool:
        act = slack <= 1e-6
        if not np.any(act):
            return False
        Ga = self.G[act, :].tocsc()
        kkt = sparse.bmat([[self.P, self.A.T, Ga.T], [self.A, None, None], [Ga, None, None]], format="csc")
        try:
            _ = splu(kkt)
            return False
        except RuntimeError:
            return True

    def diff_rhs_schur(
        self,
        pi: np.ndarray,
        u_pg: np.ndarray,
        rho: float = 1.0,
        eps_cut: float = 1e-3,
        jitter: float = 1e-10,
        extra_damp: float = 0.0,
    ) -> Dict[str, Any]:
        u = np.zeros(self.n, dtype=np.float64)
        u[:self.n_g] = u_pg
        pi = np.clip(np.asarray(pi, dtype=np.float64), 0.0, 1.0)
        cand = np.where((pi > eps_cut) & (self.sdiag > 1e-12))[0]
        PA_u = self.P_A @ u
        LA_u = self.L_A @ u
        alpha_nu = np.zeros(self.m, dtype=np.float64)
        damp_used = 0.0
        if cand.size > 0:
            Gc = self.G_d[cand]
            pi_c = pi[cand]
            sq = np.sqrt(pi_c)
            s0 = self.sdiag[cand]
            Gram = Gc @ (self.P_A @ Gc.T)
            Gram = 0.5 * (Gram + Gram.T)
            M_s = (sq[:, None] * Gram) * sq[None, :]
            M_s[np.diag_indices_from(M_s)] += rho * s0 * (1.0 - pi_c) + (jitter + extra_damp) * np.maximum(s0, 1e-8)
            rhs = sq * (Gc @ PA_u)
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
                    continue
            if at is None or not np.all(np.isfinite(at)):
                at, *_ = linalg.lstsq(M_s, rhs)
                damp_used = -1.0
            an_c = sq * at
            alpha_nu[cand] = an_c
            alpha_lam = LA_u - (self.L_A @ (Gc.T @ an_c))
        else:
            alpha_lam = LA_u
        grad_xi = self.B_xi.T @ alpha_lam
        if cand.size > 0:
            grad_xi = grad_xi + self.H_xi[cand].T @ alpha_nu[cand]
        return {"grad": grad_xi, "n_cand": int(cand.size), "chol_damp_used": float(damp_used)}

    def diff_rhs_dqp_lsq(self, slack: np.ndarray, mu: np.ndarray, u_pg: np.ndarray, eps_active: float = 1e-5) -> Dict[str, Any]:
        """Exact replica of official cwmagoon/dQP (NeurIPS 2025) reduced active-set KKT + LSQ fallback."""
        u = np.zeros(self.n, dtype=np.float64)
        u[:self.n_g] = u_pg
        act = slack < eps_active
        n_act = int(np.sum(act))
        non_diff = (self.p + n_act > self.n) or (n_act > 0 and bool(np.any(mu[act] < 1e-8)))
        rhs = np.zeros(self.n + self.p + n_act, dtype=np.float64)
        rhs[:self.n] = -u
        if n_act > 0:
            Ga = self.G[act, :].tocsc()
            kkt = sparse.bmat([[self.P, self.A.T, Ga.T], [self.A, None, None], [Ga, None, None]], format="csc")
        else:
            kkt = sparse.bmat([[self.P, self.A.T], [self.A, None]], format="csc")
        used_lsq = False
        sol = None
        if not non_diff:
            try:
                sol = splu(kkt).solve(rhs)
            except RuntimeError:
                used_lsq = True
        else:
            used_lsq = True
        if used_lsq or sol is None or not np.all(np.isfinite(sol)):
            used_lsq = True
            sol, *_ = linalg.lstsq(kkt.toarray(), rhs)
        vy = sol[self.n:self.n + self.p]
        grad = self.B_xi.T @ (-vy)
        if n_act > 0:
            vz = sol[self.n + self.p:]
            grad = grad + self.H_xi[act].T @ (-vz)
        return {"grad": grad, "n_cand": n_act, "used_lsq": used_lsq}

    def diff_rhs_dxpp_official(
        self,
        x: np.ndarray,
        b: np.ndarray,
        h: np.ndarray,
        lam: np.ndarray,
        mu: np.ndarray,
        u_pg: np.ndarray,
        beta: float = 1e-4,
        penalty_coeff: float = 10.0,
    ) -> Dict[str, Any]:
        """Exact byte-for-byte formula of official mmmmmmlinghu/dXPP (ICML 2026) PenaltySmoothQP."""
        u = np.zeros(self.n, dtype=np.float64)
        u[:self.n_g] = u_pg
        rho_in = penalty_coeff * float(np.sum(np.abs(mu)))
        rho_eq = penalty_coeff * float(np.sum(np.abs(lam)))
        r_pri = h - self.G_d @ x
        act = r_pri < 1e-5
        n_act = int(np.sum(act))
        H = self.P_d.copy()
        w_in = None
        if rho_in > 1e-12 and n_act > 0:
            Ga = self.G_d[act]
            sig_in = _sigmoid((-r_pri[act]) / beta)
            w_in = (rho_in / beta) * sig_in * (1.0 - sig_in)
            H += Ga.T @ (w_in[:, None] * Ga)
        w_eq = None
        if rho_eq > 1e-12:
            z_eq = (self.A_d @ x - b) / beta
            sig_ep = _sigmoid(z_eq)
            sig_en = _sigmoid(-z_eq)
            tp_eq = sig_ep * (1.0 - sig_ep) + sig_en * (1.0 - sig_en)
            w_eq = (rho_eq / beta) * tp_eq
            H += self.A_d.T @ (w_eq[:, None] * self.A_d)
        H = 0.5 * (H + H.T) + 1e-9 * np.eye(self.n)
        used_lu = False
        try:
            cf, lo = linalg.cho_factor(H, lower=True, check_finite=False)
            v = linalg.cho_solve((cf, lo), u, check_finite=False)
        except linalg.LinAlgError:
            used_lu = True
            lu, piv = linalg.lu_factor(H, check_finite=False)
            v = linalg.lu_solve((lu, piv), u, check_finite=False)
        grad_xi = np.zeros(self.net.n_xi, dtype=np.float64)
        if w_eq is not None:
            grad_b = w_eq * (self.A_d @ v)
            grad_xi += self.B_xi.T @ grad_b
        if w_in is not None:
            grad_h = w_in * (self.G_d[act] @ v)
            grad_xi += self.H_xi[act].T @ grad_h
        return {"grad": grad_xi, "n_cand": n_act, "used_lu": used_lu}


class RTSZeroLeakQPEngine:
    """LRU pattern-cached zero-leakage RTS-GMLC QP engine (uses ONLY input xi for active masks)."""

    def __init__(self, net: RTSNetworkData, eps_quad: float = 1e-4, mu_adj: float = 0.5, max_cache: int = 256, ch_tol: float = 1e-4):
        self.net = net
        self.eps_quad = float(eps_quad)
        self.mu_adj = float(mu_adj)
        self.max_cache = int(max_cache)
        self.ch_tol = float(ch_tol)
        self._cache: "OrderedDict[bytes, RTSPatternQP]" = OrderedDict()

    def _clean_xi_and_pattern(self, xi: np.ndarray) -> Tuple[np.ndarray, RTSPatternQP]:
        xi_c = np.maximum(np.asarray(xi, dtype=np.float64), 0.0)
        xi_eff = np.where(xi_c > self.ch_tol, xi_c, 0.0)
        R_bus = self.net.M_ren_map @ xi_eff[3:]
        ren_idx = np.where(R_bus > 1e-8)[0]
        key = ren_idx.astype(np.int32).tobytes()
        pat = self._cache.get(key)
        if pat is None:
            pat = RTSPatternQP(self.net, ren_idx, eps_quad=self.eps_quad, mu_adj=self.mu_adj)
            self._cache[key] = pat
            if len(self._cache) > self.max_cache:
                _, old = self._cache.popitem(last=False)
                old.dispose()
        else:
            self._cache.move_to_end(key)
        return xi_eff, pat

    def solve_da(self, env: gp.Env, xi_hat: np.ndarray, need_duals: bool = True, need_phys: bool = False) -> Dict[str, Any]:
        xi_eff, pat = self._clean_xi_and_pattern(xi_hat)
        return pat.solve(env, xi_eff, p_g_da=None, need_duals=need_duals, need_phys=need_phys)

    def solve_rt(self, env: gp.Env, xi_rt: np.ndarray, p_g_da: Optional[np.ndarray] = None, need_duals: bool = False, need_phys: bool = False) -> Dict[str, Any]:
        xi_eff, pat = self._clean_xi_and_pattern(xi_rt)
        return pat.solve(env, xi_eff, p_g_da=p_g_da, need_duals=need_duals, need_phys=need_phys)

    @property
    def n_patterns_cached(self) -> int:
        return len(self._cache)

    def dispose_all(self) -> None:
        while self._cache:
            _, pat = self._cache.popitem(last=False)
            pat.dispose()
