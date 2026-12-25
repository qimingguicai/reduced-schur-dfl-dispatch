# -*- coding: utf-8 -*-
"""
Fast Microgrid Stage-2 QP Solver, Sparse QP Cache, Oracle Cache, and Soft-Schur Gradient Backend.

Zero modifications to 26_op-fc: imports read-only data/QP definitions and stores
only lightweight sparse matrices (~150 KB/day -> <90 MB RAM for all 567 days)
with Gurobi Matrix API, cached F_perf / EqualityOperator, confidence-gated
NC-SASP (M1 + M2 + M3), and optional orthogonal ASCG post-processing.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OPFC_ROOT = Path(os.environ.get("OPFC_ROOT", str(ROOT.parent / "26_op-fc")))
GUROBI_THREADS = int(os.environ.get("GUROBI_THREADS", "4"))
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(OPFC_ROOT / "src"))

from nc_sasp_core import (
    EqualityOperator,
    compute_m1_margins,
    compute_m2_consensus,
    hard_pear_active_set,
    solve_soft_schur,
)
from pilot_a_microgrid import (
    build_qp_for_day_id,
    get_constraint_groups,
)
from qp_core import QPModelData
from stabilized_regret_layer import _apply_ascg


@dataclass
class SoftSchurConfig:
    """Configuration for gradient backend and optional ASCG post-processing."""
    backend: str = "nc_sasp_gated"    # hard_kkt | hard_pear_norm | soft_m1 | nc_sasp_fixed | nc_sasp_gated
    tau_pos: float = 2.0              # M1 active-side temperature
    tau_neg: float = 0.05             # M1 inactive-side temperature
    weak_prior: float = 0.05          # M1 prior on exact (s=0, mu=0) quadratic-slack degeneracy
    eta_min: float = 0.4              # M2 min self weight (or fixed weight when gated=False)
    gate_power: float = 1.0           # M2 gate sharpness: (4 c (1-c)) ** gate_power
    rho: float = 1.0                  # M3 soft Schur stiffness (theory optimal = 1.0)
    eps_cut: float = 1e-3             # M3 candidate probability cutoff
    grad_clip_abs: float = 1e6        # safety clip matching 26_op-fc KKTGradientBackend
    # Orthogonal ASCG post-processing
    ascg_mode: str = "none"           # none | scale_only | consensus_sign | weighted_median
    ascg_clip_constant: float = 5.0
    ascg_clip_min: float = 0.1
    ascg_clip_max: float = 10.0
    ascg_eps: float = 1e-8
    ascg_today_weight: float = 0.2
    ascg_entropy_threshold: float = 0.7


def _hash_sparse(M: sparse.spmatrix) -> str:
    """Canonical SHA-256 hash of a CSR/CSC sparse matrix (data, indices, indptr, shape)."""
    h = hashlib.sha256()
    h.update(str(M.shape).encode("ascii"))
    h.update(np.ascontiguousarray(M.indptr, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(M.indices, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(M.data, dtype=np.float64).tobytes())
    return h.hexdigest()


def _csr_changed_rows(G_cur: sparse.csr_matrix, G_ref: sparse.csr_matrix) -> np.ndarray:
    """Exact 1D int array of row indices where G_cur differs from G_ref."""
    diff = (G_cur - G_ref).tocsr()
    diff.eliminate_zeros()
    return np.where(np.diff(diff.indptr) > 0)[0]


@dataclass
class SparseQPData:
    """Lightweight sparse representation of a day's parametric QP (~150 KB vs ~60 MB dense)."""
    n: int
    m_eq: int
    m_in: int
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
    p_diag_key: bytes
    pa_key: str = ""
    g_key: str = ""

    @classmethod
    def from_dense(cls, qp: QPModelData) -> "SparseQPData":
        P_sym = 0.5 * (qp.P + qp.P.T)
        P_sp = sparse.csc_matrix(P_sym)
        P_sp.eliminate_zeros()
        P_sp.sort_indices()
        RM = qp.R.T @ qp.M
        P_soft_sp = sparse.csc_matrix(0.5 * ((P_sym + RM @ qp.R) + (P_sym + RM @ qp.R).T))
        P_soft_sp.eliminate_zeros()
        P_soft_sp.sort_indices()
        A_sp = sparse.csr_matrix(qp.A)
        A_sp.eliminate_zeros()
        A_sp.sort_indices()
        G_sp = sparse.csr_matrix(qp.G)
        G_sp.eliminate_zeros()
        G_sp.sort_indices()
        pa_key = _hash_sparse(P_sp) + ":" + _hash_sparse(A_sp)
        g_key = _hash_sparse(G_sp)
        return cls(
            n=qp.P.shape[0],
            m_eq=qp.A.shape[0],
            m_in=qp.G.shape[0],
            P_sp=P_sp,
            P_soft_sp=P_soft_sp,
            q=qp.q.copy(),
            A_sp=A_sp,
            b0=qp.b0.copy(),
            B_sp=sparse.csr_matrix(qp.B),
            G_sp=G_sp,
            h0=qp.h0.copy(),
            H_sp=sparse.csr_matrix(qp.H),
            R=qp.R.copy(),
            M=qp.M.copy(),
            RM=RM,
            p_diag_key=np.diag(qp.P).round(8).tobytes(),
            pa_key=pa_key,
            g_key=g_key,
        )

    def get_keys(self) -> Tuple[str, str]:
        if not getattr(self, "pa_key", ""):
            self.P_sp.eliminate_zeros(); self.P_sp.sort_indices()
            self.A_sp.eliminate_zeros(); self.A_sp.sort_indices()
            self.pa_key = _hash_sparse(self.P_sp) + ":" + _hash_sparse(self.A_sp)
        if not getattr(self, "g_key", ""):
            self.G_sp.eliminate_zeros(); self.G_sp.sort_indices()
            self.g_key = _hash_sparse(self.G_sp)
        return self.pa_key, self.g_key

    def rhs(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xi = np.asarray(xi, dtype=np.float64).reshape(-1)
        return self.b0 + self.B_sp @ xi, self.h0 + self.H_sp @ xi


def solve_sparse_qp_gurobi(
    P_sp: sparse.csc_matrix,
    q: np.ndarray,
    A_sp: sparse.csr_matrix,
    b: np.ndarray,
    G_sp: sparse.csr_matrix,
    h: np.ndarray,
    need_duals: bool = True,
) -> Dict[str, Any]:
    """Fast Gurobi Matrix-API solve directly on pre-cached sparse matrices."""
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
        model.Params.Threads = GUROBI_THREADS

        x = model.addMVar(shape=n, lb=-GRB.INFINITY, ub=GRB.INFINITY)
        model.setMObjective(0.5 * P_sp, q, 0.0, None, None, x, GRB.MINIMIZE)
        if m_eq > 0:
            model.addMConstr(A_sp, x, GRB.EQUAL, b)
        c_in = model.addMConstr(G_sp, x, GRB.LESS_EQUAL, h) if m_in > 0 else None

        model.optimize()
        if model.Status != GRB.OPTIMAL:
            return {"status": "failed", "gurobi_status": int(model.Status)}

        x_sol = np.asarray(x.X, dtype=np.float64)
        obj_val = float(model.ObjVal)
        out = {"status": "optimal", "x": x_sol, "obj": obj_val}
        if need_duals and c_in is not None:
            out["mu"] = np.maximum(-np.asarray(c_in.Pi, dtype=np.float64), 0.0)
            out["slack"] = np.maximum(h - (G_sp @ x_sol), 0.0)
        return out
    finally:
        model.dispose()


def solve_pred_and_soft_fast(
    sqp: SparseQPData,
    xi_hat: np.ndarray,
    xi_true: np.ndarray,
    F_perf: float,
) -> Dict[str, Any]:
    """Solve ONLY Predicted QP + Soft-Anchored QP using cached sparse matrices."""
    b_pred, h_pred = sqp.rhs(xi_hat)
    sol_pred = solve_sparse_qp_gurobi(sqp.P_sp, sqp.q, sqp.A_sp, b_pred, sqp.G_sp, h_pred, need_duals=True)
    if sol_pred["status"] != "optimal":
        return {"valid": False, "reason": "pred_failed"}

    r_hat = sqp.R @ sol_pred["x"]
    q_soft = sqp.q - sqp.RM @ r_hat
    const_soft = 0.5 * float(r_hat @ (sqp.M @ r_hat))

    b_true, h_true = sqp.rhs(xi_true)
    sol_soft = solve_sparse_qp_gurobi(sqp.P_soft_sp, q_soft, sqp.A_sp, b_true, sqp.G_sp, h_true, need_duals=False)
    if sol_soft["status"] != "optimal":
        return {"valid": False, "reason": "soft_failed"}

    F_soft = float(sol_soft["obj"]) + const_soft
    regret = max(0.0, F_soft - float(F_perf))
    g_r = -sqp.M @ (sqp.R @ sol_soft["x"] - r_hat)

    return {
        "valid": True,
        "regret": regret,
        "F_soft": F_soft,
        "r_hat": r_hat,
        "g_r": g_r,
        "x_pred": sol_pred["x"],
        "slack_pred": sol_pred["slack"],
        "mu_pred": sol_pred["mu"],
        "x_soft": sol_soft["x"],
    }


def solve_soft_only_fast(
    sqp: SparseQPData,
    xi_true: np.ndarray,
    r_hat: np.ndarray,
) -> Optional[np.ndarray]:
    """Solve Soft-Anchored QP for a neighbour day under target day's anchor r_hat; returns g_r."""
    q_soft = sqp.q - sqp.RM @ r_hat
    b_true, h_true = sqp.rhs(xi_true)
    sol_soft = solve_sparse_qp_gurobi(sqp.P_soft_sp, q_soft, sqp.A_sp, b_true, sqp.G_sp, h_true, need_duals=False)
    if sol_soft["status"] != "optimal":
        return None
    return -sqp.M @ (sqp.R @ sol_soft["x"] - r_hat)


class MicrogridOracleCache:
    """
    Holds:
      - Disk-cached oracle quantities (F_perf, act_perf, xi_true) for all valid days
      - In-memory SparseQPData for ALL valid days (~90 MB RAM total, zero eviction!)
      - Cached EqualityOperator keyed by EXACT (P, A) hash (~20 unique templates)
      - Cached exact per-day schur_diag keyed by (pa_key, g_key), recomputing ONLY
        changed inequality rows (e.g., 145 day-varying EV rows) to <1e-15 exactness!
    """
    def __init__(self, pipe: Dict[str, Any], cache_path: Path):
        self.pipe = pipe
        self.cache_path = cache_path
        self.oracle: Dict[str, Dict[str, Any]] = {}
        # pa_key -> (EqualityOperator, ref_G_sp, ref_sdiag)
        self._eq_cache: Dict[str, Tuple[EqualityOperator, sparse.csr_matrix, np.ndarray]] = {}
        # (pa_key, g_key) -> exact sdiag
        self._sdiag_cache: Dict[Tuple[str, str], np.ndarray] = {}
        self._sqp_cache: Dict[str, SparseQPData] = {}
        _, self.shared_mask = get_constraint_groups(T=144, H=24, n_ev=20)

    def get_qp(self, day_id: str) -> Optional[SparseQPData]:
        if day_id in self._sqp_cache:
            return self._sqp_cache[day_id]
        qp = build_qp_for_day_id(self.pipe, day_id)
        if qp is None:
            return None
        sqp = SparseQPData.from_dense(qp)
        self._sqp_cache[day_id] = sqp
        # Ensure exact (eq_op, sdiag) is cached
        self.get_eq_and_sdiag(sqp)
        return sqp

    def get_eq_and_sdiag(self, sqp: SparseQPData) -> Tuple[EqualityOperator, np.ndarray]:
        pa_key, g_key = sqp.get_keys()
        if pa_key not in self._eq_cache:
            eq_op = EqualityOperator.from_dense(sqp.P_sp.toarray(), sqp.A_sp.toarray(), ridge=1e-12)
            ref_sdiag = eq_op.diag_G_PA_Gt(sqp.G_sp.toarray())
            self._eq_cache[pa_key] = (eq_op, sqp.G_sp, ref_sdiag)
            self._sdiag_cache[(pa_key, g_key)] = ref_sdiag
            return eq_op, ref_sdiag

        eq_op, ref_G, ref_sdiag = self._eq_cache[pa_key]
        cache_k = (pa_key, g_key)
        if cache_k not in self._sdiag_cache:
            changed = _csr_changed_rows(sqp.G_sp, ref_G)
            if changed.size == 0:
                sdiag = ref_sdiag
            else:
                sdiag = ref_sdiag.copy()
                sdiag[changed] = eq_op.diag_G_PA_Gt(sqp.G_sp[changed, :].toarray())
            self._sdiag_cache[cache_k] = sdiag
        return eq_op, self._sdiag_cache[cache_k]

    def preload_sparse_qps(self, day_ids: List[str], disk_cache: Optional[Path] = None) -> None:
        missing = [d for d in day_ids if d not in self._sqp_cache]
        if missing and disk_cache is not None and disk_cache.exists():
            t0 = time.perf_counter()
            with open(disk_cache, "rb") as f:
                loaded = pickle.load(f)
            self._sqp_cache.update(loaded)
            print(f"[SparseQPCache] Loaded {len(loaded)} days from {disk_cache.name} ({time.perf_counter()-t0:.1f}s)")
            missing = [d for d in day_ids if d not in self._sqp_cache]
        if not missing and (disk_cache is None or disk_cache.exists()):
            return
        t0 = time.perf_counter()
        for d in missing:
            self.get_qp(d)
        if disk_cache is not None:
            disk_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = disk_cache.with_name(f"{disk_cache.name}.tmp.{os.getpid()}")
            with open(tmp_path, "wb") as f:
                pickle.dump(self._sqp_cache, f)
            try:
                os.replace(tmp_path, disk_cache)
            except OSError:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        print(f"[SparseQPCache] Cached & saved {len(self._sqp_cache)} days in RAM ({time.perf_counter()-t0:.1f}s, {len(self._eq_cache)} unique P_A)")

    def load_or_build(self, records: List[Dict[str, Any]], split_name: str = "all") -> None:
        import json
        if self.cache_path.exists() and not self.oracle:
            with open(self.cache_path, "rb") as f:
                self.oracle = pickle.load(f)
        inv_path = self.cache_path.with_name("oracle_invalid_days.json")
        invalid_days = set(json.loads(inv_path.read_text(encoding="utf-8"))) if inv_path.exists() else set()
        missing = [r for r in records if r["day_id"] not in self.oracle and r["day_id"] not in invalid_days]
        if not missing:
            return
        print(f"[OracleCache] Precomputing F_perf & oracle active sets for {len(missing)} {split_name} days...")
        t0 = time.perf_counter()
        n_done = 0
        new_invalid = False
        for r in missing:
            did = r["day_id"]
            sqp = self.get_qp(did)
            if sqp is None:
                invalid_days.add(did)
                new_invalid = True
                continue
            xi_true = r["xi_true"]
            b_t, h_t = sqp.rhs(xi_true)
            sol = solve_sparse_qp_gurobi(sqp.P_sp, sqp.q, sqp.A_sp, b_t, sqp.G_sp, h_t, need_duals=True)
            if sol["status"] != "optimal":
                invalid_days.add(did)
                new_invalid = True
                continue
            _, sdiag = self.get_eq_and_sdiag(sqp)
            act_perf = hard_pear_active_set(sol["slack"], sol["mu"], sdiag, scale_normalized=True)
            act_tol_perf = (sol["slack"] <= 1e-6).astype(np.float64)
            self.oracle[did] = {
                "F_perf": float(sol["obj"]),
                "xi_true": xi_true.astype(np.float64),
                "act_perf": act_perf.astype(np.uint8),
                "act_tol_perf": act_tol_perf.astype(np.uint8),
                "slack_perf": sol["slack"].astype(np.float32),
                "mu_perf": sol["mu"].astype(np.float32),
            }
            n_done += 1
            if n_done % 100 == 0:
                print(f"  [OracleCache] {n_done}/{len(missing)} ({time.perf_counter()-t0:.1f}s)")
        if new_invalid:
            inv_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_inv = inv_path.with_name(f"{inv_path.name}.tmp.{os.getpid()}")
            tmp_inv.write_text(json.dumps(sorted(invalid_days)), encoding="utf-8")
            try:
                os.replace(tmp_inv, inv_path)
            except OSError:
                tmp_inv.unlink(missing_ok=True)
        if n_done > 0:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.tmp.{os.getpid()}")
            with open(tmp_path, "wb") as f:
                pickle.dump(self.oracle, f)
            try:
                os.replace(tmp_path, self.cache_path)
            except OSError:
                tmp_path.unlink(missing_ok=True)
            print(f"[OracleCache] Saved {len(self.oracle)} days to {self.cache_path} ({time.perf_counter()-t0:.1f}s)")


class SoftSchurStage2Backend:
    """
    Computes dRegret/d(xi_hat) for any of the 5 backends:
      - hard_kkt        : Hard tol=1e-6 KKT adjoint (Paper 1 backend)
      - hard_pear_norm  : P_A-normalized hard complementary slackness
      - soft_m1         : Asymmetric P_A-metric self-confidence + soft Schur
      - nc_sasp_fixed   : M1 + fixed-eta M2 neighbourhood consensus + soft Schur
      - nc_sasp_gated   : M1 + confidence-gated eta_i(d) M2 consensus + soft Schur

    Optionally applies orthogonal ASCG post-processing (scale_only / consensus_sign)
    using the same frozen attention retrieval buckets.
    """
    def __init__(
        self,
        cfg: SoftSchurConfig,
        oracle_cache: MicrogridOracleCache,
        day_ids_bank: List[str],
        nb_indices: Dict[str, List[str]],
        nb_weights: Dict[str, np.ndarray],
    ):
        self.cfg = cfg
        self.oracle_cache = oracle_cache
        self.day_ids_bank = day_ids_bank
        self.nb_indices = nb_indices
        self.nb_weights = nb_weights
        self.conf_cache: Dict[str, np.ndarray] = {}
        self.shared_mask = oracle_cache.shared_mask

    def update_conf_cache(self, day_id: str, slack_pred: np.ndarray, mu_pred: np.ndarray, sdiag: np.ndarray) -> np.ndarray:
        c0 = compute_m1_margins(
            slack_pred, mu_pred, sdiag,
            tau=self.cfg.tau_pos,
            tau_neg=self.cfg.tau_neg,
            weak_prior=self.cfg.weak_prior,
            scale_normalized=True,
        )["conf"]
        self.conf_cache[day_id] = c0
        return c0

    def get_active_prob(self, day_id: str, slack_pred: np.ndarray, mu_pred: np.ndarray, sdiag: np.ndarray) -> Tuple[np.ndarray, float]:
        b = self.cfg.backend
        if b == "hard_kkt":
            return (slack_pred <= 1e-6).astype(np.float64), 0.5
        if b == "hard_pear_norm":
            return hard_pear_active_set(slack_pred, mu_pred, sdiag, scale_normalized=True), 0.5

        c0 = self.update_conf_cache(day_id, slack_pred, mu_pred, sdiag)
        if b == "soft_m1":
            return c0, self.cfg.eps_cut

        if b in ("nc_sasp_fixed", "nc_sasp_gated"):
            nbs = self.nb_indices.get(day_id, [])
            ws = self.nb_weights.get(day_id, np.zeros(0))
            valid_confs, valid_ws = [], []
            for k_i, nb_id in enumerate(nbs):
                if nb_id in self.conf_cache:
                    valid_confs.append(self.conf_cache[nb_id])
                    valid_ws.append(float(ws[k_i]))
            nb_arr = np.stack(valid_confs, axis=0) if valid_confs else None
            w_arr = np.array(valid_ws, dtype=np.float64) if valid_ws else None
            pi = compute_m2_consensus(
                c0, nb_arr, w_arr,
                eta=self.cfg.eta_min,
                shared_mask=self.shared_mask,
                gated=(b == "nc_sasp_gated"),
                gate_power=self.cfg.gate_power,
            )
            return pi, self.cfg.eps_cut

        raise ValueError(f"Unknown backend: {b}")

    def compute_day_gradient(
        self,
        day_id: str,
        sqp: SparseQPData,
        res_day: Dict[str, Any],
    ) -> Dict[str, Any]:
        eq_op, sdiag = self.oracle_cache.get_eq_and_sdiag(sqp)
        pi, eps_cut = self.get_active_prob(day_id, res_day["slack_pred"], res_day["mu_pred"], sdiag)
        u_rhs = sqp.R.T @ res_day["g_r"]

        sol = solve_soft_schur(
            eq_op, sqp.G_sp, pi, u_rhs, sdiag,
            rho=self.cfg.rho,
            eps_cut=eps_cut,
            jitter=1e-10,
            B=sqp.B_sp,
            H_xi=sqp.H_sp,
            mode="rhs",
            compute_cond=False,
        )
        grad_today = np.nan_to_num(sol["grad"], nan=0.0, posinf=0.0, neginf=0.0)
        if self.cfg.grad_clip_abs > 0:
            grad_today = np.clip(grad_today, -self.cfg.grad_clip_abs, self.cfg.grad_clip_abs)

        info = {
            "n_cand": int(sol["n_cand"]),
            "n_ambig": int(sol.get("n_ambig", 0)),
            "chol_damp_used": float(sol.get("chol_damp_used", 0.0)),
            "scaling_factor": 1.0,
            "n_qp_solves": 2,
        }

        if self.cfg.ascg_mode == "none":
            return {"grad": grad_today, "info": info}

        # Orthogonal ASCG post-processing: compute bucket gradients under SAME anchor r_hat
        r_hat = res_day["r_hat"]
        nbs = self.nb_indices.get(day_id, [])
        ws_raw = self.nb_weights.get(day_id, np.zeros(0))
        bucket_grads: List[np.ndarray] = []
        bucket_ws: List[float] = []

        for k_i, nb_id in enumerate(nbs):
            if nb_id not in self.oracle_cache.oracle:
                continue
            sqp_s = self.oracle_cache.get_qp(nb_id)
            if sqp_s is None:
                continue
            ora_s = self.oracle_cache.oracle[nb_id]
            g_r_s = solve_soft_only_fast(sqp_s, ora_s["xi_true"], r_hat)
            info["n_qp_solves"] += 1
            if g_r_s is None:
                continue

            eq_s, sdiag_s = self.oracle_cache.get_eq_and_sdiag(sqp_s)
            if self.cfg.backend == "hard_kkt":
                pi_s, ecut_s = ora_s["act_tol_perf"].astype(np.float64), 0.5
            elif self.cfg.backend == "hard_pear_norm":
                pi_s, ecut_s = ora_s["act_perf"].astype(np.float64), 0.5
            else:
                c_s = self.conf_cache.get(nb_id)
                if c_s is None:
                    c_s = compute_m1_margins(
                        ora_s["slack_perf"], ora_s["mu_perf"], sdiag_s,
                        tau=self.cfg.tau_pos, tau_neg=self.cfg.tau_neg,
                        weak_prior=self.cfg.weak_prior, scale_normalized=True,
                    )["conf"]
                pi_s, ecut_s = c_s, self.cfg.eps_cut

            sol_s = solve_soft_schur(
                eq_s, sqp_s.G_sp, pi_s, sqp_s.R.T @ g_r_s, sdiag_s,
                rho=self.cfg.rho, eps_cut=ecut_s, jitter=1e-10,
                B=sqp_s.B_sp, H_xi=sqp_s.H_sp, mode="rhs", compute_cond=False,
            )
            g_s = np.nan_to_num(sol_s["grad"], nan=0.0, posinf=0.0, neginf=0.0)
            if self.cfg.grad_clip_abs > 0:
                g_s = np.clip(g_s, -self.cfg.grad_clip_abs, self.cfg.grad_clip_abs)
            bucket_grads.append(g_s)
            bucket_ws.append(float(ws_raw[k_i]))

        if len(bucket_grads) == 0:
            return {"grad": grad_today, "info": info}

        w_b = np.array(bucket_ws, dtype=np.float64)
        w_b = w_b / max(w_b.sum(), 1e-12)
        eta_t = float(self.cfg.ascg_today_weight)
        G_all = np.stack([grad_today] + bucket_grads, axis=0)
        W_all = np.concatenate([[eta_t], (1.0 - eta_t) * w_b])
        W_all = W_all / W_all.sum()
        mu_g = np.sum(W_all[:, None] * G_all, axis=0)
        var_g = float(np.sum(W_all * np.sum((G_all - mu_g[None, :]) ** 2, axis=1)))
        s_raw = self.cfg.ascg_clip_constant / np.sqrt(var_g + self.cfg.ascg_eps)
        scaling = float(np.clip(s_raw, self.cfg.ascg_clip_min, self.cfg.ascg_clip_max))

        grad_stab, ascg_stats = _apply_ascg(
            mode=self.cfg.ascg_mode,
            today_grad=grad_today,
            bucket_grads=bucket_grads,
            bucket_weights=w_b,
            scaling_factor=scaling,
            entropy_threshold=self.cfg.ascg_entropy_threshold,
        )
        info["scaling_factor"] = scaling
        info["bucket_var"] = var_g
        info["ascg_nonzero_frac"] = float(ascg_stats.get("nonzero_frac", 1.0))
        info["ascg_sign_flip_frac"] = float(ascg_stats.get("sign_flip_frac", 0.0))
        return {"grad": grad_stab, "info": info}
