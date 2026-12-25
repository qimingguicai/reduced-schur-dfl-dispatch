# -*- coding: utf-8 -*-
"""
Step 3: External Differentiable-Optimization Baselines Probe (v5, Route A).

Runs in an ISOLATED temporary virtual environment (/tmp/v5_diffqp_env) so the
production Gurobi conda env and project .venv stay completely untouched.

Benchmarks 5 representative 144-slot microgrid days (n_present in {2, 10, 15, 18, 20})
with a HARD 60 s/day subprocess timeout per (solver, day):
  1. hard_kkt_raw  : Our reduced-Schur hard KKT operator (reference baseline)
  2. sparse_soft   : Our reduced-Schur Sparse-SASP M1 operator (tp=0.10, tn=0.005, p0=0.0)
  3. optnet_qpth   : Official OptNet / qpth (QPFunction, full PDIPM KKT differentiation)
  4. dqp_official  : Official dQP (NeurIPS 2025, cwmagoon/dQP, sparse + gurobi + scipy SPLU)
  5. dxpp_official : Official dXPP (ICML 2026, mmmmmmlinghu/dXPP, sparse + gurobi + scipy)

Also runs a 24-slot hourly microgrid-like RHS-QP (n=72, p=24, m=96) accuracy check
comparing ALL 5 operators against central finite differences!

ZERO 26_op-fc runtime imports. Output: results/stage2_v5/external_diffqp_probe_v5.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

OUT_PATH = ROOT / "results" / "stage2_v5" / "external_diffqp_probe_v5.json"
REPOS_DIR = Path("/tmp/v5_diffqp_repos")
TARGET_DAYS = [
    (2,  "2022-02-12"),
    (10, "2021-12-18"),
    (15, "2021-12-31"),
    (18, "2021-11-10"),
    (20, "2022-01-04"),
]
TIMEOUT_SEC = 60.0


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


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _scipy_csc_to_torch_csc(mat: sparse.csc_matrix):
    import torch
    mat = mat.tocsc().astype(np.float64)
    mat.sort_indices()
    return torch.sparse_csc_tensor(
        torch.from_numpy(mat.indptr.astype(np.int64)),
        torch.from_numpy(mat.indices.astype(np.int64)),
        torch.from_numpy(mat.data.astype(np.float64)),
        size=mat.shape,
        dtype=torch.float64,
    )


def _worker_run(npz_path: str, solver: str, out_json: str) -> None:
    """Isolated subprocess worker executing 1 forward+backward step for a single (solver, day)."""
    import io
    import contextlib
    import torch

    data = np.load(npz_path, allow_pickle=False)
    P_csc = sparse.csc_matrix((data["P_data"], data["P_indices"], data["P_indptr"]), shape=tuple(data["P_shape"]))
    A_csc = sparse.csc_matrix((data["A_data"], data["A_indices"], data["A_indptr"]), shape=tuple(data["A_shape"]))
    G_csc = sparse.csc_matrix((data["G_data"], data["G_indices"], data["G_indptr"]), shape=tuple(data["G_shape"]))
    q_np = data["q"].astype(np.float64)
    b0_np = data["b0"].astype(np.float64)
    h0_np = data["h0"].astype(np.float64)
    B_np = data["B"].astype(np.float64)
    H_np = data["H"].astype(np.float64)
    xi_np = data["xi_hat"].astype(np.float64)
    u_np = data["u"].astype(np.float64)
    gurobi_obj = float(data["gurobi_obj"])
    gurobi_x = data["gurobi_x"].astype(np.float64)

    n, p, m = int(P_csc.shape[0]), int(A_csc.shape[0]), int(G_csc.shape[0])
    extra: Dict[str, Any] = {}
    t_fwd = t_bwd = 0.0
    vram_mib = 0.0
    status = "ok"
    err_msg = None
    x_np = None
    grad_xi = None

    try:
        if solver in ("hard_kkt_raw", "sparse_soft"):
            from nc_sasp_core import EqualityOperator, compute_m1_margins
            from qp_microgrid_v5 import solve_sparse_qp_gurobi_v4
            from scipy.sparse.linalg import splu
            b_np = b0_np + B_np @ xi_np
            h_np = h0_np + H_np @ xi_np
            t0 = time.perf_counter()
            sol = solve_sparse_qp_gurobi_v4(P_csc, q_np, A_csc, b_np, G_csc, h_np, need_duals=True, dual_reductions_retry=True)
            t_fwd = time.perf_counter() - t0
            if sol["status"] != "optimal":
                raise RuntimeError(f"Gurobi status={sol['status']}")
            x_np = sol["x"]
            slack = np.maximum(h_np - G_csc @ x_np, 0.0)
            mu = np.maximum(sol["mu"], 0.0)
            t1 = time.perf_counter()
            eq_op = EqualityOperator.from_sparse_saddle(P_csc, A_csc, ridge=1e-12)
            if solver == "hard_kkt_raw":
                active = slack <= 1e-6
                if np.any(active):
                    Ga = G_csc[active, :].tocsc()
                    kkt = sparse.bmat([
                        [P_csc, A_csc.T, Ga.T],
                        [A_csc, None, None],
                        [Ga, None, None],
                    ], format="csc")
                    rhs = np.zeros(n + p + int(np.sum(active)), dtype=np.float64)
                    rhs[:n] = -u_np
                    sol_k = splu(kkt).solve(rhs)
                    vy = sol_k[n:n + p]
                    vz = np.zeros(m, dtype=np.float64)
                    vz[active] = sol_k[n + p:]
                else:
                    _, vy = eq_op.apply_PA_and_LA(-u_np)
                    vz = np.zeros(m, dtype=np.float64)
                grad_xi = B_np.T @ (-vy) + H_np.T @ (-vz)
                extra["n_active"] = int(np.sum(active))
                extra["note"] = "Generic sparse reduced KKT (scipy SPLU on active rows)"
            else:
                # Reduced soft-Schur via EqualityOperator (generic sparse path, zero EV shortcut)
                cand0 = np.where((slack < 1e-2) | (mu > 1e-6))[0]
                sdiag = np.zeros(m, dtype=np.float64)
                if cand0.size > 0:
                    G0_T = G_csc[cand0, :].toarray().T
                    X0, _ = eq_op.apply_PA_and_LA(G0_T)
                    sdiag[cand0] = np.maximum(0.0, np.einsum("ij,ij->j", G0_T, X0))
                pi = compute_m1_margins(slack, mu, sdiag, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
                cand = np.where(pi > 1e-3)[0]
                if cand.size > 0:
                    Gc = G_csc[cand, :].tocsc()
                    pi_c = pi[cand]
                    dx0, _ = eq_op.apply_PA_and_LA(-u_np)
                    rhs_c = pi_c * (Gc @ dx0)
                    X_c, _ = eq_op.apply_PA_and_LA(Gc.toarray().T)
                    S_c = Gc @ X_c
                    M_c = np.diag(1.0 - pi_c) + pi_c[:, None] * S_c + 1e-10 * np.eye(cand.size)
                    vz_c = np.linalg.solve(M_c, rhs_c)
                    vz = np.zeros(m, dtype=np.float64)
                    vz[cand] = vz_c
                    _, vy = eq_op.apply_PA_and_LA(-u_np - Gc.T @ vz_c)
                else:
                    _, vy = eq_op.apply_PA_and_LA(-u_np)
                    vz = np.zeros(m, dtype=np.float64)
                grad_xi = B_np.T @ (-vy) + H_np.T @ (-vz)
                extra["n_cand"] = int(cand.size)
            t_bwd = time.perf_counter() - t1

        elif solver == "optnet_qpth":
            from qpth.qp import QPFunction
            dev = torch.device("cpu")
            Q_t = torch.from_numpy(P_csc.toarray()).to(dev, torch.float64)
            q_t = torch.from_numpy(q_np).to(dev, torch.float64)
            G_t = torch.from_numpy(G_csc.toarray()).to(dev, torch.float64)
            A_t = torch.from_numpy(A_csc.toarray()).to(dev, torch.float64)
            b0_t = torch.from_numpy(b0_np).to(dev, torch.float64)
            h0_t = torch.from_numpy(h0_np).to(dev, torch.float64)
            B_t = torch.from_numpy(B_np).to(dev, torch.float64)
            H_t = torch.from_numpy(H_np).to(dev, torch.float64)
            xi_t = torch.from_numpy(xi_np).to(dev, torch.float64).requires_grad_(True)
            u_t = torch.from_numpy(u_np).to(dev, torch.float64)
            h_t = h0_t + H_t @ xi_t
            b_t = b0_t + B_t @ xi_t
            qpf = QPFunction(verbose=-1, check_Q_spd=False, maxIter=25, eps=1e-6)
            t0 = time.perf_counter()
            x_t = qpf(Q_t, q_t, G_t, h_t, A_t, b_t)
            t_fwd = time.perf_counter() - t0
            loss = (u_t * x_t.reshape(-1)).sum()
            t1 = time.perf_counter()
            loss.backward()
            t_bwd = time.perf_counter() - t1
            x_np = x_t.detach().cpu().numpy().reshape(-1)
            grad_xi = xi_t.grad.detach().cpu().numpy().reshape(-1)
            extra["device"] = "cpu_float64"
            extra["max_iter"] = 25

        elif solver == "dqp_official":
            sys.path.insert(0, str(REPOS_DIR / "dQP"))
            from dqp import dQP
            Q_t = _scipy_csc_to_torch_csc(P_csc)
            q_t = torch.from_numpy(q_np).to(torch.float64)
            G_t = _scipy_csc_to_torch_csc(G_csc)
            A_t = _scipy_csc_to_torch_csc(A_csc)
            b0_t = torch.from_numpy(b0_np).to(torch.float64)
            h0_t = torch.from_numpy(h0_np).to(torch.float64)
            B_t = torch.from_numpy(B_np).to(torch.float64)
            H_t = torch.from_numpy(H_np).to(torch.float64)
            xi_t = torch.from_numpy(xi_np).to(torch.float64).requires_grad_(True)
            u_t = torch.from_numpy(u_np).to(torch.float64)
            h_t = h0_t + H_t @ xi_t
            b_t = b0_t + B_t @ xi_t
            settings = dQP.build_settings(
                solve_type="sparse",
                qp_solver="gurobi",
                lin_solver="scipy SPLU",
                empty_batch=False,
                eps_active=1e-5,
                eps_abs=1e-7,
                eps_rel=0.0,
                warm_start_from_previous=False,
                verbose=False,
            )
            layer = dQP.dQP_layer(settings=settings)
            buf = io.StringIO()
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(buf):
                x_t, mu_t, nu_t, _, _ = layer(Q_t, q_t, G_t, h_t, A_t, b_t)
            t_fwd = time.perf_counter() - t0
            loss = (u_t * x_t.reshape(-1)).sum()
            t1 = time.perf_counter()
            with contextlib.redirect_stdout(buf):
                loss.backward()
            t_bwd = time.perf_counter() - t1
            x_np = x_t.detach().cpu().numpy().reshape(-1)
            grad_xi = xi_t.grad.detach().cpu().numpy().reshape(-1)
            extra["n_active"] = int(layer.nActive) if layer.nActive is not None else None
            extra["non_differentiable_lsq_fallback"] = bool(layer.non_differentiable)
            extra["stdout_tail"] = buf.getvalue()[-400:] if buf.getvalue() else ""

        elif solver == "dxpp_official":
            sys.path.insert(0, str(REPOS_DIR / "dXPP"))
            from src.dXPP import dXPPLayer
            Q_t = _scipy_csc_to_torch_csc(P_csc)
            q_t = torch.from_numpy(q_np).to(torch.float64)
            G_t = _scipy_csc_to_torch_csc(G_csc)
            A_t = _scipy_csc_to_torch_csc(A_csc)
            b0_t = torch.from_numpy(b0_np).to(torch.float64)
            h0_t = torch.from_numpy(h0_np).to(torch.float64)
            B_t = torch.from_numpy(B_np).to(torch.float64)
            H_t = torch.from_numpy(H_np).to(torch.float64)
            xi_t = torch.from_numpy(xi_np).to(torch.float64).requires_grad_(True)
            u_t = torch.from_numpy(u_np).to(torch.float64)
            h_t = h0_t + H_t @ xi_t
            b_t = b0_t + B_t @ xi_t
            layer = dXPPLayer(
                beta=1e-4,
                penalty_coeff=10.0,
                eps_abs=1e-7,
                eps_rel=0.0,
                solve_type="sparse",
                qp_solver="gurobi",
                lin_solver="scipy",
                warm_start=False,
                verbose=False,
            )
            buf = io.StringIO()
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(buf):
                x_t, mu_t, nu_t = layer(Q_t, q_t, G_t, h_t, A_t, b_t)
            t_fwd = time.perf_counter() - t0
            loss = (u_t * x_t.reshape(-1)).sum()
            t1 = time.perf_counter()
            with contextlib.redirect_stdout(buf):
                loss.backward()
            t_bwd = time.perf_counter() - t1
            x_np = x_t.detach().cpu().numpy().reshape(-1)
            grad_xi = xi_t.grad.detach().cpu().numpy().reshape(-1)
            extra["beta"] = 1e-4
            extra["penalty_coeff"] = 10.0
            extra["stdout_tail"] = buf.getvalue()[-400:] if buf.getvalue() else ""
        else:
            raise ValueError(f"Unknown solver: {solver}")

    except Exception as e:
        status = "error"
        err_msg = f"{type(e).__name__}: {e}"

    out: Dict[str, Any] = {
        "solver": solver,
        "status": status,
        "error": err_msg,
        "n": n, "p": p, "m": m,
        "fwd_sec": float(t_fwd),
        "bwd_sec": float(t_bwd),
        "total_sec": float(t_fwd + t_bwd),
        "peak_rss_mib": _peak_rss_mib(),
        "peak_vram_mib": float(vram_mib),
        "extra": extra,
    }
    if x_np is not None and grad_xi is not None and np.all(np.isfinite(x_np)) and np.all(np.isfinite(grad_xi)):
        obj = 0.5 * float(x_np @ (P_csc @ x_np)) + float(np.dot(q_np, x_np))
        out["obj"] = obj
        out["abs_delta_obj_vs_gurobi"] = abs(obj - gurobi_obj)
        out["rel_delta_x_vs_gurobi"] = float(np.linalg.norm(x_np - gurobi_x) / max(np.linalg.norm(gurobi_x), 1e-12))
        out["grad_norm"] = float(np.linalg.norm(grad_xi))
        np.save(out_json + ".grad.npy", grad_xi)
    elif status == "ok":
        out["status"] = "nonfinite_output"
    Path(out_json).write_text(json.dumps(sanitize_json(out), indent=2, allow_nan=False), encoding="utf-8")


def run_solver_subprocess(npz_path: Path, solver: str, timeout_sec: float) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    grad_file = Path(str(out_json) + ".grad.npy")
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--npz", str(npz_path), "--solver", solver, "--out-json", str(out_json)],
            timeout=timeout_sec,
            capture_output=True,
            text=True,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            return {
                "solver": solver, "status": "crash", "returncode": proc.returncode,
                "wall_sec": float(wall), "stderr_tail": proc.stderr[-800:],
            }
        rec = json.loads(out_json.read_text(encoding="utf-8"))
        rec["subprocess_wall_sec"] = float(wall)
        if grad_file.exists():
            rec["_grad"] = np.load(grad_file)
        return rec
    except subprocess.TimeoutExpired:
        return {"solver": solver, "status": "timeout", "timeout_sec": float(timeout_sec)}
    finally:
        out_json.unlink(missing_ok=True)
        grad_file.unlink(missing_ok=True)


def save_qp_npz(path: Path, P_csc, q, A_csc, b0, B, G_csc, h0, H, xi_hat, u, gurobi_obj, gurobi_x) -> None:
    P_csc, A_csc, G_csc = P_csc.tocsc(), A_csc.tocsc(), G_csc.tocsc()
    np.savez(
        path,
        P_data=P_csc.data, P_indices=P_csc.indices, P_indptr=P_csc.indptr, P_shape=np.array(P_csc.shape),
        A_data=A_csc.data, A_indices=A_csc.indices, A_indptr=A_csc.indptr, A_shape=np.array(A_csc.shape),
        G_data=G_csc.data, G_indices=G_csc.indices, G_indptr=G_csc.indptr, G_shape=np.array(G_csc.shape),
        q=q, b0=b0, B=B, h0=h0, H=H, xi_hat=xi_hat, u=u,
        gurobi_obj=np.array(float(gurobi_obj)), gurobi_x=gurobi_x,
    )


def build_24h_toy_microgrid_qp():
    """24-slot hourly microgrid-like strictly convex RHS-QP (n=72, p=24, m=96) for verified accuracy check."""
    T = 24
    # x = [p_g(24), p_curt(24), p_shed(24)]
    n, p, m = 3 * T, T, 4 * T
    # Equality: p_g - p_curt + p_shed = L_t - PV_t = xi_t
    A = sparse.hstack([sparse.eye(T), -sparse.eye(T), sparse.eye(T)], format="csc")
    b0 = np.zeros(T, dtype=np.float64)
    B = np.eye(T, dtype=np.float64)
    # Inequality: p_g <= 120, -p_g <= 0, -p_curt <= 0, -p_shed <= 0
    G = sparse.vstack([
        sparse.hstack([sparse.eye(T), sparse.csc_matrix((T, 2 * T))]),
        sparse.hstack([-sparse.eye(T), sparse.csc_matrix((T, 2 * T))]),
        sparse.hstack([sparse.csc_matrix((T, T)), -sparse.eye(T), sparse.csc_matrix((T, T))]),
        sparse.hstack([sparse.csc_matrix((T, 2 * T)), -sparse.eye(T)]),
    ], format="csc")
    # Also make h depend gently on xi via 0.0*xi (or cap headroom bound) so H is exercised too
    h0 = np.concatenate([np.full(T, 120.0), np.zeros(T), np.zeros(T), np.zeros(T)])
    H = np.zeros((m, T), dtype=np.float64)
    # Strongly convex cost
    p_diag = np.concatenate([np.full(T, 0.05), np.full(T, 0.02), np.full(T, 0.10)])
    P = sparse.diags(p_diag, format="csc")
    hrs = np.arange(T)
    c_tou = 0.15 + 0.10 * np.sin(2.0 * np.pi * (hrs - 6) / 24.0)
    q = np.concatenate([c_tou, np.full(T, 0.5), np.full(T, 8.0)])
    # xi includes negative net load (PV surplus), normal, and >120 peak (forces shed)
    xi = 60.0 + 75.0 * np.sin(2.0 * np.pi * (hrs - 10) / 24.0)
    rng = np.random.default_rng(2026)
    u = rng.normal(0.0, 1.0, size=n)
    return P, q, A, b0, B, G, h0, H, xi, u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--npz", type=str, default="")
    ap.add_argument("--solver", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    if args.worker:
        _worker_run(args.npz, args.solver, args.out_json)
        return

    from qp_microgrid_v5 import MicrogridOracleCacheV4 as MicrogridOracleCacheV5, solve_sparse_qp_gurobi_v4
    from standalone_v4_utils import load_v4_model_cfg, load_v4_timeseries_and_ev, verify_zero_opfc_imports
    z = verify_zero_opfc_imports()
    assert z["zero_opfc_import_passed"], f"26_op-fc import leak: {z}"

    t_all = time.perf_counter()
    solvers = ["hard_kkt_raw", "sparse_soft", "optnet_qpth", "dqp_official", "dxpp_official"]

    # ---- Part 1: 24-slot hourly microgrid-like RHS-QP accuracy benchmark vs central FD ----
    print("\n=== STEP 3A: 24-SLOT HOURLY RHS-QP ACCURACY VERIFICATION (n=72, p=24, m=96) ===")
    P24, q24, A24, b0_24, B24, G24, h0_24, H24, xi24, u24 = build_24h_toy_microgrid_qp()
    b24, h24 = b0_24 + B24 @ xi24, h0_24 + H24 @ xi24
    s24 = solve_sparse_qp_gurobi_v4(P24, q24, A24, b24, G24, h24, need_duals=False)
    assert s24["status"] == "optimal"
    # Central finite differences for all 24 dims of xi
    eps_fd = 1e-4
    fd_grad_24 = np.zeros_like(xi24)
    for j in range(xi24.size):
        xp = xi24.copy(); xp[j] += eps_fd
        xm = xi24.copy(); xm[j] -= eps_fd
        sp = solve_sparse_qp_gurobi_v4(P24, q24, A24, b0_24 + B24 @ xp, G24, h0_24 + H24 @ xp, need_duals=False)
        sm = solve_sparse_qp_gurobi_v4(P24, q24, A24, b0_24 + B24 @ xm, G24, h0_24 + H24 @ xm, need_duals=False)
        fd_grad_24[j] = (float(np.dot(u24, sp["x"])) - float(np.dot(u24, sm["x"]))) / (2.0 * eps_fd)

    toy_results: Dict[str, Any] = {"dims": {"n": 72, "p": 24, "m": 96}, "fd_grad_norm": float(np.linalg.norm(fd_grad_24)), "solvers": {}}
    with tempfile.TemporaryDirectory() as td:
        p24 = Path(td) / "toy24.npz"
        save_qp_npz(p24, P24, q24, A24, b0_24, B24, G24, h0_24, H24, xi24, u24, s24["obj"], s24["x"])
        for sv in solvers:
            rec = run_solver_subprocess(p24, sv, timeout_sec=60.0)
            g = rec.pop("_grad", None)
            if g is not None:
                rec["grad_cosine_vs_fd"] = _cosine_sim(g, fd_grad_24)
                rec["grad_max_abs_err_vs_fd"] = float(np.max(np.abs(g - fd_grad_24)))
                rec["grad_rel_err_vs_fd"] = float(np.linalg.norm(g - fd_grad_24) / max(np.linalg.norm(fd_grad_24), 1e-12))
            toy_results["solvers"][sv] = rec
            print(f"  [TOY-24] {sv:<15} | st={rec['status']:<8} | t={rec.get('total_sec', 0.0):6.3f}s | |dObj|={rec.get('abs_delta_obj_vs_gurobi')} | cos_fd={rec.get('grad_cosine_vs_fd')}")

    # ---- Part 2: 5 Representative 144-slot Microgrid Days (60s hard timeout) ----
    print("\n=== STEP 3B: 5 REPRESENTATIVE 144-SLOT MICROGRID DAYS (TIMEOUT=60s) ===")
    model_cfg = load_v4_model_cfg()
    ts_all, ev_all, _ = load_v4_timeseries_and_ev()
    cache = MicrogridOracleCacheV5(model_cfg, ts_all, ev_all, ROOT / "results" / "stage2_v5" / "step3_cache", 1e-4, False)
    days_only = [d for _, d in TARGET_DAYS]
    cache.preload_all(days_only)
    cache.load_or_build_oracle(days_only)

    days_out: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for n_eff_tgt, dstr in TARGET_DAYS:
            sqp = cache.get_qp(dstr)
            ora = cache.oracle[dstr]
            xt = ora["xi_true"]
            # Realistic slightly perturbed forecast (so active set moves off trivial oracle point)
            t_idx = np.arange(144, dtype=np.float64)
            xh = np.maximum(0.0, xt.copy())
            xh[:144] *= (1.0 + 0.03 * np.sin(2.0 * np.pi * t_idx / 48.0))
            xh[144:] *= (1.0 - 0.03 * np.cos(2.0 * np.pi * t_idx / 36.0))
            bp, hp = sqp.rhs(xh)
            sp = solve_sparse_qp_gurobi_v4(sqp.P_sp, sqp.q, sqp.A_sp, bp, sqp.G_sp, hp, need_duals=True, dual_reductions_retry=True)
            assert sp["status"] == "optimal"
            r_hat = sqp.R @ sp["x"]
            q_soft = sqp.q - sqp.RM @ r_hat
            bt, ht = sqp.rhs(xt)
            ss = solve_sparse_qp_gurobi_v4(sqp.P_soft_sp, q_soft, sqp.A_sp, bt, sqp.G_sp, ht, need_duals=False)
            r_soft = sqp.R @ ss["x"]
            g_r = sqp.M @ (r_hat - r_soft)
            u_vec = sqp.R.T @ g_r

            # Also time our production EV-slot-eliminated reduced Schur operator (warm equality factor vs cold)
            from qp_microgrid_v5 import solve_soft_schur_ev_elim_v4
            from nc_sasp_core import compute_m1_margins, hard_pear_active_set
            t_eq0 = time.perf_counter()
            ctx_d, sdiag_d = cache.get_eq_and_sdiag(dstr, sqp)
            t_eq_factor = time.perf_counter() - t_eq0
            slk_d = np.maximum(hp - sqp.G_sp @ sp["x"], 0.0)
            mu_d = np.maximum(sp["mu"], 0.0)
            t_hk0 = time.perf_counter()
            pi_hk = hard_pear_active_set(slk_d, mu_d, sdiag_d, scale_normalized=False)
            ev_hk_res = solve_soft_schur_ev_elim_v4(ctx_d, sqp, pi_hk, u_vec, sdiag_d, rho=1.0, eps_cut=0.5, jitter=1e-10)
            t_ev_hk = time.perf_counter() - t_hk0
            t_sp0 = time.perf_counter()
            pi_sp = compute_m1_margins(slk_d, mu_d, sdiag_d, tau=0.10, tau_neg=0.005, weak_prior=0.0, scale_normalized=True)["conf"]
            ev_sp_res = solve_soft_schur_ev_elim_v4(ctx_d, sqp, pi_sp, u_vec, sdiag_d, rho=1.0, eps_cut=1e-3, jitter=1e-10)
            t_ev_sp = time.perf_counter() - t_sp0

            ev_hk_grad = ev_hk_res["grad"]
            ev_sp_grad = ev_sp_res["grad"]
            npz_p = Path(td) / f"day_{dstr}.npz"
            save_qp_npz(npz_p, sqp.P_sp, sqp.q, sqp.A_sp, sqp.b0, sqp.B_sp.toarray(), sqp.G_sp, sqp.h0, sqp.H_sp.toarray(), xh, u_vec, sp["obj"], sp["x"])

            # Optional 12-slot central FD check on n_eff=2 day for true gradient validation
            fd_info = None
            day_rec: Dict[str, Any] = {
                "date": dstr,
                "n_present": int(sqp.meta["n_eff"]),
                "dims": {"n": int(sqp.n), "p": int(sqp.p_eq), "m": int(sqp.m_in)},
                "ev_elim_production_timing": {
                    "one_time_eq_and_sdiag_factor_sec": float(t_eq_factor),
                    "ev_elim_hard_kkt_bwd_sec": float(t_ev_hk),
                    "ev_elim_sparse_soft_bwd_sec": float(t_ev_sp),
                    "ev_elim_sparse_soft_n_cand": int(ev_sp_res["n_cand"]),
                    "ev_elim_sparse_soft_n_cand_base": int(ev_sp_res["n_cand_base"]),
                    "ev_elim_hard_kkt_grad_norm": float(np.linalg.norm(ev_hk_grad)),
                    "ev_elim_sparse_soft_grad_norm": float(np.linalg.norm(ev_sp_grad)),
                },
                "solvers": {},
            }
            grads_saved: Dict[str, np.ndarray] = {
                "ev_elim_hard_kkt": ev_hk_grad,
                "ev_elim_sparse_soft": ev_sp_grad,
            }
            for sv in solvers:
                rec = run_solver_subprocess(npz_p, sv, timeout_sec=TIMEOUT_SEC)
                g = rec.pop("_grad", None)
                if g is not None:
                    grads_saved[sv] = g
                day_rec["solvers"][sv] = rec

            # Compare ALL solvers against production ev_elim_hard_kkt (and ev_elim_sparse_soft)
            ref_g = ev_hk_grad
            for sv in solvers:
                if sv in grads_saved:
                    g = grads_saved[sv]
                    day_rec["solvers"][sv]["grad_cosine_vs_ev_hard_kkt"] = _cosine_sim(g, ref_g)
                    day_rec["solvers"][sv]["grad_rel_err_vs_ev_hard_kkt"] = float(np.linalg.norm(g - ref_g) / max(np.linalg.norm(ref_g), 1e-12))
                    day_rec["solvers"][sv]["grad_cosine_vs_ev_sparse_soft"] = _cosine_sim(g, ev_sp_grad)
            day_rec["ev_elim_production_timing"]["ev_sparse_vs_ev_hard_cosine"] = _cosine_sim(ev_sp_grad, ev_hk_grad)

            if n_eff_tgt == 2:
                top_slots = np.argsort(np.abs(ref_g))[-12:]
                fd_vals, ok_slots, fd_skipped = [], [], []
                for j in top_slots:
                    xp = xh.copy(); xp[j] += 1e-3
                    xm = xh.copy(); xm[j] -= 1e-3
                    sp_p = solve_sparse_qp_gurobi_v4(sqp.P_sp, sqp.q, sqp.A_sp, sqp.b0 + sqp.B_sp @ xp, sqp.G_sp, sqp.h0 + sqp.H_sp @ xp, need_duals=False, dual_reductions_retry=True)
                    sp_m = solve_sparse_qp_gurobi_v4(sqp.P_sp, sqp.q, sqp.A_sp, sqp.b0 + sqp.B_sp @ xm, sqp.G_sp, sqp.h0 + sqp.H_sp @ xm, need_duals=False, dual_reductions_retry=True)
                    if sp_p["status"] != "optimal" or sp_m["status"] != "optimal":
                        fd_skipped.append({"slot": int(j), "st_p": sp_p["status"], "st_m": sp_m["status"]})
                        continue
                    fd_vals.append((float(np.dot(u_vec, sp_p["x"])) - float(np.dot(u_vec, sp_m["x"]))) / (2e-3))
                    ok_slots.append(int(j))
                if ok_slots:
                    fd_arr = np.asarray(fd_vals)
                    ok_idx = np.asarray(ok_slots, dtype=int)
                    fd_info = {
                        "n_slots_requested": 12,
                        "n_slots_ok": len(ok_slots),
                        "slot_indices": ok_slots,
                        "skipped_slots": fd_skipped,
                        "eps": 1e-3,
                        "fd_norm_slots": float(np.linalg.norm(fd_arr)),
                        "per_solver_cosine_vs_fd": {sv: _cosine_sim(g[ok_idx], fd_arr) for sv, g in grads_saved.items()},
                        "per_solver_rel_err_vs_fd": {sv: float(np.linalg.norm(g[ok_idx] - fd_arr) / max(np.linalg.norm(fd_arr), 1e-12)) for sv, g in grads_saved.items()},
                    }
            day_rec["central_fd_spot_check"] = fd_info
            days_out[dstr] = day_rec
            print(f"\n  DAY {dstr} (n_eff={day_rec['n_present']}, n={sqp.n}, p={sqp.p_eq}, m={sqp.m_in}):")
            print(f"    ev_elim (1x eq={t_eq_factor:.3f}s) | hk={t_ev_hk:.3f}s | sp={t_ev_sp:.3f}s | cos(sp,hk)={day_rec['ev_elim_production_timing']['ev_sparse_vs_ev_hard_cosine']:.4f}")
            for sv in solvers:
                r = day_rec["solvers"][sv]
                print(
                    f"    {sv:<15} | st={r['status']:<8} | fwd={r.get('fwd_sec', 0.0):6.3f}s bwd={r.get('bwd_sec', 0.0):6.3f}s | "
                    f"rss={r.get('peak_rss_mib', 0.0):6.1f}MiB | cos_ev_hk={r.get('grad_cosine_vs_ev_hard_kkt')}"
                )
            if fd_info:
                print(f"    FD-12 cosines: {fd_info['per_solver_cosine_vs_fd']}")

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "zero_opfc_import_passed": bool(z["zero_opfc_import_passed"]),
        "env": {
            "python": sys.version.split()[0],
            "venv": "/tmp/v5_diffqp_env",
            "timeout_sec_per_day": TIMEOUT_SEC,
        },
        "api_compatibility_notes": {
            "optnet_qpth": "Dense PDIPM KKT solver (QPFunction); accepts (Q, q, G, h, A, b) on CPU/GPU float64; does NOT exploit sparsity.",
            "dqp_official": "Official cwmagoon/dQP (NeurIPS 2025, arXiv:2410.06324); accepts sparse CSC (Q, q, G, h, A, b) with Gurobi forward + reduced active-set KKT backward (falls back to scipy LSQ when weakly active or nEq_reduce > n).",
            "dxpp_official": "Official mmmmmmlinghu/dXPP (ICML 2026); accepts sparse CSC (Q, q, G, h, A, b) with Gurobi forward + penalty-smoothed full primal Hessian backward (H = Q + G_act^T W_ineq G_act + A^T W_eq A; beta=1e-4, penalty_coeff=10.0).",
        },
        "toy_24h_accuracy": toy_results,
        "microgrid_144slot_5days": days_out,
        "wall_sec": float(time.perf_counter() - t_all),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(sanitize_json(report), indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[STEP 3 DONE] Saved {OUT_PATH} ({report['wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
