# -*- coding: utf-8 -*-
"""
Exact parity verification between src/route_b/rts_gmlc_v2_qp.py implementations
and the OFFICIAL cloned GitHub packages:
  - cwmagoon/dQP (NeurIPS 2025)
  - mmmmmmlinghu/dXPP (ICML 2026)
across 20 representative RTS-GMLC N-1 SC-DC-OPF hours (both nominal & stressed).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "route_b"))
sys.path.insert(0, "/tmp/rb_repos/dQP")
sys.path.insert(0, "/tmp/rb_repos/dXPP")

from rts_gmlc_v2_qp import RTSZeroLeakQPEngine, load_rts_network, make_gurobi_env


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    # Verify official modules import cleanly
    from src.penalty_smooth_qp import PenaltySmoothQP
    from dqp.dQP import build_settings, dQP_layer

    env = make_gurobi_env(threads=1)
    report = {}
    for regime, lte_scale, eps_quad in [
        ("nom_lte1.0_eq1e-4", 1.0, 1e-4),
        ("stress_lte0.85_eq1e-6", 0.85, 1e-6),
    ]:
        net = load_rts_network(n_n1_pairs=80, lte_scale=lte_scale, cont_scale=1.0)
        eng = RTSZeroLeakQPEngine(net, eps_quad=eps_quad, mu_adj=0.5)
        # Pick 20 evenly spaced hours across the year (incl. peak summer, winter, night, day)
        hrs = np.linspace(24, 8759, 20, dtype=int).tolist()
        dxpp_cos, dxpp_rel, dxpp_t_ours, dxpp_t_off = [], [], [], []
        dqp_cos, dqp_rel, dqp_lsq_ours, dqp_lsq_off, dqp_t_ours, dqp_t_off = [], [], 0, 0, [], []
        fd_cos_schur, fd_cos_dxpp = [], []
        n_sing = 0
        for h in hrs:
            xi = net.xi_rt[h]
            s = eng.solve_da(env, xi, need_duals=True)
            assert s["valid"], f"Hour {h} invalid!"
            pat = s["pat"]
            if pat.check_unreg_kkt_singular(s["slack"]):
                n_sing += 1
            rng = np.random.default_rng(1000 + h)
            u_pg = rng.normal(0.0, 10.0, size=pat.n_g)
            u = np.zeros(pat.n, dtype=np.float64)
            u[:pat.n_g] = u_pg

            # 1) Official dXPP vs our diff_rhs_dxpp_official (same primal/dual inputs via Gurobi/direct)
            t0 = time.perf_counter()
            g_dxpp_ours = pat.diff_rhs_dxpp_official(s["x"], s["b"], s["h"], s["lam"], s["mu"], u_pg, beta=1e-4, penalty_coeff=10.0)
            dxpp_t_ours.append((time.perf_counter() - t0) * 1000.0)

            Q_t = torch.tensor(pat.P_d, dtype=torch.float64)
            q_t = torch.tensor(pat.q, dtype=torch.float64)
            G_t = torch.tensor(pat.G_d, dtype=torch.float64)
            h_t = torch.tensor(s["h"], dtype=torch.float64, requires_grad=True)
            A_t = torch.tensor(pat.A_d, dtype=torch.float64)
            b_t = torch.tensor(s["b"], dtype=torch.float64, requires_grad=True)
            # Call PenaltySmoothQP using Gurobi (via qpsolvers) or direct clarabel/osqp
            t0 = time.perf_counter()
            x_off, _, _ = PenaltySmoothQP.apply(
                Q_t, q_t, G_t, h_t, A_t, b_t,
                "gurobi", {"FeasibilityTol": 1e-9, "OptimalityTol": 1e-9, "OutputFlag": 0, "Threads": 1},
                1e-4, 10.0, False, "scipy", s["x"], False, True,
            )
            (x_off @ torch.tensor(u, dtype=torch.float64)).backward()
            dxpp_t_off.append((time.perf_counter() - t0) * 1000.0)
            g_off_dxpp = pat.B_xi.T @ b_t.grad.numpy() + pat.H_xi.T @ h_t.grad.numpy()
            dxpp_cos.append(cos_sim(g_dxpp_ours["grad"], g_off_dxpp))
            r_dx = float(np.linalg.norm(g_dxpp_ours["grad"] - g_off_dxpp) / max(np.linalg.norm(g_off_dxpp), 1e-12))
            if r_dx > 0.05:
                print(f"  [dxpp rel={r_dx:.3f} h={h}] |ours|={np.linalg.norm(g_dxpp_ours['grad']):.3e} |off|={np.linalg.norm(g_off_dxpp):.3e}", flush=True)
            dxpp_rel.append(r_dx)

            # 2) Official dQP vs our diff_rhs_dqp_lsq
            t0 = time.perf_counter()
            g_dqp_ours = pat.diff_rhs_dqp_lsq(s["slack"], s["mu"], u_pg, eps_active=1e-5)
            dqp_t_ours.append((time.perf_counter() - t0) * 1000.0)
            dqp_lsq_ours += int(g_dqp_ours["used_lsq"])

            try:
                h_t2 = torch.tensor(s["h"], dtype=torch.float64, requires_grad=True)
                b_t2 = torch.tensor(s["b"], dtype=torch.float64, requires_grad=True)
                t0 = time.perf_counter()
                layer = dQP_layer(settings=build_settings(
                    solve_type="dense",
                    qp_solver="gurobi",
                    qp_solver_keywords={"FeasibilityTol": 1e-9, "OptimalityTol": 1e-9, "OutputFlag": 0, "Threads": 1},
                    eps_active=1e-5,
                    empty_batch=False,
                    dual_available=True,
                    lin_solver="scipy LU",
                ))
                dqp_out = layer(Q_t, q_t, G_t, h_t2, A_t, b_t2)
                x_dqp = dqp_out[0]
                (x_dqp @ torch.tensor(u, dtype=torch.float64)).backward()
                dqp_t_off.append((time.perf_counter() - t0) * 1000.0)
                if getattr(layer, "non_differentiable", False):
                    dqp_lsq_off += 1
                g_off_dqp = pat.B_xi.T @ b_t2.grad.numpy() + pat.H_xi.T @ h_t2.grad.numpy()
                dqp_cos.append(cos_sim(g_dqp_ours["grad"], g_off_dqp))
                dqp_rel.append(float(np.linalg.norm(g_dqp_ours["grad"] - g_off_dqp) / max(np.linalg.norm(g_off_dqp), 1e-12)))
            except Exception as e:
                print(f"  [dQP official err h={h}]: {type(e).__name__}: {e}", flush=True)

            # 3) Spot FD check on active non-degenerate & all hours for Schur/dXPP
            if len(fd_cos_schur) < 5:
                eps_fd = 1e-2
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
                nz = xi >= 1.0
                g_hk = pat.diff_rhs_schur((s["slack"] <= 1e-6).astype(np.float64), u_pg, eps_cut=0.5)["grad"]
                fd_cos_schur.append(cos_sim(g_hk[nz], g_fd[nz]))
                fd_cos_dxpp.append(cos_sim(g_dxpp_ours["grad"][nz], g_fd[nz]))

        eng.dispose_all()
        rec = {
            "n_hours": len(hrs),
            "oracle_unreg_sing_pct": 100.0 * n_sing / len(hrs),
            "dxpp_cos_mean": float(np.mean(dxpp_cos)), "dxpp_cos_min": float(np.min(dxpp_cos)),
            "dxpp_rel_max": float(np.max(dxpp_rel)),
            "dxpp_ours_ms": float(np.mean(dxpp_t_ours)), "dxpp_official_fwd_bwd_ms": float(np.mean(dxpp_t_off)),
            "dqp_cos_mean": float(np.mean(dqp_cos)) if dqp_cos else None,
            "dqp_cos_min": float(np.min(dqp_cos)) if dqp_cos else None,
            "dqp_rel_max": float(np.max(dqp_rel)) if dqp_rel else None,
            "dqp_lsq_ours": dqp_lsq_ours, "dqp_lsq_off": dqp_lsq_off,
            "dqp_ours_ms": float(np.mean(dqp_t_ours)),
            "dqp_official_fwd_bwd_ms": float(np.mean(dqp_t_off)) if dqp_t_off else None,
            "fd5_cos_schur": [round(v, 8) for v in fd_cos_schur],
            "fd5_cos_dxpp": [round(v, 8) for v in fd_cos_dxpp],
        }
        report[regime] = rec
        print(f"\n[{regime}] {json.dumps(rec, indent=2)}", flush=True)

    out_p = ROOT / "results" / "route_b_final_v1" / "official_dqp_dxpp_parity.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
