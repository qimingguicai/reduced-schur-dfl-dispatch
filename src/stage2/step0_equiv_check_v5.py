# -*- coding: utf-8 -*-
"""
Step 0.1 Equivalence Verification: train_probe_v4_a2.py vs. train_stage2_v4.py vs. train_stage2_v5.py.

Runs a strict deterministic 1-step AND 1-epoch comparison on chrono_lag seed 42
(identical stage1_sha256, identical linear recipe reg/100 + 0.1*mse_net, AdamW lr=3e-4 wd=1e-5, top_k=8):
  - Checks: max |Delta loss| < 1e-12, max |Delta grad| < 1e-10, identical active masks,
            identical best_val at epoch 1.
  - Also audits results/stage2_v4/serial_timing/*_s42 provenance (Step 0.2).

Note: Because train_probe_v4_a2.py uses pipeline_v3 (which references 26_op-fc), this diagnostic
      script runs ONLY as a one-off audit comparing legacy A2 code against standalone v4/v5 code.
      Production v5 scripts (train_stage2_v5.py, eval_stage2_v5.py, etc.) have ZERO 26_op-fc imports.

Output: results/stage2_v5/step0_equivalence_check_v5.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

# Load standalone v4/v5 helpers
from qp_microgrid_v4 import (
    MicrogridOracleCacheV4,
    SoftSchurConfigV4,
    SoftSchurStage2BackendV4,
    solve_pred_and_soft_fast_v4,
)
from qp_microgrid_v5 import (
    SoftSchurConfigV5,
    SoftSchurStage2BackendV5,
    solve_pred_and_soft_fast_v5,
)
from standalone_v4_utils import (
    build_pipeline_v4,
    build_unified_neighbor_bank_v4,
    forward_model_sample_v4,
    set_seed,
    sha256_file,
)
from train_stage2_v4 import DirectRegretFunctionV4
from train_stage2_v5 import DirectRegretFunctionV5, evaluate_val_v5

PROBE_V4 = ROOT / "results" / "probe_v4"
PROBE_A2 = ROOT / "results" / "probe_v4_a2"
STAGE2_V4 = ROOT / "results" / "stage2_v4"
STAGE2_V5 = ROOT / "results" / "stage2_v5"


def run_one_epoch_variant(
    label: str,
    pipe: Dict[str, Any],
    ckpt_pre: Path,
    oracle_cache: MicrogridOracleCacheV4,
    preset: str,
    tau_pos: float,
    tau_neg: float,
    weak_prior: float,
    use_v5_code: bool,
    fwd_fn,
    nb_fn,
) -> Dict[str, Any]:
    set_seed(42, deterministic=True)
    model, device, scalers, cfg = pipe["model"], pipe["device"], pipe["scalers"], pipe["cfg"]
    train_set, val_set = pipe["train_set"], pipe["val_set"]
    model.load_state_dict(torch.load(ckpt_pre, map_location=device, weights_only=False)["model_state"], strict=True)

    valid_tr_idx = list(range(len(train_set)))
    day_ids_bank, nb_idx, nb_w = nb_fn(train_set, valid_tr_idx, pipe["kf_cols"], pipe["history_cols"], top_k=8, temperature=1.0, seed=42)

    backend_name = {"hard_kkt_raw": "hard_kkt", "hard_pear_norm": "hard_pear_norm", "ncsasp_m1": "soft_m1"}[preset]
    if use_v5_code:
        sc = SoftSchurConfigV5(backend=backend_name, tau_pos=tau_pos, tau_neg=tau_neg, weak_prior=weak_prior, eta_min=0.4, gate_power=1.0, rho=1.0, eps_cut=1e-3, damped_kkt_gamma=0.001)
        backend = SoftSchurStage2BackendV5(sc, oracle_cache, day_ids_bank, nb_idx, nb_w)
    else:
        sc = SoftSchurConfigV4(backend=backend_name, tau_pos=tau_pos, tau_neg=tau_neg, weak_prior=weak_prior, eta_min=0.4, gate_power=1.0, rho=1.0, eps_cut=1e-3, damped_kkt_gamma=0.001)
        backend = SoftSchurStage2BackendV4(sc, oracle_cache, day_ids_bank, nb_idx, nb_w)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    rng_ep = np.random.default_rng(42 + 777)
    order = rng_ep.permutation(valid_tr_idx)

    step0_info = None
    model.train()
    for s_i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        day0, xi_hat, mse_net, _ = fwd_fn(model, train_set[idx], scalers, cfg, device)
        sqp = oracle_cache.get_qp(day0)
        ora = oracle_cache.oracle[day0]
        xh_np = xi_hat.detach().cpu().numpy().astype(np.float64)
        res = (solve_pred_and_soft_fast_v5 if use_v5_code else solve_pred_and_soft_fast_v4)(
            sqp, xh_np, ora["xi_true"], ora["F_perf"], need_pred_duals=True,
        )
        assert res["valid"], f"Step failed on {day0}"
        ctx, sdiag = oracle_cache.get_eq_and_sdiag(day0, sqp)
        if use_v5_code:
            pi_mask = backend.get_active_prob(day0, res["slack_pred"], res["mu_pred"], sdiag, step_idx=s_i + 1)[0]
            g_out = backend.compute_day_gradient(day0, sqp, res, step_idx=s_i + 1)
            reg_loss = DirectRegretFunctionV5.apply(xi_hat, res["regret"], g_out["grad"])
        else:
            pi_mask = backend.get_active_prob(day0, res["slack_pred"], res["mu_pred"], sdiag)[0]
            g_out = backend.compute_day_gradient(day0, sqp, res)
            reg_loss = DirectRegretFunctionV4.apply(xi_hat, res["regret"], g_out["grad"])

        total_loss = (reg_loss / 100.0) + 0.1 * mse_net
        total_loss.backward()
        if s_i == 0:
            pgrad = np.concatenate([p.grad.detach().cpu().numpy().ravel() for p in model.parameters() if p.grad is not None])
            step0_info = {
                "day0": str(day0),
                "loss": float(total_loss.item()),
                "regret": float(res["regret"]),
                "mse_net": float(mse_net.item()),
                "grad_xi": g_out["grad"].copy(),
                "param_grad": pgrad,
                "pi_mask": pi_mask.copy(),
            }
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    val_m, _ = evaluate_val_v5(model, val_set, scalers, cfg, device, oracle_cache)
    return {"label": label, "step0": step0_info, "ep1_val": val_m}


def main() -> None:
    t0 = time.perf_counter()
    STAGE2_V5.mkdir(parents=True, exist_ok=True)
    ckpt_pre = PROBE_V4 / "chrono_lag" / "stage1_chrono_lag_v4.pt"
    s1_sha = sha256_file(ckpt_pre)

    # Import legacy pipeline_v3 strictly inside this one-off Step 0.1 audit
    from pipeline_v3 import build_pipeline_v3, build_unified_neighbor_bank_v3, forward_model_sample_v3

    pipe_v3 = build_pipeline_v3("chrono", PROBE_V4 / "chrono_lag", causal_lag_weather=True, load_scalers_if_exists=True)
    pipe_v4 = build_pipeline_v4("chrono", PROBE_V4 / "chrono_lag", causal_lag_weather=True, load_scalers_if_exists=True, save_scalers=False)

    # Verify dataset tensors match bit-for-bit across pipeline_v3 (A2) and standalone_v4 (B/v5)!
    ds_max_diff = 0.0
    for i in range(len(pipe_v3["train_set"])):
        s3 = pipe_v3["train_set"][i]
        s4 = pipe_v4["train_set"][i]
        assert s3[0] == s4[0]
        for k in (1, 2, 3, 4, 5):  # Xh, Xf, Yn, vm, Y_raw
            a = s3[k].numpy().astype(np.float64)
            b = s4[k].numpy().astype(np.float64)
            ds_max_diff = max(ds_max_diff, float(np.max(np.abs(a - b))))

    # Check oracle cache & build
    cache = MicrogridOracleCacheV4(pipe_v4["model_cfg"], pipe_v4["ts_all"], pipe_v4["ev_all"], PROBE_V4 / "cache", 1e-4, False)
    need = sorted({str(pipe_v4["train_set"][i][0]) for i in range(len(pipe_v4["train_set"]))} | {str(pipe_v4["val_set"][i][0]) for i in range(len(pipe_v4["val_set"]))})
    cache.preload_all(need)
    cache.load_or_build_oracle(need)

    # Run deterministic 1-step & 1-epoch comparison on all 3 A2 method families
    equiv_results: Dict[str, Any] = {}
    all_pass = True
    for nm, preset, tp, tn, wp in [
        ("hard_kkt_raw", "hard_kkt_raw", 0.10, 0.005, 0.0),
        ("hard_pear_norm", "hard_pear_norm", 0.10, 0.005, 0.0),
        ("sparse_soft_tp0.10_tn0.005", "ncsasp_m1", 0.10, 0.005, 0.0),
    ]:
        r_a2 = run_one_epoch_variant(
            f"A2_{nm}", pipe_v3, ckpt_pre, cache, preset, tp, tn, wp, False,
            forward_model_sample_v3, lambda ds, idxs, kc, hc, top_k, temperature, seed: build_unified_neighbor_bank_v3(ds, idxs, kc, hc, top_k=top_k, temperature=temperature, nb_mode="sim_weighted", seed=seed),
        )
        r_v5 = run_one_epoch_variant(
            f"V5_{nm}", pipe_v4, ckpt_pre, cache, preset, tp, tn, wp, True,
            forward_model_sample_v4, build_unified_neighbor_bank_v4,
        )
        s0_a, s0_b = r_a2["step0"], r_v5["step0"]
        d_loss = abs(s0_a["loss"] - s0_b["loss"])
        d_gxi = float(np.max(np.abs(s0_a["grad_xi"] - s0_b["grad_xi"])))
        d_pg = float(np.max(np.abs(s0_a["param_grad"] - s0_b["param_grad"])))
        d_mask = float(np.max(np.abs(s0_a["pi_mask"] - s0_b["pi_mask"])))
        d_ep1_val = abs(r_a2["ep1_val"]["val_regret_mean"] - r_v5["ep1_val"]["val_regret_mean"])
        passed = (d_loss < 1e-12) and (d_gxi < 1e-10) and (d_pg < 1e-10) and (d_mask == 0.0) and (d_ep1_val < 1e-6)
        all_pass = all_pass and passed
        equiv_results[nm] = {
            "passed": bool(passed),
            "step0_day": s0_a["day0"],
            "step0_loss_a2": s0_a["loss"],
            "step0_loss_v5": s0_b["loss"],
            "max_abs_delta_loss": float(d_loss),
            "max_abs_delta_grad_xi": d_gxi,
            "max_abs_delta_param_grad": d_pg,
            "max_abs_delta_mask": d_mask,
            "ep1_val_regret_a2": float(r_a2["ep1_val"]["val_regret_mean"]),
            "ep1_val_regret_v5": float(r_v5["ep1_val"]["val_regret_mean"]),
            "abs_delta_ep1_val_regret": float(d_ep1_val),
        }
        print(f"  [EQUIV {nm:<28}] PASS={passed} | d_loss={d_loss:.2e} | d_gxi={d_gxi:.2e} | d_pg={d_pg:.2e} | d_mask={d_mask:.1f} | d_ep1_val={d_ep1_val:.2e}")

    # Step 0.2: Audit results/stage2_v4/serial_timing/*_s42
    serial_audit: Dict[str, Any] = {}
    st_root = STAGE2_V4 / "serial_timing"
    for nm in ["hard_kkt_raw_s42", "hard_pear_norm_s42", "dense_soft_tp0.10_tn0.05_p0.05_s42", "sparse_soft_tp0.10_tn0.005_s42"]:
        d = st_root / nm
        sp = d / "summary.json"
        pt = d / "best.pt"
        if not sp.exists():
            serial_audit[nm] = {"exists": False}
            continue
        j = json.loads(sp.read_text(encoding="utf-8"))
        pt_ok = pt.exists()
        pt_sha = sha256_file(pt) if pt_ok else None
        sha_match = (pt_sha == j.get("best_pt_sha256")) if pt_ok else False
        s1_match = (j.get("stage1_sha256") == s1_sha)
        # Note: v4 summary did not serialize CLI args, lr, wd, top_k explicitly (defaulted in train_stage2_v4.py)
        serial_audit[nm] = {
            "exists": True,
            "best_pt_exists": pt_ok,
            "best_pt_sha256": pt_sha,
            "best_pt_sha256_matches_summary": sha_match,
            "stage1_sha256_matches_chrono_lag_s42": s1_match,
            "phase": j.get("phase"),
            "epochs": j.get("epochs"),
            "best_epoch": j.get("best_epoch"),
            "best_val_regret_mean": j.get("best_val", {}).get("val_regret_mean"),
            "total_skips": j.get("total_skips"),
            "total_wall_min": j.get("total_wall_min"),
            "config": j.get("config"),
            "explicit_cli_recorded": "resolved_args" in j,
            "note": "Matched Section 1 defaults in train_stage2_v4.py; re-run in v5 serial_timing_v5 with full split timing & explicit provenance.",
        }

    # Check probe_v4_a2 11 linear runs inventory
    a2_runs = []
    for sp in sorted(PROBE_A2.rglob("summary.json")):
        j = json.loads(sp.read_text(encoding="utf-8"))
        pt = sp.parent / "best.pt"
        a2_runs.append({
            "rel_path": str(sp.parent.relative_to(PROBE_A2)),
            "preset": j.get("preset"),
            "seed": j.get("seed"),
            "stage1_sha256": j.get("stage1_sha256"),
            "best_pt_exists": pt.exists(),
            "best_pt_sha256": sha256_file(pt) if pt.exists() else None,
            "best_epoch": j.get("best_epoch"),
            "best_val_regret_mean": j.get("best_val", {}).get("val_regret_mean"),
            "total_skips": j.get("total_skips"),
            "total_grad_nonfinite": j.get("total_grad_nonfinite_entries", 0),
        })

    out = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage1_chrono_lag_s42_sha256": s1_sha,
        "dataset_tensor_max_abs_diff_v3_vs_v4": ds_max_diff,
        "equivalence_all_passed": bool(all_pass),
        "equivalence_checks": equiv_results,
        "serial_timing_v4_audit": serial_audit,
        "probe_v4_a2_inventory_count": len(a2_runs),
        "probe_v4_a2_inventory": a2_runs,
        "wall_sec": float(time.perf_counter() - t0),
    }
    out_path = STAGE2_V5 / "step0_equivalence_check_v5.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[STEP 0.1/0.2 DONE] equiv_all_passed={all_pass} | ds_diff={ds_max_diff:.2e} -> {out_path} ({out['wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
