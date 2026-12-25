# -*- coding: utf-8 -*-
"""
Paper 2 (NC-SASP) Round 4 Clean Re-Run Trainer (v5, Route A).

SINGLE LOCKED TRAINING RECIPE (Section 1 of ROUND4_CLEAN_RERUN_TASK_V5.md):
  - loss_formula = "total_loss = (reg_loss / 100.0) + 0.1 * mse_net"  (or "mse_net" for --preset mse_only)
  - Optimizer    = AdamW(lr=3e-4, weight_decay=1e-5)
  - Epochs       = 15; best checkpoint selected strictly by 2021 val regret mean
  - grad_clip    = 1.0 (recorded explicitly)
  - M2 retrieval = top_k=8, temperature=1.0, eta_min=0.4, gate_power=1.0
  - hard_pear_norm = valid & (s/sqrt(s0) < mu*sqrt(s0)); also logs diff vs mu_tilde > 1e-7
  - Non-finite grad guard = count BEFORE handling, SKIP opt.step() (never zero-fill and update!)
  - Solve accounting = separate attempted/successful/failed pred, recourse, warm-cache, and val calls
  - Timing split = warm_cache_sec, gurobi_pred_sec, gurobi_recourse_sec, linalg_backward_sec, pytorch_step_sec, val_eval_sec
  - ZERO 26_op-fc runtime imports (verified at startup).
  - ALL outputs written strictly under results/stage2_v5/.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pickle
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gurobipy as gp
import numpy as np
import scipy
import torch
from torch.autograd import Function

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

from qp_microgrid_v5 import (
    DT_H,
    GUROBI_THREADS,
    MicrogridOracleCacheV4 as MicrogridOracleCacheV5,
    SoftSchurConfigV5,
    SoftSchurStage2BackendV5,
    solve_pred_and_soft_fast_v5,
)
from standalone_v4_utils import (
    build_pipeline_v4,
    build_unified_neighbor_bank_v4,
    forward_model_sample_v4,
    retrieve_topk_from_embs_v4,
    extract_unified_day_embeddings_v4,
    set_seed,
    sha256_file,
    verify_zero_opfc_imports,
)

PROBE_V4_ROOT = ROOT / "results" / "probe_v4"
PROBE_A2_ROOT = ROOT / "results" / "probe_v4_a2"
STAGE2_V4_ROOT = ROOT / "results" / "stage2_v4"
STAGE2_V5_ROOT = ROOT / "results" / "stage2_v5"

LOCKED_LOSS_FORMULA = "total_loss = (reg_loss / 100.0) + 0.1 * mse_net"
LOCKED_MSE_ONLY_FORMULA = "total_loss = mse_net"


class DirectRegretFunctionV5(Function):
    @staticmethod
    def forward(ctx, xi_hat: torch.Tensor, regret_val: float, grad_xi_hat_np: np.ndarray) -> torch.Tensor:
        ctx.grad_xi = torch.as_tensor(grad_xi_hat_np, dtype=xi_hat.dtype, device=xi_hat.device)
        return torch.tensor(float(regret_val), dtype=xi_hat.dtype, device=xi_hat.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.grad_xi, None, None


def get_peak_rss_bytes() -> int:
    try:
        import psutil
        mi = psutil.Process(os.getpid()).memory_info()
        return int(getattr(mi, "peak_wset", mi.rss))
    except Exception:
        pass
    if sys.platform.startswith("win"):
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        pmc = PMC(); pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize)
        return 0
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def collect_env_meta_v5() -> Dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ram_gib = None
    try:
        import psutil
        ram_gib = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor() or platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "ram_gib": ram_gib,
        "gpu": gpu_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gurobi": ".".join(str(x) for x in gp.gurobi.version()),
        "gurobi_threads": int(GUROBI_THREADS),
    }


def parse_protocol(proto: str) -> Tuple[str, bool]:
    if proto == "chrono_lag":
        return "chrono", True
    if proto == "chrono_obs":
        return "chrono", False
    if proto == "stratified":
        return "stratified", False
    raise ValueError(f"Unsupported protocol: {proto}")


def get_scaler_dir(proto: str) -> Path:
    if proto in ("chrono_lag", "chrono_obs") and (PROBE_V4_ROOT / proto).exists():
        return PROBE_V4_ROOT / proto
    return STAGE2_V4_ROOT / proto


def resolve_stage1_ckpt(proto: str, seed: int, override: str = "") -> Path:
    if override:
        return Path(override)
    candidates = [
        STAGE2_V5_ROOT / proto / f"stage1_{proto}_v5_s{seed}.pt",
        STAGE2_V4_ROOT / proto / f"stage1_{proto}_v4_s{seed}.pt",
        PROBE_A2_ROOT / proto / f"stage1_{proto}_v4_s{seed}.pt",
    ]
    if seed == 42 and proto in ("chrono_lag", "chrono_obs"):
        candidates.append(PROBE_V4_ROOT / proto / f"stage1_{proto}_v4.pt")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Missing Stage-1 checkpoint for {proto} s{seed}; checked {candidates}")


def build_neighbor_bank_v5(
    train_set,
    valid_train_indices: List[int],
    kf_cols: List[str],
    history_cols: List[str],
    top_k: int = 8,
    temperature: float = 1.0,
    nb_mode: str = "sim_weighted",
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, np.ndarray]]:
    assert nb_mode in ("sim_weighted", "rand_uniform"), f"Unsupported nb_mode: {nb_mode}"
    day_ids, embs = extract_unified_day_embeddings_v4(train_set, valid_train_indices, kf_cols, history_cols)
    if nb_mode == "sim_weighted":
        nb_arr, nb_w = retrieve_topk_from_embs_v4(embs, embs, top_k=top_k, temperature=temperature, exclude_self=True)
        nb_indices: Dict[str, List[str]] = {}
        nb_weights: Dict[str, np.ndarray] = {}
        for i, did in enumerate(day_ids):
            chosen = [day_ids[j] for j in nb_arr[i]]
            w = nb_w[i][:len(chosen)].copy()
            w = w / max(float(w.sum()), 1e-12)
            nb_indices[did] = chosen
            nb_weights[did] = w
        return day_ids, nb_indices, nb_weights

    # rand_uniform: 8 uniformly random distinct training days (excluding self)
    rng = np.random.default_rng(int(seed) + 9999)
    nb_indices = {}
    nb_weights = {}
    for did in day_ids:
        pool = [d for d in day_ids if d != did]
        chosen = list(rng.choice(pool, size=min(int(top_k), len(pool)), replace=False))
        w = np.ones(len(chosen), dtype=np.float64) / max(len(chosen), 1)
        nb_indices[did] = chosen
        nb_weights[did] = w
    return day_ids, nb_indices, nb_weights


def get_preset_config_v5(name: str, args) -> SoftSchurConfigV5:
    base = dict(
        tau_pos=float(args.tau_pos),
        tau_neg=float(args.tau_neg),
        weak_prior=float(args.weak_prior),
        eta_min=float(args.eta_min),
        gate_power=float(args.gate_power),
        rho=float(args.rho),
        eps_cut=float(args.eps_cut),
        damped_kkt_gamma=float(args.damped_gamma),
    )
    presets = {
        "hard_kkt_raw": SoftSchurConfigV5(backend="hard_kkt", **base),
        "damped_hard_kkt": SoftSchurConfigV5(backend="damped_hard_kkt", **base),
        "hard_pear_raw": SoftSchurConfigV5(backend="hard_pear_raw", **base),
        "hard_pear_norm": SoftSchurConfigV5(backend="hard_pear_norm", **base),
        "ncsasp_m1": SoftSchurConfigV5(backend="soft_m1", **base),
        "ncsasp_fixed": SoftSchurConfigV5(backend="nc_sasp_fixed", **base),
        "ncsasp_gated": SoftSchurConfigV5(backend="nc_sasp_gated", **base),
        "mse_only": SoftSchurConfigV5(backend="mse_only", **base),
    }
    if name not in presets:
        raise ValueError(f"Unknown v5 preset {name!r}. Valid: {sorted(presets)}")
    return presets[name]


def evaluate_val_v5(
    model: torch.nn.Module,
    val_set,
    scalers: Dict[str, Any],
    cfg,
    device: torch.device,
    oracle_cache: MicrogridOracleCacheV5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval()
    regs, mses, em_kwhs, curt_kwhs, shed_kwhs = [], [], [], [], []
    n_att_p = n_att_r = n_fail_p = n_fail_r = 0
    g_pred_sec = g_rec_sec = 0.0
    fail_p_st: Dict[str, int] = {}
    fail_r_st: Dict[str, int] = {}

    with torch.no_grad():
        for idx in range(len(val_set)):
            day0, xi_hat, mse_net, _ = forward_model_sample_v4(model, val_set[idx], scalers, cfg, device)
            sqp = oracle_cache.get_qp(day0)
            ora = oracle_cache.oracle[day0]
            res = solve_pred_and_soft_fast_v5(
                sqp, xi_hat.detach().cpu().numpy().astype(np.float64), ora["xi_true"], ora["F_perf"],
                need_pred_duals=False,
            )
            n_att_p += int(res["attempted_pred"])
            n_att_r += int(res["attempted_recourse"])
            g_pred_sec += float(res["gurobi_pred_ms"]) / 1000.0
            g_rec_sec += float(res["gurobi_recourse_ms"]) / 1000.0
            if not res["valid"]:
                if res["attempted_recourse"] == 0:
                    n_fail_p += 1
                    rk = str(res["reason"])
                    fail_p_st[rk] = fail_p_st.get(rk, 0) + 1
                else:
                    n_fail_r += 1
                    rk = str(res["reason"])
                    fail_r_st[rk] = fail_r_st.get(rk, 0) + 1
                continue
            regs.append(float(res["regret"]))
            mses.append(float(mse_net.item()))
            sx = sqp.split_x(res["x_soft"])
            em_kwhs.append(float(DT_H * np.sum(np.maximum(sx["p_em"], 0.0))))
            curt_kwhs.append(float(DT_H * np.sum(sx["p_curt"])))
            shed_kwhs.append(float(DT_H * np.sum(sx["p_shed"])))

    arr = np.asarray(regs, dtype=np.float64)
    k10 = max(1, int(np.ceil(0.10 * arr.size))) if arr.size else 1
    metrics = {
        "n_val": int(arr.size),
        "n_val_failed": int(n_fail_p + n_fail_r),
        "val_regret_mean": float(np.mean(arr)) if arr.size else float("nan"),
        "val_regret_median": float(np.median(arr)) if arr.size else float("nan"),
        "val_regret_top10": float(np.mean(np.sort(arr)[-k10:])) if arr.size else float("nan"),
        "val_mse_net": float(np.mean(mses)) if mses else float("nan"),
        "val_em_kwh_total": float(np.sum(em_kwhs)) if em_kwhs else 0.0,
        "val_curt_kwh_mean": float(np.mean(curt_kwhs)) if curt_kwhs else 0.0,
        "val_shed_kwh_mean": float(np.mean(shed_kwhs)) if shed_kwhs else 0.0,
    }
    stats = {
        "attempted_pred": n_att_p,
        "attempted_recourse": n_att_r,
        "failed_pred": n_fail_p,
        "failed_recourse": n_fail_r,
        "fail_pred_by_reason": fail_p_st,
        "fail_recourse_by_reason": fail_r_st,
        "gurobi_pred_sec": g_pred_sec,
        "gurobi_recourse_sec": g_rec_sec,
    }
    return metrics, stats


def warm_populate_conf_cache_v5(
    model: torch.nn.Module,
    train_set,
    scalers: Dict[str, Any],
    cfg,
    device: torch.device,
    oracle_cache: MicrogridOracleCacheV5,
    backend: SoftSchurStage2BackendV5,
    valid_indices: List[int],
    cache_file: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if cache_file is not None and cache_file.exists():
        with open(cache_file, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict) and len(loaded) >= len(valid_indices):
            backend.conf_cache_shared.update(loaded)
            for did in loaded:
                backend.conf_cache_step[did] = 0
            return {
                "warm_cache_sec": float(time.perf_counter() - t0),
                "warm_cache_loaded_from_disk": True,
                "warm_cache_qp_solves": 0,
                "warm_cache_pred_solves": 0,
                "warm_cache_recourse_solves": 0,
                "warm_cache_entries": int(len(loaded)),
            }

    model.eval()
    n_att_p = n_att_r = 0
    g_p_sec = g_r_sec = 0.0
    with torch.no_grad():
        for idx in valid_indices:
            day0, xi_hat, _, _ = forward_model_sample_v4(model, train_set[idx], scalers, cfg, device)
            sqp = oracle_cache.get_qp(day0)
            ora = oracle_cache.oracle[day0]
            res = solve_pred_and_soft_fast_v5(
                sqp, xi_hat.detach().cpu().numpy().astype(np.float64), ora["xi_true"], ora["F_perf"],
                need_pred_duals=True,
            )
            n_att_p += int(res["attempted_pred"])
            n_att_r += int(res["attempted_recourse"])
            g_p_sec += float(res["gurobi_pred_ms"]) / 1000.0
            g_r_sec += float(res["gurobi_recourse_ms"]) / 1000.0
            if res["valid"]:
                _, sdiag = oracle_cache.get_eq_and_sdiag(day0, sqp)
                backend.update_conf_cache(day0, res["slack_pred"], res["mu_pred"], sdiag, step_idx=0)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(f"{cache_file.name}.tmp.{os.getpid()}")
        with open(tmp, "wb") as f:
            pickle.dump(backend.conf_cache_shared, f)
        try:
            os.replace(tmp, cache_file)
        except OSError:
            tmp.unlink(missing_ok=True)

    return {
        "warm_cache_sec": float(time.perf_counter() - t0),
        "warm_cache_loaded_from_disk": False,
        "warm_cache_qp_solves": int(n_att_p + n_att_r),
        "warm_cache_pred_solves": int(n_att_p),
        "warm_cache_recourse_solves": int(n_att_r),
        "warm_cache_gurobi_pred_sec": float(g_p_sec),
        "warm_cache_gurobi_recourse_sec": float(g_r_sec),
        "warm_cache_entries": int(len(backend.conf_cache_shared)),
    }


def run_train_v5(args) -> None:
    proto_mode, is_lag = parse_protocol(args.protocol)
    out_subdir = args.out_subdir if args.out_subdir else args.protocol
    out_base = STAGE2_V5_ROOT / out_subdir
    out_base.mkdir(parents=True, exist_ok=True)

    # Enforce Section 1 locked recipe unless explicitly overridden for diagnostic test
    if not args.allow_unlocked_recipe:
        assert abs(float(args.regret_scale) - 100.0) < 1e-12, f"Locked regret_scale=100.0, got {args.regret_scale}"
        assert abs(float(args.lambda_mse) - 0.1) < 1e-12 or args.preset == "mse_only", f"Locked lambda_mse=0.1, got {args.lambda_mse}"
        assert abs(float(args.lr) - 3e-4) < 1e-12, f"Locked lr=3e-4, got {args.lr}"
        assert abs(float(args.weight_decay) - 1e-5) < 1e-12, f"Locked wd=1e-5, got {args.weight_decay}"
        assert int(args.top_k) == 8, f"Locked top_k=8, got {args.top_k}"

    ckpt_pre = resolve_stage1_ckpt(args.protocol, args.seed, args.stage1_ckpt)
    ckpt_sha_full = sha256_file(ckpt_pre)
    ckpt_sha = ckpt_sha_full[:10]

    exp_tag = args.exp_name if args.exp_name else f"{args.preset}_tp{args.tau_pos:.2f}_tn{args.tau_neg:.3f}_p{args.weak_prior:.2f}_s{args.seed}"
    exp_dir = out_base / exp_tag
    if args.skip_if_done and (exp_dir / "summary.json").exists() and (exp_dir / "best.pt").exists():
        try:
            old_s = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
            if int(old_s.get("epochs", 0)) >= int(args.epochs) and old_s.get("phase") == "v5_route_a":
                print(f"[STAGE-2 V5] Already complete ({exp_dir}), skipping.")
                return
        except Exception:
            pass
    exp_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    sc_dir = get_scaler_dir(args.protocol)
    pipe = build_pipeline_v4(
        protocol=proto_mode,
        work_dir=sc_dir,
        causal_lag_weather=is_lag,
        load_scalers_if_exists=True,
        save_scalers=(args.protocol == "stratified"),
    )
    model, device, scalers, cfg = pipe["model"], pipe["device"], pipe["scalers"], pipe["cfg"]
    train_set, val_set = pipe["train_set"], pipe["val_set"]
    n_tr, n_va = len(train_set), len(val_set)

    pre_sd = torch.load(ckpt_pre, map_location=device, weights_only=False)["model_state"]
    model.load_state_dict(pre_sd, strict=True)

    oracle_cache = MicrogridOracleCacheV5(
        model_cfg=pipe["model_cfg"],
        ts_all=pipe["ts_all"],
        ev_all=pipe["ev_all"],
        cache_dir=PROBE_V4_ROOT / "cache",
        eps_ev_veh=float(args.eps_ev_veh),
        keep_zero_shed_vars=False,
    )
    need_ids = sorted(
        {str(train_set[i][0]) for i in range(n_tr)}
        | {str(val_set[i][0]) for i in range(n_va)}
    )
    oracle_cache.preload_all(need_ids)
    oracle_cache.load_or_build_oracle(need_ids)

    valid_tr_idx = list(range(n_tr))
    day_ids_bank, nb_indices, nb_weights = build_neighbor_bank_v5(
        train_set, valid_tr_idx, pipe["kf_cols"], pipe["history_cols"],
        top_k=int(args.top_k), temperature=float(args.nb_temperature),
        nb_mode=args.nb_mode, seed=args.seed,
    )

    ss_cfg = get_preset_config_v5(args.preset, args)
    backend = None if ss_cfg.backend == "mse_only" else SoftSchurStage2BackendV5(
        cfg=ss_cfg,
        oracle_cache=oracle_cache,
        day_ids_bank=day_ids_bank,
        nb_indices=nb_indices,
        nb_weights=nb_weights,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    loss_formula = LOCKED_MSE_ONLY_FORMULA if ss_cfg.backend == "mse_only" else LOCKED_LOSS_FORMULA
    print("\n" + "=" * 96)
    print(
        f"[STAGE-2 V5] {out_subdir}/{exp_tag} | proto={args.protocol} | backend={ss_cfg.backend} | "
        f"nb={args.nb_mode}(k={args.top_k}) | tp={ss_cfg.tau_pos} tn={ss_cfg.tau_neg} p0={ss_cfg.weak_prior} g={ss_cfg.damped_kkt_gamma} | "
        f"loss=({loss_formula}) | lr={args.lr} wd={args.weight_decay} | stage1={ckpt_pre.name}({ckpt_sha}) | seed={args.seed}"
    )
    print("=" * 96)

    t_wall_all0 = time.perf_counter()
    warm_info = {
        "warm_cache_sec": 0.0,
        "warm_cache_loaded_from_disk": False,
        "warm_cache_qp_solves": 0,
        "warm_cache_pred_solves": 0,
        "warm_cache_recourse_solves": 0,
        "warm_cache_entries": 0,
    }
    if backend is not None and ss_cfg.backend in ("nc_sasp_fixed", "nc_sasp_gated"):
        warm_path = None if args.no_warm_cache else (
            STAGE2_V5_ROOT / "cache" / f"warm_v5_{args.protocol}_{ckpt_sha}_{args.nb_mode}_k{args.top_k}_tp{ss_cfg.tau_pos:.2f}_tn{ss_cfg.tau_neg:.3f}_p{ss_cfg.weak_prior:.2f}_s{args.seed}.pkl"
        )
        warm_info = warm_populate_conf_cache_v5(
            model, train_set, scalers, cfg, device, oracle_cache, backend,
            valid_tr_idx, cache_file=warm_path,
        )

    t_v0 = time.perf_counter()
    ep0_val, ep0_vstats = evaluate_val_v5(model, val_set, scalers, cfg, device, oracle_cache)
    val_eval_sec_total = time.perf_counter() - t_v0
    print(
        f"  [Ep 00 / Stage-1] n_val={ep0_val['n_val']} | val_reg={ep0_val['val_regret_mean']:.2f} "
        f"(med={ep0_val['val_regret_median']:.2f}, top10={ep0_val['val_regret_top10']:.1f}) | "
        f"mse={ep0_val['val_mse_net']:.5f}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    history = [{"epoch": 0, **ep0_val}]
    best_val_reg = ep0_val["val_regret_mean"]
    best_epoch = 0
    best_metrics = dict(ep0_val)
    best_pt_path = exp_dir / "best.pt"
    torch.save({
        "epoch": 0,
        "seed": int(args.seed),
        "protocol": args.protocol,
        "stage1_ckpt": str(ckpt_pre),
        "stage1_sha256": ckpt_sha_full,
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "val": ep0_val,
        "causal_lag_weather": bool(is_lag),
        "preset": args.preset,
        "nb_mode": args.nb_mode,
        "top_k": int(args.top_k),
        "loss_formula": loss_formula,
        "config": asdict(ss_cfg),
    }, best_pt_path)

    hist_path = exp_dir / "history.jsonl"
    with open(hist_path, "w", encoding="utf-8") as hf:
        hf.write(json.dumps(history[0]) + "\n")

    rng_ep = np.random.default_rng(args.seed + 777)
    t_loop0 = time.perf_counter()

    # Exact solve & timing accounting (fixes train_stage2_v4.py pre-increment bug!)
    att_pred_tr = att_rec_tr = succ_pred_tr = succ_rec_tr = 0
    pred_fail_by_status: Dict[str, int] = {}
    rec_fail_by_status: Dict[str, int] = {}
    val_att_pred = int(ep0_vstats["attempted_pred"])
    val_att_rec = int(ep0_vstats["attempted_recourse"])
    val_fail_pred = int(ep0_vstats["failed_pred"])
    val_fail_rec = int(ep0_vstats["failed_recourse"])

    gurobi_pred_sec = 0.0
    gurobi_rec_sec = 0.0
    linalg_bwd_sec = 0.0
    pytorch_step_sec = 0.0

    total_effective_updates = 0
    total_skips_by_reason: Dict[str, int] = {}
    total_grad_nonfinite_entries = 0
    total_grad_nonfinite_steps_skipped = 0
    total_grad_clipped_entries = 0
    total_pear_mu_diff_rows = 0
    all_step_ms: List[float] = []
    all_ncand: List[int] = []
    all_nambig: List[int] = []
    m2_corrs: List[float] = []
    m2_biases: List[float] = []
    m2_ages: List[float] = []
    m2_pruned_ovr: List[int] = []

    global_step = 0
    run_epochs = int(args.max_epochs) if args.max_epochs > 0 else int(args.epochs)
    for epoch in range(1, run_epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        order = rng_ep.permutation(valid_tr_idx)

        tr_regs, tr_mses, tr_ncand, tr_nambig = [], [], [], []
        tr_chol_fb = 0
        ep_nonfinite = 0
        ep_nonfinite_skips = 0
        ep_clipped = 0
        skip_reasons: Dict[str, int] = {}

        def _skip(reason: str):
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            total_skips_by_reason[reason] = total_skips_by_reason.get(reason, 0) + 1

        for idx in order:
            global_step += 1
            t_st0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)

            t_pt0 = time.perf_counter()
            day0, xi_hat, mse_net, _ = forward_model_sample_v4(model, train_set[idx], scalers, cfg, device)
            pytorch_step_sec += (time.perf_counter() - t_pt0)

            if (not torch.isfinite(mse_net)) or (not torch.isfinite(xi_hat).all()):
                _skip("nonfinite_forward")
                continue

            if ss_cfg.backend == "mse_only":
                t_pt1 = time.perf_counter()
                mse_net.backward()
                p_nonfin = sum(int(torch.sum(~torch.isfinite(p.grad)).item()) for p in model.parameters() if p.grad is not None)
                if p_nonfin > 0:
                    ep_nonfinite += p_nonfin
                    ep_nonfinite_skips += 1
                    total_grad_nonfinite_entries += p_nonfin
                    total_grad_nonfinite_steps_skipped += 1
                    _skip("nonfinite_param_grad")
                    opt.zero_grad(set_to_none=True)
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                opt.step()
                pytorch_step_sec += (time.perf_counter() - t_pt1)
                total_effective_updates += 1
                tr_mses.append(float(mse_net.item()))
                all_step_ms.append((time.perf_counter() - t_st0) * 1000.0)
                continue

            sqp = oracle_cache.get_qp(day0)
            ora = oracle_cache.oracle[day0]
            xi_hat_np = xi_hat.detach().cpu().numpy().astype(np.float64)

            res_day = solve_pred_and_soft_fast_v5(
                sqp, xi_hat_np, ora["xi_true"], ora["F_perf"], need_pred_duals=True,
            )
            att_pred_tr += int(res_day["attempted_pred"])
            att_rec_tr += int(res_day["attempted_recourse"])
            gurobi_pred_sec += float(res_day["gurobi_pred_ms"]) / 1000.0
            gurobi_rec_sec += float(res_day["gurobi_recourse_ms"]) / 1000.0

            if not res_day["valid"]:
                rk = str(res_day["reason"])
                if res_day["attempted_recourse"] == 0:
                    pred_fail_by_status[rk] = pred_fail_by_status.get(rk, 0) + 1
                else:
                    succ_pred_tr += 1
                    rec_fail_by_status[rk] = rec_fail_by_status.get(rk, 0) + 1
                _skip(rk)
                continue

            succ_pred_tr += 1
            succ_rec_tr += 1

            g_out = backend.compute_day_gradient(day0, sqp, res_day, step_idx=global_step)
            grad_np = g_out["grad"]
            info = g_out["info"]
            linalg_bwd_sec += float(info["linalg_backward_ms"]) / 1000.0
            ep_nonfinite += int(info["n_grad_nonfinite"])
            total_grad_nonfinite_entries += int(info["n_grad_nonfinite"])
            ep_clipped += int(info["n_grad_clipped"])
            total_grad_clipped_entries += int(info["n_grad_clipped"])
            total_pear_mu_diff_rows += int(info.get("pear_mu_le_1e7_row_diff", 0))

            if info["chol_damp_used"] != 0.0:
                tr_chol_fb += 1
            if info.get("m2_diag") is not None:
                md = info["m2_diag"]
                if np.isfinite(md["nb_score_corr"]):
                    m2_corrs.append(float(md["nb_score_corr"]))
                m2_biases.append(float(md["nb_mean_bias"]))
                m2_ages.append(float(md["cache_age_mean"]))
                m2_pruned_ovr.append(int(md["n_pruned_overridden"]))

            # Strict non-finite gradient guard: SKIP optimizer step (NEVER zero-fill and update!)
            if info["skip_step"] or int(info["n_grad_nonfinite"]) > 0 or (not np.all(np.isfinite(grad_np))):
                ep_nonfinite_skips += 1
                total_grad_nonfinite_steps_skipped += 1
                _skip("nonfinite_grad")
                opt.zero_grad(set_to_none=True)
                continue

            t_pt2 = time.perf_counter()
            reg_loss = DirectRegretFunctionV5.apply(xi_hat, res_day["regret"], grad_np)
            total_loss = (reg_loss / float(args.regret_scale)) + float(args.lambda_mse) * mse_net
            if not torch.isfinite(total_loss):
                _skip("nonfinite_loss")
                opt.zero_grad(set_to_none=True)
                continue
            total_loss.backward()

            p_nonfin = sum(int(torch.sum(~torch.isfinite(p.grad)).item()) for p in model.parameters() if p.grad is not None)
            if p_nonfin > 0:
                ep_nonfinite += p_nonfin
                ep_nonfinite_skips += 1
                total_grad_nonfinite_entries += p_nonfin
                total_grad_nonfinite_steps_skipped += 1
                _skip("nonfinite_param_grad")
                opt.zero_grad(set_to_none=True)
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            pytorch_step_sec += (time.perf_counter() - t_pt2)

            total_effective_updates += 1
            tr_regs.append(float(res_day["regret"]))
            tr_mses.append(float(mse_net.item()))
            tr_ncand.append(int(info["n_cand"]))
            tr_nambig.append(int(info["n_ambig"]))
            all_ncand.append(int(info["n_cand"]))
            all_nambig.append(int(info["n_ambig"]))
            all_step_ms.append((time.perf_counter() - t_st0) * 1000.0)

        sch.step()
        t_ve0 = time.perf_counter()
        val_m, vstats = evaluate_val_v5(model, val_set, scalers, cfg, device, oracle_cache)
        val_eval_sec_total += (time.perf_counter() - t_ve0)
        val_att_pred += int(vstats["attempted_pred"])
        val_att_rec += int(vstats["attempted_recourse"])
        val_fail_pred += int(vstats["failed_pred"])
        val_fail_rec += int(vstats["failed_recourse"])

        ep_sec = time.perf_counter() - t_ep0
        n_skips = sum(skip_reasons.values())
        row = {
            "epoch": epoch,
            "train_updates": len(tr_regs) if ss_cfg.backend != "mse_only" else len(tr_mses),
            "train_skips": n_skips,
            "train_skip_reasons": skip_reasons,
            "train_regret_mean": float(np.mean(tr_regs)) if tr_regs else None,
            "train_mse_net": float(np.mean(tr_mses)) if tr_mses else None,
            "train_ncand_mean": float(np.mean(tr_ncand)) if tr_ncand else 0.0,
            "train_nambig_mean": float(np.mean(tr_nambig)) if tr_nambig else 0.0,
            "train_chol_fb": int(tr_chol_fb),
            "train_grad_nonfinite": int(ep_nonfinite),
            "train_grad_nonfinite_skips": int(ep_nonfinite_skips),
            "train_grad_clipped": int(ep_clipped),
            "epoch_sec": float(ep_sec),
            **val_m,
        }
        history.append(row)
        with open(hist_path, "a", encoding="utf-8") as hf:
            hf.write(json.dumps(row) + "\n")

        mark = ""
        if np.isfinite(val_m["val_regret_mean"]) and val_m["val_regret_mean"] < best_val_reg:
            best_val_reg = val_m["val_regret_mean"]
            best_epoch = epoch
            best_metrics = dict(val_m)
            torch.save({
                "epoch": epoch,
                "seed": int(args.seed),
                "protocol": args.protocol,
                "stage1_ckpt": str(ckpt_pre),
                "stage1_sha256": ckpt_sha_full,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "val": val_m,
                "causal_lag_weather": bool(is_lag),
                "preset": args.preset,
                "nb_mode": args.nb_mode,
                "top_k": int(args.top_k),
                "loss_formula": loss_formula,
                "config": asdict(ss_cfg),
            }, best_pt_path)
            mark = "  <-- BEST"

        tr_r_str = f"{row['train_regret_mean']:6.2f}" if row["train_regret_mean"] is not None else "   n/a"
        print(
            f"  [Ep {epoch:02d}/{run_epochs}] upd={row['train_updates']}/{n_tr} skip={n_skips} "
            f"tr_reg={tr_r_str} | val_reg={val_m['val_regret_mean']:6.2f} "
            f"(top10={val_m['val_regret_top10']:6.1f}, em={val_m['val_em_kwh_total']:4.1f}kWh) | "
            f"ncand={row['train_ncand_mean']:6.1f} amb={row['train_nambig_mean']:5.1f} | "
            f"mse={val_m['val_mse_net']:.5f} | {ep_sec:.1f}s{mark}"
        )

    train_loop_sec = time.perf_counter() - t_loop0
    total_wall_sec = time.perf_counter() - t_wall_all0
    rss_bytes = get_peak_rss_bytes()
    vram_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
    step_arr = np.asarray(all_step_ms, dtype=np.float64)
    z_chk = verify_zero_opfc_imports()

    summary = {
        "phase": "v5_route_a",
        "origin": "v5_fresh_locked_linear",
        "protocol": args.protocol,
        "out_subdir": out_subdir,
        "exp_name": exp_tag,
        "preset": args.preset,
        "seed": int(args.seed),
        "epochs": int(run_epochs),
        "planned_epochs": int(args.epochs),
        "n_train": int(n_tr),
        "n_val": int(n_va),
        "loss_formula": loss_formula,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lambda_mse": float(args.lambda_mse),
        "regret_scale": float(args.regret_scale),
        "grad_clip": float(args.grad_clip),
        "nb_mode": args.nb_mode,
        "top_k": int(args.top_k),
        "nb_temperature": float(args.nb_temperature),
        "conf_cache_update_timing": "inside compute_day_gradient, before opt.step()",
        "resolved_args": {k: v for k, v in vars(args).items()},
        "script_sha256": sha256_file(Path(__file__)),
        "qp_module_sha256": sha256_file(ROOT / "src" / "stage2" / "qp_microgrid_v5.py"),
        "utils_sha256": sha256_file(ROOT / "src" / "stage2" / "standalone_v4_utils.py"),
        "config_sha256": sha256_file(ROOT / "configs" / "model_v4.yaml"),
        "stage1_ckpt": str(ckpt_pre),
        "stage1_sha256": ckpt_sha_full,
        "best_pt_path": str(best_pt_path),
        "best_ckpt_sha256": sha256_file(best_pt_path),
        "config": asdict(ss_cfg),
        "best_epoch": int(best_epoch),
        "best_val": best_metrics,
        "best_val_regret_mean": float(best_val_reg),
        "ep0_val": ep0_val,
        "total_effective_updates": int(total_effective_updates),
        "total_skips": int(sum(total_skips_by_reason.values())),
        "skips_by_reason": total_skips_by_reason,
        "total_grad_nonfinite_entries": int(total_grad_nonfinite_entries),
        "total_grad_nonfinite_steps_skipped": int(total_grad_nonfinite_steps_skipped),
        "total_grad_clipped_entries": int(total_grad_clipped_entries),
        "hard_pear_mu_le_1e7_row_diff_total": int(total_pear_mu_diff_rows),
        "solve_accounting": {
            "train_attempted_pred_solves": int(att_pred_tr),
            "train_attempted_recourse_solves": int(att_rec_tr),
            "train_successful_pred_solves": int(succ_pred_tr),
            "train_successful_recourse_solves": int(succ_rec_tr),
            "train_pred_failed_by_status": pred_fail_by_status,
            "train_recourse_failed_by_status": rec_fail_by_status,
            "warm_cache_qp_solves": int(warm_info["warm_cache_qp_solves"]),
            "warm_cache_pred_solves": int(warm_info["warm_cache_pred_solves"]),
            "warm_cache_recourse_solves": int(warm_info["warm_cache_recourse_solves"]),
            "val_attempted_pred_solves": int(val_att_pred),
            "val_attempted_recourse_solves": int(val_att_rec),
            "val_failed_pred_solves": int(val_fail_pred),
            "val_failed_recourse_solves": int(val_fail_rec),
            "total_scheduled_qp_solves_incl_warm_val": int(
                att_pred_tr + att_rec_tr + warm_info["warm_cache_qp_solves"] + val_att_pred + val_att_rec
            ),
        },
        "m2_diagnostics": {
            "nb_score_corr_mean": float(np.mean(m2_corrs)) if m2_corrs else None,
            "nb_mean_bias": float(np.mean(m2_biases)) if m2_biases else None,
            "cache_age_steps_mean": float(np.mean(m2_ages)) if m2_ages else None,
            "pruned_rows_overridden_mean": float(np.mean(m2_pruned_ovr)) if m2_pruned_ovr else None,
        } if (backend is not None and ss_cfg.backend in ("nc_sasp_fixed", "nc_sasp_gated")) else None,
        "train_ncand_mean": float(np.mean(all_ncand)) if all_ncand else 0.0,
        "train_nambig_mean": float(np.mean(all_nambig)) if all_nambig else 0.0,
        "timing_breakdown": {
            "warm_cache_sec": float(warm_info["warm_cache_sec"]),
            "warm_cache_loaded_from_disk": bool(warm_info["warm_cache_loaded_from_disk"]),
            "gurobi_pred_sec": float(gurobi_pred_sec),
            "gurobi_recourse_sec": float(gurobi_rec_sec),
            "linalg_backward_sec": float(linalg_bwd_sec),
            "pytorch_step_sec": float(pytorch_step_sec),
            "val_eval_sec": float(val_eval_sec_total),
            "train_loop_sec": float(train_loop_sec),
            "total_wall_sec": float(total_wall_sec),
            "total_wall_min": float(total_wall_sec / 60.0),
            "step_ms_mean": float(np.mean(step_arr)) if step_arr.size else 0.0,
            "step_ms_median": float(np.median(step_arr)) if step_arr.size else 0.0,
            "step_ms_p90": float(np.percentile(step_arr, 90)) if step_arr.size else 0.0,
        },
        "memory": {
            "cpu_peak_rss_mib": float(rss_bytes / (1024.0 ** 2)),
            "cpu_peak_rss_gib": float(rss_bytes / (1024.0 ** 3)),
            "gpu_peak_vram_mib": float(vram_mib),
        },
        "zero_opfc_import_passed": bool(z_chk["zero_opfc_import_passed"]),
        "env": collect_env_meta_v5(),
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE V5] {out_subdir}/{exp_tag} | best_ep={best_epoch} | best_val={best_val_reg:.2f} | "
        f"skips={summary['total_skips']} | wall={total_wall_sec/60.0:.2f}m | "
        f"g_p={gurobi_pred_sec:.1f}s g_r={gurobi_rec_sec:.1f}s la={linalg_bwd_sec:.1f}s pt={pytorch_step_sec:.1f}s | "
        f"rss={summary['memory']['cpu_peak_rss_gib']:.2f}GiB vram={vram_mib:.1f}MiB"
    )


def main() -> None:
    z = verify_zero_opfc_imports()
    assert z["zero_opfc_import_passed"], f"26_op-fc runtime import detected: {z}"

    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["chrono_lag", "chrono_obs", "stratified"], required=True)
    ap.add_argument("--out-subdir", type=str, default="")
    ap.add_argument("--stage1-ckpt", type=str, default="")
    ap.add_argument("--preset", type=str, default="ncsasp_m1")
    ap.add_argument("--exp-name", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--lambda-mse", type=float, default=0.1)
    ap.add_argument("--regret-scale", type=float, default=100.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eps-ev-veh", type=float, default=1e-4)
    ap.add_argument("--tau-pos", type=float, default=0.10)
    ap.add_argument("--tau-neg", type=float, default=0.005)
    ap.add_argument("--weak-prior", type=float, default=0.0)
    ap.add_argument("--eta-min", type=float, default=0.4)
    ap.add_argument("--gate-power", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--eps-cut", type=float, default=1e-3)
    ap.add_argument("--damped-gamma", type=float, default=0.001)
    ap.add_argument("--nb-mode", choices=["sim_weighted", "rand_uniform"], default="sim_weighted")
    ap.add_argument("--nb-temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--no-warm-cache", action="store_true")
    ap.add_argument("--allow-unlocked-recipe", action="store_true")
    ap.add_argument("--skip-if-done", action="store_true")
    args = ap.parse_args()
    run_train_v5(args)


if __name__ == "__main__":
    main()
