# -*- coding: utf-8 -*-
"""
Paper 2 (NC-SASP) Route B Final Worker: Zero-Leakage RTS-GMLC 73-Bus N-1 SC-DC-OPF.

Features:
  - ZERO xi_rt leakage (pattern-cached RTSZeroLeakQPEngine; LRU 256 Gurobi model pairs -> <250 MB RAM/worker).
  - ZERO 26_op-fc runtime imports (verified explicitly at exit).
  - Full-year 2020, stride=2 (4,380 hours):
      * stratified: monthly-stratified chronological-block 70/10/20 (all 4 seasons)
      * chrono    : strict chronological 70/10/20 (Jan-Sep train, Sep-Oct val, Oct-Dec test)
  - Independent Stage-1 MSE pretraining per (suite, seed) saved to disk + SHA-256.
  - One locked linear training recipe across ALL methods:
      loss = (reg_loss / 1000.0) + 0.1 * mse_net, AdamW(lr=3e-4, wd=1e-5), clip=1.0, 15 epochs,
      best checkpoint selected strictly on Val regret_mean; non-finite grads skipped cleanly.
  - Exact official baselines verified against cloned repos:
      hard_kkt_raw, hard_pear_raw, hard_pear_norm, damped_hard_kkt,
      dqp_lsq_exact, dxpp_official, sparse_p005_cap099, sparse_p005_cap099_gated,
      sparse_p005_cap099_fixed_eta, sparse_p005_cap099_random_nb.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import gurobipy as gp
import numpy as np
import scipy
import torch
import torch.nn as nn
from torch.autograd import Function

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "route_b"))

from nc_sasp_core_rb import compute_m1_margins, compute_m2_consensus, hard_pear_active_set
from rts_gmlc_v2_qp import RTSZeroLeakQPEngine, load_rts_network, make_gurobi_env

OUT_ROOT = ROOT / "results" / "route_b_final_v1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DirectRegretFn(Function):
    @staticmethod
    def forward(ctx, xi_hat: torch.Tensor, regret: float, grad_np: np.ndarray) -> torch.Tensor:
        ctx.g = torch.as_tensor(grad_np, dtype=xi_hat.dtype, device=xi_hat.device)
        return torch.tensor(float(regret), dtype=xi_hat.dtype, device=xi_hat.device)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out * ctx.g, None, None


class ResidualForecaster(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 13, hid: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_feat: torch.Tensor, xi_da_std: torch.Tensor) -> torch.Tensor:
        return xi_da_std + self.net(x_feat)


def build_features_and_splits(net, protocol: str, stride: int = 2) -> Dict[str, Any]:
    n_h = net.xi_rt.shape[0]
    ts = net.timestamps
    hr = ts.hour.to_numpy(dtype=np.float64)
    doy = ts.dayofyear.to_numpy(dtype=np.float64)
    is_wk = (ts.dayofweek.to_numpy() >= 5).astype(np.float64)
    cal = np.column_stack([
        np.sin(2 * np.pi * hr / 24.0), np.cos(2 * np.pi * hr / 24.0),
        np.sin(2 * np.pi * doy / 366.0), np.cos(2 * np.pi * doy / 366.0),
        is_wk,
    ])
    xi_rt_lag = np.roll(net.xi_rt, 24, axis=0)
    all_idx = np.arange(24, n_h, stride)

    if protocol == "stratified":
        months = ts.month.to_numpy()[all_idx]
        tr_i, va_i, te_i = [], [], []
        for m in range(1, 13):
            mi = all_idx[months == m].copy()
            n_m = len(mi)
            n_tr = int(0.70 * n_m)
            n_va = max(1, int(0.10 * n_m))
            tr_i.extend(mi[:n_tr].tolist())
            va_i.extend(mi[n_tr:n_tr + n_va].tolist())
            te_i.extend(mi[n_tr + n_va:].tolist())
    elif protocol == "chrono":
        n_a = len(all_idx)
        n_tr = int(0.70 * n_a)
        n_va = int(0.10 * n_a)
        tr_i = all_idx[:n_tr].tolist()
        va_i = all_idx[n_tr:n_tr + n_va].tolist()
        te_i = all_idx[n_tr + n_va:].tolist()
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    xi_mean = net.xi_da[tr_i].mean(axis=0)
    xi_std = np.maximum(net.xi_da[tr_i].std(axis=0), 1.0)
    da_s = (net.xi_da - xi_mean) / xi_std
    lag_s = (xi_rt_lag - xi_mean) / xi_std
    X_feat = np.hstack([cal, da_s, lag_s]).astype(np.float32)

    return {
        "train_idx": tr_i, "val_idx": va_i, "test_idx": te_i,
        "X_feat": X_feat, "da_s": da_s.astype(np.float32),
        "xi_mean": xi_mean, "xi_std": xi_std,
    }


def eval_split(
    model, data, eng: RTSZeroLeakQPEngine, oracles: Dict[int, Dict[str, Any]],
    env: gp.Env, idxs: List[int], device, use_raw_da: bool = False, need_phys: bool = False,
) -> Dict[str, Any]:
    regs, mses, curts, sheds, max_pre, max_n1, b_pre, b_n1, n_ok, n_fail = [], [], [], [], [], [], [], [], 0, 0
    if model is not None:
        model.eval()
    xm_t = torch.from_numpy(data["xi_mean"]).float().to(device)
    xs_t = torch.from_numpy(data["xi_std"]).float().to(device)
    with torch.no_grad():
        for h in idxs:
            ora = oracles[h]
            if use_raw_da:
                xh = eng.net.xi_da[h]
                mse_v = float(np.mean(((xh - eng.net.xi_rt[h]) / data["xi_std"]) ** 2))
            else:
                xf = torch.from_numpy(data["X_feat"][h]).to(device)
                da = torch.from_numpy(data["da_s"][h]).to(device)
                yh_s = model(xf, da)
                yt_s = torch.from_numpy((eng.net.xi_rt[h] - data["xi_mean"]) / data["xi_std"]).float().to(device)
                mse_v = float(torch.mean((yh_s - yt_s) ** 2).item())
                xh = torch.clamp(yh_s * xs_t + xm_t, min=0.0).cpu().numpy().astype(np.float64)
            sd = eng.solve_da(env, xh, need_duals=False, need_phys=False)
            if not sd["valid"]:
                n_fail += 1
                regs.append(float("nan"))
                mses.append(float("nan"))
                if need_phys:
                    curts.append(float("nan")); sheds.append(float("nan"))
                    max_pre.append(float("nan")); max_n1.append(float("nan"))
                    b_pre.append(-1); b_n1.append(-1)
                continue
            sr = eng.solve_rt(env, eng.net.xi_rt[h], p_g_da=sd["p_g"], need_duals=False, need_phys=need_phys)
            if not sr["valid"]:
                n_fail += 1
                regs.append(float("nan"))
                mses.append(float("nan"))
                if need_phys:
                    curts.append(float("nan")); sheds.append(float("nan"))
                    max_pre.append(float("nan")); max_n1.append(float("nan"))
                    b_pre.append(-1); b_n1.append(-1)
                continue
            n_ok += 1
            regs.append(max(0.0, float(sr["obj"]) - float(ora["obj"])))
            mses.append(mse_v)
            if need_phys:
                curts.append(float(sr["curt_mw"]))
                sheds.append(float(sr["shed_mw"]))
                max_pre.append(float(sr["max_pre_load"]))
                max_n1.append(float(sr["max_n1_load"]))
                b_pre.append(int(sr["n_bind_pre"]))
                b_n1.append(int(sr["n_bind_n1"]))
    arr = np.asarray([v for v in regs if np.isfinite(v)], dtype=np.float64)
    marr = np.asarray([v for v in mses if np.isfinite(v)], dtype=np.float64)
    k10 = max(1, int(np.ceil(0.10 * arr.size)))
    k1 = max(1, int(np.ceil(0.01 * arr.size)))
    out: Dict[str, Any] = {
        "n_ok": n_ok, "n_fail": n_fail, "n_tot": len(idxs),
        "regret_mean": float(np.mean(arr)) if arr.size else float("nan"),
        "regret_median": float(np.median(arr)) if arr.size else float("nan"),
        "regret_top10": float(np.mean(np.sort(arr)[-k10:])) if arr.size else float("nan"),
        "regret_top1": float(np.mean(np.sort(arr)[-k1:])) if arr.size else float("nan"),
        "mse_std": float(np.mean(marr)) if marr.size else float("nan"),
    }
    if need_phys:
        c_arr = np.asarray([v for v in curts if np.isfinite(v)])
        s_arr = np.asarray([v for v in sheds if np.isfinite(v)])
        mp_arr = np.asarray([v for v in max_pre if np.isfinite(v)])
        mn_arr = np.asarray([v for v in max_n1 if np.isfinite(v)])
        out["phys"] = {
            "curt_mw_mean": float(np.mean(c_arr)),
            "shed_mw_mean": float(np.mean(s_arr)),
            "shed_hours": int(np.sum(s_arr > 1e-4)),
            "shed_mw_total": float(np.sum(s_arr)),
            "max_pre_load_max": float(np.max(mp_arr)),
            "max_n1_load_max": float(np.max(mn_arr)),
            "n_bind_pre_mean": float(np.mean([v for v in b_pre if v >= 0])),
            "n_bind_n1_mean": float(np.mean([v for v in b_n1 if v >= 0])),
        }
        out["vec"] = {
            "regrets": regs, "mses": mses, "curts": curts, "sheds": sheds,
            "max_pre": max_pre, "max_n1": max_n1, "b_pre": b_pre, "b_n1": b_n1,
        }
    return out


METHOD_CFG: Dict[str, Dict[str, Any]] = {
    "hard_kkt_raw":                 dict(kind="hard_kkt"),
    "hard_pear_raw":                dict(kind="hard_pear", scale_norm=False),
    "hard_pear_norm":               dict(kind="hard_pear", scale_norm=True),
    "damped_hard_kkt":              dict(kind="damped", extra_damp=0.001),
    "dqp_lsq_exact":                dict(kind="dqp_lsq"),
    "dxpp_official":                dict(kind="dxpp", beta=1e-4, pcoeff=10.0),
    "sparse_p005_cap099":           dict(kind="soft", tp=0.10, tn=0.005, p0=0.05, cap=0.99, m2=False),
    "sparse_p005_cap099_gated":     dict(kind="soft", tp=0.10, tn=0.005, p0=0.05, cap=0.99, m2=True, gated=True, random_nb=False, eta=0.4),
    "sparse_p005_cap099_fixed_eta": dict(kind="soft", tp=0.10, tn=0.005, p0=0.05, cap=0.99, m2=True, gated=False, random_nb=False, eta=0.4),
    "sparse_p005_cap099_random_nb": dict(kind="soft", tp=0.10, tn=0.005, p0=0.05, cap=0.99, m2=True, gated=True, random_nb=True, eta=0.4),
}


def prepare_suite_oracles(eng: RTSZeroLeakQPEngine, env: gp.Env, all_need: List[int]) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    oracles: Dict[int, Dict[str, Any]] = {}
    n_sing = n_weak_hr = n_bind_n1_tot = n_bind_pre_tot = n_shed_hr = 0
    weak_list = []
    for h in all_need:
        s = eng.solve_rt(env, eng.net.xi_rt[h], p_g_da=None, need_duals=True, need_phys=True)
        if s["valid"]:
            pat = s["pat"]
            sing = pat.check_unreg_kkt_singular(s["slack"])
            n_sing += int(sing)
            n_weak_hr += int(s["n_weak"] > 0)
            weak_list.append(int(s["n_weak"]))
            n_bind_pre_tot += int(s["n_bind_pre"])
            n_bind_n1_tot += int(s["n_bind_n1"])
            n_shed_hr += int(s["shed_mw"] > 1e-4)
            oracles[h] = {
                "obj": float(s["obj"]),
                "sing": bool(sing),
                "n_weak": int(s["n_weak"]),
                "n_bind_pre": int(s["n_bind_pre"]),
                "n_bind_n1": int(s["n_bind_n1"]),
                "shed_mw": float(s["shed_mw"]),
            }
    n_v = max(len(oracles), 1)
    audit = {
        "n_valid": len(oracles), "n_total": len(all_need),
        "oracle_unreg_kkt_sing_pct": float(100.0 * n_sing / n_v),
        "oracle_weak_hours_pct": float(100.0 * n_weak_hr / n_v),
        "oracle_weak_mean": float(np.mean(weak_list)) if weak_list else 0.0,
        "oracle_bind_pre_mean": float(n_bind_pre_tot / n_v),
        "oracle_bind_n1_mean": float(n_bind_n1_tot / n_v),
        "oracle_shed_hours": n_shed_hr,
        "n_rt_patterns_cached": eng.n_patterns_cached,
    }
    return oracles, audit


def run_stage1(suite_dir: Path, protocol: str, regime: str, lte_scale: float, eps_quad: float, stride: int, seed: int, skip_if_done: bool) -> None:
    s1_dir = suite_dir / "stage1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = s1_dir / f"stage1_s{seed}.pt"
    sum_p = s1_dir / f"stage1_s{seed}.json"
    if skip_if_done and ckpt_p.exists() and sum_p.exists():
        print(f"[SKIP S1] {sum_p}", flush=True)
        return
    t0 = time.perf_counter()
    device = torch.device("cpu")
    torch.set_num_threads(1)
    env = make_gurobi_env(threads=1)
    net = load_rts_network(n_n1_pairs=80, lte_scale=lte_scale, cont_scale=1.0)
    data = build_features_and_splits(net, protocol=protocol, stride=stride)
    eng = RTSZeroLeakQPEngine(net, eps_quad=eps_quad, mu_adj=0.5)
    all_need = sorted(set(data["train_idx"] + data["val_idx"] + data["test_idx"]))
    oracles, audit = prepare_suite_oracles(eng, env, all_need)
    tr_i = [h for h in data["train_idx"] if h in oracles]
    va_i = [h for h in data["val_idx"] if h in oracles]
    te_i = [h for h in data["test_idx"] if h in oracles]

    da_te = eval_split(None, data, eng, oracles, env, te_i, device, use_raw_da=True, need_phys=True)
    set_seed(seed)
    s1 = ResidualForecaster(data["X_feat"].shape[1], out_dim=13, hid=128).to(device)
    opt_s1 = torch.optim.AdamW(s1.parameters(), lr=1e-3, weight_decay=1e-5)
    Xf_tr = torch.from_numpy(data["X_feat"][tr_i]).to(device)
    da_tr = torch.from_numpy(data["da_s"][tr_i]).to(device)
    yt_tr = torch.from_numpy((net.xi_rt[tr_i] - data["xi_mean"]) / data["xi_std"]).float().to(device)
    for _ in range(100):
        opt_s1.zero_grad()
        loss = torch.mean((s1(Xf_tr, da_tr) - yt_tr) ** 2)
        loss.backward()
        opt_s1.step()
    torch.save(s1.state_dict(), ckpt_p)
    s1_va = eval_split(s1, data, eng, oracles, env, va_i, device, need_phys=False)
    s1_te = eval_split(s1, data, eng, oracles, env, te_i, device, need_phys=True)
    eng.dispose_all()

    # Save npz of per-hour test vectors for raw_da and stage1_mse
    vec_p = s1_dir / f"stage1_s{seed}_test_vec.npz"
    np.savez_compressed(
        vec_p,
        test_idx=np.asarray(te_i, dtype=np.int32),
        oracle_sing_test=np.asarray([int(oracles[h]["sing"]) for h in te_i], dtype=np.int8),
        oracle_obj_test=np.asarray([oracles[h]["obj"] for h in te_i], dtype=np.float64),
        raw_da_regrets=np.asarray(da_te["vec"]["regrets"], dtype=np.float64),
        raw_da_mses=np.asarray(da_te["vec"]["mses"], dtype=np.float64),
        s1_regrets=np.asarray(s1_te["vec"]["regrets"], dtype=np.float64),
        s1_mses=np.asarray(s1_te["vec"]["mses"], dtype=np.float64),
        s1_sheds=np.asarray(s1_te["vec"]["sheds"], dtype=np.float64),
        s1_curts=np.asarray(s1_te["vec"]["curts"], dtype=np.float64),
    )
    da_te.pop("vec", None); s1_te.pop("vec", None)
    zero_opfc = not any("26_op-fc" in str(m) for m in sys.modules.keys())
    rec = {
        "protocol": protocol, "regime": regime, "lte_scale": lte_scale, "eps_quad": eps_quad,
        "stride": stride, "seed": seed,
        "n_train": len(tr_i), "n_val": len(va_i), "n_test": len(te_i),
        "oracle_audit": audit,
        "oracle_sing_test_pct": float(100.0 * np.mean([int(oracles[h]["sing"]) for h in te_i])),
        "raw_da_test": da_te,
        "stage1_val": s1_va,
        "stage1_test": s1_te,
        "ckpt_path": str(ckpt_p),
        "ckpt_sha256": sha256_file(ckpt_p),
        "vec_npz": str(vec_p),
        "zero_opfc_import_passed": zero_opfc,
        "wall_sec": float(time.perf_counter() - t0),
    }
    sum_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[S1 DONE] {protocol}/{regime} s{seed} | valid={audit['n_valid']}/{audit['n_total']} "
        f"sing={audit['oracle_unreg_kkt_sing_pct']:.1f}% | DA={da_te['regret_mean']:.1f} "
        f"S1_val={s1_va['regret_mean']:.1f} S1_te={s1_te['regret_mean']:.1f} ({rec['wall_sec']:.1f}s)",
        flush=True,
    )


def run_method(suite_dir: Path, protocol: str, regime: str, lte_scale: float, eps_quad: float, stride: int, seed: int, method: str, n_epochs: int, skip_if_done: bool) -> None:
    m_dir = suite_dir / "runs" / f"{method}_s{seed}"
    m_dir.mkdir(parents=True, exist_ok=True)
    sum_p = m_dir / "summary.json"
    ckpt_p = m_dir / "best.pt"
    vec_p = m_dir / "test_vec.npz"
    if skip_if_done and sum_p.exists() and ckpt_p.exists() and vec_p.exists():
        print(f"[SKIP] {sum_p}", flush=True)
        return

    s1_ckpt = suite_dir / "stage1" / f"stage1_s{seed}.pt"
    assert s1_ckpt.exists(), f"Missing Stage-1 checkpoint {s1_ckpt}"
    mcfg = METHOD_CFG[method]
    t_all = time.perf_counter()
    device = torch.device("cpu")
    torch.set_num_threads(1)
    env = make_gurobi_env(threads=1)

    net = load_rts_network(n_n1_pairs=80, lte_scale=lte_scale, cont_scale=1.0)
    data = build_features_and_splits(net, protocol=protocol, stride=stride)
    eng = RTSZeroLeakQPEngine(net, eps_quad=eps_quad, mu_adj=0.5)
    all_need = sorted(set(data["train_idx"] + data["val_idx"] + data["test_idx"]))
    oracles, audit = prepare_suite_oracles(eng, env, all_need)
    tr_i = [h for h in data["train_idx"] if h in oracles]
    va_i = [h for h in data["val_idx"] if h in oracles]
    te_i = [h for h in data["test_idx"] if h in oracles]

    set_seed(seed)
    mod = ResidualForecaster(data["X_feat"].shape[1], out_dim=13, hid=128).to(device)
    mod.load_state_dict(torch.load(s1_ckpt, map_location=device, weights_only=True), strict=True)
    s1_va = eval_split(mod, data, eng, oracles, env, va_i, device, need_phys=False)

    # Cosine and random neighbor banks (used only if m2=True)
    nb_map, nb_wmap, rb_map, rb_wmap = {}, {}, {}, {}
    if mcfg.get("m2", False):
        if mcfg.get("random_nb", False):
            rng_rb = np.random.default_rng(seed + 999)
            tr_arr = np.asarray(tr_i, dtype=int)
            for ii, hh in enumerate(tr_i):
                pool = np.delete(tr_arr, ii)
                rb_map[hh] = rng_rb.choice(pool, size=8, replace=False).tolist()
                rb_wmap[hh] = np.full(8, 1.0 / 8.0, dtype=np.float64)
        else:
            F_n = data["X_feat"][tr_i].copy()
            F_n /= np.maximum(np.linalg.norm(F_n, axis=1, keepdims=True), 1e-12)
            sim = F_n @ F_n.T
            np.fill_diagonal(sim, -1e9)
            for ii, hh in enumerate(tr_i):
                t8 = np.argsort(sim[ii])[-8:]
                sc = sim[ii, t8]
                w = np.exp(sc - sc.max()); w /= w.sum()
                nb_map[hh] = [tr_i[j] for j in t8]
                nb_wmap[hh] = w

    opt = torch.optim.AdamW(mod.parameters(), lr=3e-4, weight_decay=1e-5)
    xm_t = torch.from_numpy(data["xi_mean"]).float().to(device)
    xs_t = torch.from_numpy(data["xi_std"]).float().to(device)
    best_val = s1_va["regret_mean"]
    best_ep = 0
    best_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    val_curve = [float(best_val)]
    conf_cache: Dict[int, np.ndarray] = {}

    skips = nonfin_skips = updates = 0
    n_damp = n_chol_lsq = n_lsq = n_lu = 0
    bwd_ms_list: List[float] = []
    fwd_da_ms_list: List[float] = []
    cand_list: List[int] = []
    rng_ep = np.random.default_rng(seed + 777)

    for ep in range(1, n_epochs + 1):
        mod.train()
        for h in rng_ep.permutation(tr_i):
            ora = oracles[h]
            opt.zero_grad()
            xf = torch.from_numpy(data["X_feat"][h]).to(device)
            da = torch.from_numpy(data["da_s"][h]).to(device)
            yh_s = mod(xf, da)
            yt_s = torch.from_numpy((net.xi_rt[h] - data["xi_mean"]) / data["xi_std"]).float().to(device)
            mse_net = torch.mean((yh_s - yt_s) ** 2)
            xi_hat_t = torch.clamp(yh_s * xs_t + xm_t, min=0.0)
            xh_np = xi_hat_t.detach().numpy().astype(np.float64)

            tf0 = time.perf_counter()
            sd = eng.solve_da(env, xh_np, need_duals=True, need_phys=False)
            fwd_da_ms_list.append((time.perf_counter() - tf0) * 1000.0)
            if not sd["valid"]:
                skips += 1
                continue
            sr = eng.solve_rt(env, net.xi_rt[h], p_g_da=sd["p_g"], need_duals=False, need_phys=False)
            if not sr["valid"]:
                skips += 1
                continue
            pat = sd["pat"]
            reg = max(0.0, float(sr["obj"]) - float(ora["obj"]))
            u_pg = pat.mu_adj * (sd["p_g"] - sr["p_g"])
            slk, mu, lam = sd["slack"], sd["mu"], sd["lam"]
            nl = pat.n_line_rows

            tb0 = time.perf_counter()
            kind = mcfg["kind"]
            if kind == "hard_kkt":
                pi = (slk <= 1e-6).astype(np.float64)
                g_out = pat.diff_rhs_schur(pi, u_pg, eps_cut=0.5)
                if g_out["chol_damp_used"] != 0.0:
                    n_damp += 1
                if g_out["chol_damp_used"] < 0.0:
                    n_chol_lsq += 1
            elif kind == "hard_pear":
                pi = hard_pear_active_set(slk, mu, pat.sdiag, scale_normalized=bool(mcfg["scale_norm"]))
                g_out = pat.diff_rhs_schur(pi, u_pg, eps_cut=0.5)
                if g_out["chol_damp_used"] != 0.0:
                    n_damp += 1
                if g_out["chol_damp_used"] < 0.0:
                    n_chol_lsq += 1
            elif kind == "damped":
                pi = (slk <= 1e-6).astype(np.float64)
                g_out = pat.diff_rhs_schur(pi, u_pg, eps_cut=0.5, extra_damp=float(mcfg["extra_damp"]))
                if g_out["chol_damp_used"] != 0.0:
                    n_damp += 1
                if g_out["chol_damp_used"] < 0.0:
                    n_chol_lsq += 1
            elif kind == "dqp_lsq":
                g_out = pat.diff_rhs_dqp_lsq(slk, mu, u_pg, eps_active=1e-5)
                if g_out["used_lsq"]:
                    n_lsq += 1
            elif kind == "dxpp":
                g_out = pat.diff_rhs_dxpp_official(sd["x"], sd["b"], sd["h"], lam, mu, u_pg, beta=mcfg["beta"], penalty_coeff=mcfg["pcoeff"])
                if g_out["used_lu"]:
                    n_lu += 1
            else:
                c0 = compute_m1_margins(slk, mu, pat.sdiag, tau=mcfg["tp"], tau_neg=mcfg["tn"], weak_prior=mcfg["p0"], scale_normalized=True)["conf"]
                cap = float(mcfg["cap"])
                c0 = np.minimum(c0, cap)
                if mcfg["m2"]:
                    nmap, wmap = (rb_map, rb_wmap) if mcfg["random_nb"] else (nb_map, nb_wmap)
                    nbs = [conf_cache[nb] for nb in nmap[h] if nb in conf_cache]
                    if nbs:
                        ws = np.array([w for nb, w in zip(nmap[h], wmap[h]) if nb in conf_cache])
                        ws /= ws.sum()
                        pi = c0.copy()
                        pi[:nl] = compute_m2_consensus(c0[:nl], np.stack(nbs, axis=0), ws, eta=mcfg["eta"], gated=mcfg["gated"], gate_power=1.0)
                        pi = np.minimum(pi, cap)
                    else:
                        pi = c0
                    conf_cache[h] = c0[:nl].copy()
                else:
                    pi = c0
                g_out = pat.diff_rhs_schur(pi, u_pg, eps_cut=1e-3)
                if g_out["chol_damp_used"] != 0.0:
                    n_damp += 1
                if g_out["chol_damp_used"] < 0.0:
                    n_chol_lsq += 1
            bwd_ms_list.append((time.perf_counter() - tb0) * 1000.0)
            cand_list.append(int(g_out["n_cand"]))

            g_np = g_out["grad"]
            if not np.all(np.isfinite(g_np)):
                skips += 1
                nonfin_skips += 1
                continue
            reg_l = DirectRegretFn.apply(xi_hat_t, reg, g_np)
            loss = (reg_l / 1000.0) + 0.1 * mse_net
            loss.backward()
            has_nonfin_p = any(p.grad is not None and not torch.all(torch.isfinite(p.grad)) for p in mod.parameters())
            if has_nonfin_p:
                opt.zero_grad()
                skips += 1
                nonfin_skips += 1
                continue
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            updates += 1

        vm = eval_split(mod, data, eng, oracles, env, va_i, device, need_phys=False)
        val_curve.append(float(vm["regret_mean"]))
        if vm["regret_mean"] < best_val:
            best_val = vm["regret_mean"]
            best_ep = ep
            best_sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    torch.save(best_sd, ckpt_p)
    mod.load_state_dict(best_sd, strict=True)
    tm = eval_split(mod, data, eng, oracles, env, te_i, device, need_phys=True)
    n_pats_total = eng.n_patterns_cached
    eng.dispose_all()

    vec = tm.pop("vec")
    np.savez_compressed(
        vec_p,
        test_idx=np.asarray(te_i, dtype=np.int32),
        regrets=np.asarray(vec["regrets"], dtype=np.float64),
        mses=np.asarray(vec["mses"], dtype=np.float64),
        curts=np.asarray(vec["curts"], dtype=np.float64),
        sheds=np.asarray(vec["sheds"], dtype=np.float64),
        max_pre=np.asarray(vec["max_pre"], dtype=np.float64),
        max_n1=np.asarray(vec["max_n1"], dtype=np.float64),
        b_pre=np.asarray(vec["b_pre"], dtype=np.int32),
        b_n1=np.asarray(vec["b_n1"], dtype=np.int32),
    )

    zero_opfc = not any("26_op-fc" in str(m) for m in sys.modules.keys())
    rec = {
        "protocol": protocol, "regime": regime, "lte_scale": lte_scale, "eps_quad": eps_quad,
        "stride": stride, "seed": seed, "method": method, "epochs": n_epochs,
        "zero_leakage_active_mask": True,
        "loss_formula": "(reg_loss / 1000.0) + 0.1 * mse_net",
        "lr": 3e-4, "weight_decay": 1e-5, "grad_clip": 1.0,
        "best_ep": best_ep, "best_val_regret_mean": float(best_val), "val_curve": val_curve,
        "test": tm,
        "effective_updates": updates, "skips": skips, "nonfin_skips": nonfin_skips,
        "n_damp_fb": n_damp, "n_chol_lstsq_fb": n_chol_lsq, "n_lsq_fb": n_lsq, "n_dxpp_lu_fb": n_lu,
        "n_cand_mean": float(np.mean(cand_list)) if cand_list else 0.0,
        "fwd_da_ms_mean": float(np.mean(fwd_da_ms_list)) if fwd_da_ms_list else 0.0,
        "bwd_ms_mean": float(np.mean(bwd_ms_list)) if bwd_ms_list else 0.0,
        "n_patterns_cached_final": n_pats_total,
        "script_sha256": sha256_file(Path(__file__)),
        "qp_sha256": sha256_file(ROOT / "src" / "route_b" / "rts_gmlc_v2_qp.py"),
        "stage1_sha256": sha256_file(s1_ckpt),
        "best_ckpt_sha256": sha256_file(ckpt_p),
        "zero_opfc_import_passed": zero_opfc,
        "env": {
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "gurobi": ".".join(map(str, gp.gurobi.version())),
        },
        "wall_sec": float(time.perf_counter() - t_all),
    }
    sum_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[DONE] {protocol}/{regime} | {method:<29} s{seed} | ep={best_ep:2d} Val={best_val:7.1f} "
        f"Test={tm['regret_mean']:7.1f} (med={tm['regret_median']:6.1f} t10={tm['regret_top10']:7.1f} mse={tm['mse_std']:.4f}) "
        f"damp={n_damp:5d} lsq={n_lsq:5d} lu={n_lu:4d} bwd={rec['bwd_ms_mean']:.2f}ms sk={skips} ({rec['wall_sec']:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", action="store_true")
    ap.add_argument("--protocol", type=str, required=True, choices=["stratified", "chrono"])
    ap.add_argument("--regime", type=str, required=True)
    ap.add_argument("--lte-scale", type=float, required=True)
    ap.add_argument("--eps-quad", type=float, required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--method", type=str, default="hard_kkt_raw")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--skip-if-done", action="store_true")
    args = ap.parse_args()

    suite_dir = OUT_ROOT / f"{args.protocol}_{args.regime}"
    if args.stage1:
        run_stage1(suite_dir, args.protocol, args.regime, args.lte_scale, args.eps_quad, args.stride, args.seed, args.skip_if_done)
    else:
        run_method(suite_dir, args.protocol, args.regime, args.lte_scale, args.eps_quad, args.stride, args.seed, args.method, args.epochs, args.skip_if_done)


if __name__ == "__main__":
    main()
