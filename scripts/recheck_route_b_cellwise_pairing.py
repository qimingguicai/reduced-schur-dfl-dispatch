#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-only verification of recovered results/route_b_final_v1/ artifacts:
  1. Integrity check of all 16 stage1 and 134 runs (summary.json, test_vec.npz, best.pt, val_curve).
  2. Local Gurobi 13.0.2 root-cause diagnosis of the 3 isolated single-hour test failures
     in chrono_stress_lte0.85_eq1e-6 (hours 7322, 7468, 7638).
  3. Exact cell-wise (seed, hour) intersection pairing across all 4 suites vs original
     eval_route_b_final_v1.py (which averaged each method with np.nanmean before subtracting),
     plus 873/876 all-method × all-seed intersection sensitivity on chrono_stress.

Does NOT modify any frozen file under src/ or results/route_b_final_v1/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import gurobipy as gp
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RB_ROOT = ROOT / "results" / "route_b_final_v1"
OUT_DIR = ROOT / "results" / "round6_local_audit"

sys.path.insert(0, str(ROOT / "src" / "route_b"))
from eval_route_b_final_v1 import METHODS_ORDER, day_block_bootstrap, holm_bonferroni
from rts_gmlc_v2_qp import RTSZeroLeakQPEngine, load_rts_network, make_gurobi_env
from run_rts_gmlc_final_v1 import ResidualForecaster, build_features_and_splits


def inspect_failures_locally() -> List[Dict[str, Any]]:
    """Load the 3 failed chrono_stress best.pt checkpoints and solve the failing hours locally."""
    targets = [
        ("hard_kkt_raw", 43, 7322),
        ("hard_pear_raw", 43, 7468),
        ("sparse_p005_cap099", 44, 7638),
    ]
    sdir = RB_ROOT / "chrono_stress_lte0.85_eq1e-6"
    net = load_rts_network(n_n1_pairs=80, lte_scale=0.85, cont_scale=1.0)
    data = build_features_and_splits(net, protocol="chrono", stride=2)
    eng = RTSZeroLeakQPEngine(net, eps_quad=1e-6, mu_adj=0.5)
    env = make_gurobi_env(threads=1)
    device = torch.device("cpu")
    xm_t = torch.from_numpy(data["xi_mean"]).float().to(device)
    xs_t = torch.from_numpy(data["xi_std"]).float().to(device)

    out: List[Dict[str, Any]] = []
    for method, seed, h in targets:
        ckpt_p = sdir / "runs" / f"{method}_s{seed}" / "best.pt"
        mod = ResidualForecaster(data["X_feat"].shape[1], out_dim=13, hid=128).to(device)
        mod.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=True)
        mod.eval()
        with torch.no_grad():
            xf = torch.from_numpy(data["X_feat"][h]).to(device)
            da = torch.from_numpy(data["da_s"][h]).to(device)
            yh_s = mod(xf, da)
            xh = torch.clamp(yh_s * xs_t + xm_t, min=0.0).cpu().numpy().astype(np.float64)

        sd = eng.solve_da(env, xh, need_duals=True, need_phys=True)
        sr_ora = eng.solve_rt(env, net.xi_rt[h], p_g_da=None, need_duals=False, need_phys=True)
        sr = eng.solve_rt(env, net.xi_rt[h], p_g_da=sd["p_g"] if sd["valid"] else None, need_duals=True, need_phys=True) if sd["valid"] else None

        # Also inspect raw Gurobi model status via direct single solve if invalid, or record returned dict keys
        rec: Dict[str, Any] = {
            "method": method,
            "seed": seed,
            "hour_idx": h,
            "timestamp": str(net.timestamps[h]),
            "xi_da_sum": float(np.sum(net.xi_da[h])),
            "xi_rt_sum": float(np.sum(net.xi_rt[h])),
            "xi_hat_sum": float(np.sum(xh)),
            "xi_hat_min": float(np.min(xh)),
            "xi_hat_max": float(np.max(xh)),
            "xi_hat_zeros": int(np.sum(xh <= 0.0)),
            "oracle_valid": bool(sr_ora["valid"]),
            "oracle_obj": float(sr_ora["obj"]) if sr_ora["valid"] else None,
            "oracle_shed_mw": float(sr_ora["shed_mw"]) if sr_ora["valid"] else None,
            "da_valid_local_g13": bool(sd["valid"]),
            "da_status_local_g13": sd.get("status"),
            "da_obj_local_g13": float(sd["obj"]) if sd["valid"] else None,
            "da_shed_mw_local_g13": float(sd["shed_mw"]) if sd["valid"] else None,
            "da_curt_mw_local_g13": float(sd["curt_mw"]) if sd["valid"] else None,
            "rt_valid_local_g13": bool(sr["valid"]) if sr is not None else None,
            "rt_status_local_g13": sr.get("status") if sr is not None else None,
            "rt_obj_local_g13": float(sr["obj"]) if (sr is not None and sr["valid"]) else None,
            "rt_shed_mw_local_g13": float(sr["shed_mw"]) if (sr is not None and sr["valid"]) else None,
            "rt_regret_local_g13": max(0.0, float(sr["obj"]) - float(sr_ora["obj"])) if (sr is not None and sr["valid"] and sr_ora["valid"]) else None,
            "da_max_n1_local_g13": float(sd["max_n1_load"]) if sd["valid"] else None,
            "rt_max_n1_local_g13": float(sr["max_n1_load"]) if (sr is not None and sr["valid"]) else None,
        }
        # Probe with Gurobi 12-like tolerances and also check Dual/Primal scaling on raw pattern
        pat_da = eng._get_pattern(xh, p_g_da=None) if hasattr(eng, "_get_pattern") else sd.get("pat")
        if sd["valid"] and pat_da is not None:
            rec["da_n_bind_n1"] = int(sd["n_bind_n1"])
            rec["da_n_bind_pre"] = int(sd["n_bind_pre"])
            rec["da_n_weak"] = int(sd["n_weak"])
        if sr is not None and sr["valid"]:
            rec["rt_n_bind_n1"] = int(sr["n_bind_n1"])
            rec["rt_n_bind_pre"] = int(sr["n_bind_pre"])
            rec["rt_n_weak"] = int(sr["n_weak"])

        # Try tight NumericFocus=0 / BarHomogeneous check via engine model if accessible
        out.append(rec)

    eng.dispose_all()
    return out


def compute_paired_stats(
    diff_h: np.ndarray,
    test_idx: np.ndarray,
    sing_mask: np.ndarray,
    diff_sh_flat: np.ndarray | None = None,
    n_cells: int | None = None,
) -> Dict[str, Any]:
    ok = np.isfinite(diff_h)
    d_ok = diff_h[ok]
    ci = day_block_bootstrap(diff_h, test_idx, n_boot=5000, seed=2026)
    try:
        w_p = float(stats.wilcoxon(d_ok).pvalue)
    except Exception:
        w_p = 1.0
    days = test_idx[ok] // 24
    d_day = np.array([np.mean(d_ok[days == d]) for d in np.unique(days)])
    try:
        wd_p = float(stats.wilcoxon(d_day).pvalue)
    except Exception:
        wd_p = 1.0
    res: Dict[str, Any] = {
        "n_hours_ok": int(np.sum(ok)),
        "diff_hour_mean": float(np.mean(d_ok)),
        "diff_sing": float(np.nanmean(diff_h[sing_mask])) if np.any(sing_mask) else float("nan"),
        "diff_nonsing": float(np.nanmean(diff_h[~sing_mask])) if np.any(~sing_mask) else float("nan"),
        "day_boot_ci95": ci,
        "wilcoxon_hour_p": w_p,
        "wilcoxon_day_p": wd_p,
    }
    if diff_sh_flat is not None:
        res["diff_cell_mean"] = float(np.mean(diff_sh_flat))
        res["n_cells_ok"] = int(diff_sh_flat.size)
        res["n_cells_total"] = int(n_cells if n_cells is not None else diff_sh_flat.size)
    return res


def top10_mean(arr: np.ndarray) -> float:
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return float("nan")
    k10 = max(1, int(np.ceil(0.10 * a.size)))
    return float(np.mean(np.sort(a)[-k10:]))


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    orig_summary = json.loads((RB_ROOT / "route_b_final_v1_summary.json").read_text(encoding="utf-8"))

    report: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gurobi_version": ".".join(map(str, gp.gurobi.version())),
        "inventory": {},
        "nan_runs": [],
        "val_curve_nans": 0,
        "local_failure_diagnosis": [],
        "suites": {},
    }

    total_s1 = total_runs = 0
    for sdir in sorted(RB_ROOT.iterdir()):
        if not sdir.is_dir() or not (sdir / "stage1").exists():
            continue
        sname = sdir.name
        s1_files = sorted((sdir / "stage1").glob("stage1_s*.json"))
        s1_blobs = {int(p.stem.split("_s")[-1]): json.loads(p.read_text(encoding="utf-8")) for p in s1_files}
        seeds = sorted(s1_blobs.keys())
        total_s1 += len(seeds)
        for s in seeds:
            assert (sdir / "stage1" / f"stage1_s{s}.pt").exists()
            assert (sdir / "stage1" / f"stage1_s{s}_test_vec.npz").exists()

        vec0 = np.load(sdir / "stage1" / f"stage1_s{seeds[0]}_test_vec.npz")
        test_idx = vec0["test_idx"]
        sing_mask = vec0["oracle_sing_test"].astype(bool)

        arr_by_method: Dict[str, np.ndarray] = {}
        blobs_by_method: Dict[str, List[Dict[str, Any]]] = {}
        run_cnt = 0
        for m in METHODS_ORDER:
            m_vecs = []
            m_blobs = []
            for s in seeds:
                sp = sdir / "runs" / f"{m}_s{s}" / "summary.json"
                vp = sdir / "runs" / f"{m}_s{s}" / "test_vec.npz"
                bp = sdir / "runs" / f"{m}_s{s}" / "best.pt"
                if sp.exists() and vp.exists() and bp.exists():
                    run_cnt += 1
                    b = json.loads(sp.read_text(encoding="utf-8"))
                    v = np.load(vp)
                    r = v["regrets"].astype(np.float64)
                    assert np.array_equal(v["test_idx"], test_idx), f"test_idx mismatch {sname}/{m}_s{s}"
                    vc = np.asarray(b.get("val_curve", []), dtype=np.float64)
                    if not np.all(np.isfinite(vc)):
                        report["val_curve_nans"] += int(np.sum(~np.isfinite(vc)))
                    n_bad = int(np.sum(~np.isfinite(r)))
                    if n_bad > 0 or int(b["test"]["n_fail"]) > 0:
                        bad_pos = np.where(~np.isfinite(r))[0].tolist()
                        report["nan_runs"].append({
                            "suite": sname,
                            "method": m,
                            "seed": s,
                            "n_ok": int(b["test"]["n_ok"]),
                            "n_fail": int(b["test"]["n_fail"]),
                            "n_tot": int(b["test"]["n_tot"]),
                            "mean": float(b["test"]["regret_mean"]),
                            "bad_pos": bad_pos,
                            "bad_hour_idx": [int(test_idx[i]) for i in bad_pos],
                        })
                    m_vecs.append(r)
                    m_blobs.append(b)
            if m_vecs:
                arr_by_method[m] = np.stack(m_vecs, axis=0)  # (S, H)
                blobs_by_method[m] = m_blobs
        total_runs += run_cnt
        report["inventory"][sname] = {"n_stage1": len(seeds), "n_runs": run_cnt, "n_test": int(test_idx.size), "methods": list(arr_by_method.keys())}

        # Per-method seed-mean vs nanmean-hour check
        method_check: Dict[str, Any] = {}
        for m, arr in arr_by_method.items():
            per_seed_means = [float(np.nanmean(arr[i])) for i in range(arr.shape[0])]
            seed_mean_avg = float(np.mean(per_seed_means))
            hour_nanmean_avg = float(np.nanmean(np.nanmean(arr, axis=0)))
            method_check[m] = {
                "seed_mean_avg": seed_mean_avg,
                "hour_nanmean_avg": hour_nanmean_avg,
                "offset_hour_minus_seed": hour_nanmean_avg - seed_mean_avg,
                "summary_test_mean": float(orig_summary[sname]["methods"][m]["test_mean"]),
                "top10_per_seed_avg": float(np.mean([top10_mean(arr[i]) for i in range(arr.shape[0])])),
                "n_cells_nan": int(np.sum(~np.isfinite(arr))),
            }

        # Paired stats: exact cell-wise (s, h) intersection vs original nanmean-then-subtract
        refs = ("hard_kkt_raw", "dxpp_official", "dqp_lsq_exact", "sparse_p005_cap099", "damped_hard_kkt")
        paired_cell: Dict[str, Dict[str, Any]] = {}
        paired_orig_recheck: Dict[str, Dict[str, Any]] = {}
        max_abs_delta_vs_orig = 0.0
        for ref in refs:
            if ref not in arr_by_method:
                continue
            p_raw_c: Dict[str, float] = {}
            p_raw_o: Dict[str, float] = {}
            tmp_c: Dict[str, Any] = {}
            tmp_o: Dict[str, Any] = {}
            arr_r = arr_by_method[ref]
            vec_r_orig = np.nanmean(arr_r, axis=0)
            for m, arr_m in arr_by_method.items():
                if m == ref or arr_m.shape[0] != arr_r.shape[0]:
                    continue
                # Method B: exact cell-wise (s, h) intersection
                ok_sh = np.isfinite(arr_m) & np.isfinite(arr_r)
                diff_sh = np.where(ok_sh, arr_m - arr_r, np.nan)
                diff_h_cell = np.nanmean(diff_sh, axis=0)
                flat_ok = diff_sh[ok_sh]
                st_c = compute_paired_stats(diff_h_cell, test_idx, sing_mask, diff_sh_flat=flat_ok, n_cells=arr_m.size)
                # Top-10% diff on paired valid cells (seed-by-seed, then average)
                t10_diffs = []
                for si in range(arr_m.shape[0]):
                    m_ok = ok_sh[si]
                    t10_diffs.append(top10_mean(arr_m[si, m_ok]) - top10_mean(arr_r[si, m_ok]))
                st_c["diff_top10_per_seed_avg"] = float(np.mean(t10_diffs))
                st_c["n_cells_dropped"] = int(arr_m.size - np.sum(ok_sh))
                st_c["dropped_cells"] = [
                    {"seed": int(seeds[si]), "hour_idx": int(test_idx[hi])}
                    for si, hi in zip(*np.where(~ok_sh))
                ]
                p_raw_c[m] = st_c["wilcoxon_day_p"]
                tmp_c[m] = st_c

                # Method A: original np.nanmean-then-subtract
                diff_h_orig = np.nanmean(arr_m, axis=0) - vec_r_orig
                st_o = compute_paired_stats(diff_h_orig, test_idx, sing_mask)
                p_raw_o[m] = st_o["wilcoxon_day_p"]
                tmp_o[m] = st_o

                # Check match against original summary json for the 4 saved refs
                if ref in orig_summary[sname]["paired_vs_refs"] and m in orig_summary[sname]["paired_vs_refs"][ref]:
                    orig_d = orig_summary[sname]["paired_vs_refs"][ref][m]
                    max_abs_delta_vs_orig = max(max_abs_delta_vs_orig, abs(st_o["diff_hour_mean"] - orig_d["diff_mean"]))
                    st_c["orig_diff_mean"] = float(orig_d["diff_mean"])
                    st_c["orig_ci95"] = orig_d["day_boot_ci95"]
                    st_c["orig_holm_day_p"] = float(orig_d["holm_day_p"])
                    st_c["delta_cell_minus_orig"] = float(st_c["diff_cell_mean"] - orig_d["diff_mean"])
                    st_c["delta_hour_cell_minus_orig"] = float(st_c["diff_hour_mean"] - orig_d["diff_mean"])

            hc = holm_bonferroni(p_raw_c)
            ho = holm_bonferroni(p_raw_o)
            for m in tmp_c:
                tmp_c[m]["holm_day_p"] = hc[m]
                tmp_o[m]["holm_day_p"] = ho[m]
            paired_cell[ref] = tmp_c
            paired_orig_recheck[ref] = tmp_o

        suite_rep: Dict[str, Any] = {
            "seeds": seeds,
            "n_test": int(test_idx.size),
            "max_abs_delta_orig_recheck": max_abs_delta_vs_orig,
            "method_check": method_check,
            "paired_cellwise": paired_cell,
        }

        # Method C: all-method × all-seed intersection sensitivity if any NaN exists
        all_ok_h = np.ones(test_idx.size, dtype=bool)
        for arr in arr_by_method.values():
            all_ok_h &= np.all(np.isfinite(arr), axis=0)
        if not np.all(all_ok_h):
            dropped_h = [int(test_idx[i]) for i in np.where(~all_ok_h)[0]]
            idx_sub = test_idx[all_ok_h]
            sing_sub = sing_mask[all_ok_h]
            inter_means = {}
            for m, arr in arr_by_method.items():
                sub = arr[:, all_ok_h]
                inter_means[m] = {
                    "mean": float(np.mean(sub)),
                    "sd_seed": float(np.std(sub.mean(axis=1), ddof=1)) if sub.shape[0] > 1 else 0.0,
                    "top10_per_seed_avg": float(np.mean([top10_mean(sub[i]) for i in range(sub.shape[0])])),
                }
            inter_paired: Dict[str, Dict[str, Any]] = {}
            for ref in refs:
                if ref not in arr_by_method:
                    continue
                pr: Dict[str, float] = {}
                tm: Dict[str, Any] = {}
                vr = arr_by_method[ref][:, all_ok_h].mean(axis=0)
                for m, arr in arr_by_method.items():
                    if m == ref or arr.shape[0] != arr_by_method[ref].shape[0]:
                        continue
                    vm = arr[:, all_ok_h].mean(axis=0)
                    st_i = compute_paired_stats(vm - vr, idx_sub, sing_sub)
                    st_i["diff_top10_per_seed_avg"] = float(inter_means[m]["top10_per_seed_avg"] - inter_means[ref]["top10_per_seed_avg"])
                    pr[m] = st_i["wilcoxon_day_p"]
                    tm[m] = st_i
                ph = holm_bonferroni(pr)
                for m in tm:
                    tm[m]["holm_day_p"] = ph[m]
                inter_paired[ref] = tm
            suite_rep["all_method_intersection"] = {
                "n_hours_kept": int(np.sum(all_ok_h)),
                "n_hours_dropped": int(np.sum(~all_ok_h)),
                "dropped_hour_idx": dropped_h,
                "methods": inter_means,
                "paired": inter_paired,
            }

        report["suites"][sname] = suite_rep

    report["total_stage1"] = total_s1
    report["total_runs"] = total_runs
    report["local_failure_diagnosis"] = inspect_failures_locally()
    report["elapsed_sec"] = float(time.perf_counter() - t0)

    out_p = OUT_DIR / "cellwise_pairing_v1.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Concise console summary
    print(f"[INVENTORY] stage1={total_s1}, runs={total_runs}, val_curve_nans={report['val_curve_nans']}, nan_runs={len(report['nan_runs'])}")
    for nr in report["nan_runs"]:
        print(f"  NaN: {nr['suite']} | {nr['method']} s{nr['seed']} | n_ok={nr['n_ok']}/{nr['n_tot']} bad_hour={nr['bad_hour_idx']}")
    print("\n[LOCAL FAILURE DIAGNOSIS (Gurobi 13.0.2)]")
    for fd in report["local_failure_diagnosis"]:
        print(
            f"  {fd['method']:<20} s{fd['seed']} h={fd['hour_idx']} ({fd['timestamp']}) | "
            f"xi_hat=[{fd['xi_hat_min']:.1f},{fd['xi_hat_max']:.1f}] sum={fd['xi_hat_sum']:.1f} zeros={fd['xi_hat_zeros']} | "
            f"DA_ok={fd['da_valid_local_g13']} (shed={fd['da_shed_mw_local_g13']}) | "
            f"RT_ok={fd['rt_valid_local_g13']} (reg={fd['rt_regret_local_g13']})"
        )
    print("\n[CHRONO STRESS: ORIG vs CELL-WISE (s,h) vs 873-H ALL-INTERSECTION]")
    cs = report["suites"]["chrono_stress_lte0.85_eq1e-6"]
    print(f"  max_abs_delta_orig_recheck (all suites checked): {max(v['max_abs_delta_orig_recheck'] for v in report['suites'].values()):.3e}")
    for ref in ("hard_kkt_raw", "damped_hard_kkt", "sparse_p005_cap099"):
        print(f"  --- ref={ref} ---")
        for m in ("hard_kkt_raw", "hard_pear_raw", "hard_pear_norm", "damped_hard_kkt", "dqp_lsq_exact", "dxpp_official", "sparse_p005_cap099", "sparse_p005_cap099_gated"):
            if m == ref or m not in cs["paired_cellwise"][ref]:
                continue
            c = cs["paired_cellwise"][ref][m]
            i = cs["all_method_intersection"]["paired"][ref][m]
            orig_s = f"{c['orig_diff_mean']:+7.2f} (hP={c['orig_holm_day_p']:.5f})" if "orig_diff_mean" in c else "   n/a             "
            print(
                f"    {m:<25} | orig={orig_s} | "
                f"cell={c['diff_cell_mean']:+7.2f} [{c['day_boot_ci95'][0]:+6.1f},{c['day_boot_ci95'][1]:+6.1f}] hP={c['holm_day_p']:.5f} (drop={c['n_cells_dropped']}) | "
                f"873h={i['diff_hour_mean']:+7.2f} [{i['day_boot_ci95'][0]:+6.1f},{i['day_boot_ci95'][1]:+6.1f}] hP={i['holm_day_p']:.5f}"
            )
    print(f"\n[SAVED] {out_p} ({report['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
