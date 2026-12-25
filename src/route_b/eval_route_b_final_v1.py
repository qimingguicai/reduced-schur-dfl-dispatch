# -*- coding: utf-8 -*-
"""
Statistical evaluation & aggregation for Route B Final (results/route_b_final_v1/).

Computes for every (protocol, regime) suite:
  - Per-method seed Mean ± SD, Median, Top-10%, Top-1%, MSE, fallback rates, bwd ms, wall s, physical metrics
  - Hour-level paired diffs vs reference methods (hard_kkt_raw, dxpp_official, dqp_lsq_exact, sparse_p005_cap099)
  - 5,000-rep day-block bootstrap 95% CIs + paired Wilcoxon signed-rank + Holm-Bonferroni corrected p
  - Separate LICQ-singular vs non-singular test-hour subset breakdown!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "results" / "route_b_final_v1"

METHODS_ORDER = [
    "hard_kkt_raw",
    "hard_pear_raw",
    "hard_pear_norm",
    "damped_hard_kkt",
    "dqp_lsq_exact",
    "dxpp_official",
    "sparse_p005_cap099",
    "sparse_p005_cap099_gated",
    "sparse_p005_cap099_fixed_eta",
    "sparse_p005_cap099_random_nb",
]


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running = max(running, adj)
        out[k] = float(running)
    return out


def day_block_bootstrap(diff_vec: np.ndarray, test_idx: np.ndarray, n_boot: int = 5000, seed: int = 2026) -> List[float]:
    days = test_idx // 24
    uniq_days = np.unique(days)
    day_groups = [diff_vec[days == d] for d in uniq_days]
    rng = np.random.default_rng(seed)
    nd = len(day_groups)
    # Precompute day sums & counts for ultra-fast exact weighted block bootstrap
    d_sums = np.array([np.nansum(g) for g in day_groups], dtype=np.float64)
    d_cnts = np.array([np.sum(np.isfinite(g)) for g in day_groups], dtype=np.float64)
    idx = rng.integers(0, nd, size=(n_boot, nd))
    boots = d_sums[idx].sum(axis=1) / np.maximum(d_cnts[idx].sum(axis=1), 1.0)
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main() -> None:
    all_suites: Dict[str, Any] = {}
    for sdir in sorted(OUT_ROOT.iterdir()):
        if not sdir.is_dir() or not (sdir / "stage1").exists():
            continue
        sname = sdir.name
        s1_files = sorted((sdir / "stage1").glob("stage1_s*.json"))
        if not s1_files:
            continue
        s1_blobs = {int(p.stem.split("_s")[-1]): json.loads(p.read_text(encoding="utf-8")) for p in s1_files}
        seeds = sorted(s1_blobs.keys())
        s0 = s1_blobs[seeds[0]]
        vec0 = np.load(sdir / "stage1" / f"stage1_s{seeds[0]}_test_vec.npz")
        test_idx = vec0["test_idx"]
        sing_mask = vec0["oracle_sing_test"].astype(bool)

        print(
            f"\n==================== {sname} (seeds={seeds}, tr={s0['n_train']} va={s0['n_val']} te={s0['n_test']}, "
            f"oracle_sing={s0['oracle_audit']['oracle_unreg_kkt_sing_pct']:.1f}%, test_sing={s0['oracle_sing_test_pct']:.1f}%) ===================="
        )
        suite_out: Dict[str, Any] = {
            "seeds": seeds,
            "n_train": s0["n_train"], "n_val": s0["n_val"], "n_test": s0["n_test"],
            "oracle_audit": s0["oracle_audit"],
            "oracle_sing_test_pct": s0["oracle_sing_test_pct"],
            "raw_da_test": s0["raw_da_test"],
            "stage1_mse": {
                "val_mean": float(np.mean([s1_blobs[s]["stage1_val"]["regret_mean"] for s in seeds])),
                "test_mean": float(np.mean([s1_blobs[s]["stage1_test"]["regret_mean"] for s in seeds])),
                "test_sd": float(np.std([s1_blobs[s]["stage1_test"]["regret_mean"] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0,
                "mse_std_mean": float(np.mean([s1_blobs[s]["stage1_test"]["mse_std"] for s in seeds])),
            },
            "methods": {},
            "paired_vs_refs": {},
        }
        print(f"  {'raw_da':<29} | Test={s0['raw_da_test']['regret_mean']:7.1f} | mse={s0['raw_da_test']['mse_std']:.4f}")
        print(f"  {'stage1_mse':<29} | Test={suite_out['stage1_mse']['test_mean']:7.1f}±{suite_out['stage1_mse']['test_sd']:5.1f} | mse={suite_out['stage1_mse']['mse_std_mean']:.4f}")

        vecs_by_method: Dict[str, np.ndarray] = {}
        for m in METHODS_ORDER:
            m_blobs = []
            m_vecs = []
            for s in seeds:
                sp = sdir / "runs" / f"{m}_s{s}" / "summary.json"
                vp = sdir / "runs" / f"{m}_s{s}" / "test_vec.npz"
                if sp.exists() and vp.exists():
                    m_blobs.append(json.loads(sp.read_text(encoding="utf-8")))
                    m_vecs.append(np.load(vp)["regrets"])
            if not m_blobs:
                continue
            arr_s = np.stack(m_vecs, axis=0)  # (n_seeds, n_test)
            mean_h = np.nanmean(arr_s, axis=0)
            vecs_by_method[m] = mean_h
            t_means = [b["test"]["regret_mean"] for b in m_blobs]
            t_meds = [b["test"]["regret_median"] for b in m_blobs]
            t_t10 = [b["test"]["regret_top10"] for b in m_blobs]
            t_t1 = [b["test"]["regret_top1"] for b in m_blobs]
            t_mses = [b["test"]["mse_std"] for b in m_blobs]
            t_shed = [b["test"]["phys"]["shed_mw_mean"] for b in m_blobs]
            t_curt = [b["test"]["phys"]["curt_mw_mean"] for b in m_blobs]
            t_n1max = [b["test"]["phys"]["max_n1_load_max"] for b in m_blobs]
            upd = [max(b["effective_updates"], 1) for b in m_blobs]
            rec = {
                "n_seeds": len(m_blobs),
                "seeds": [b["seed"] for b in m_blobs],
                "best_eps": [b["best_ep"] for b in m_blobs],
                "val_mean": float(np.mean([b["best_val_regret_mean"] for b in m_blobs])),
                "test_mean": float(np.mean(t_means)),
                "test_sd": float(np.std(t_means, ddof=1)) if len(t_means) > 1 else 0.0,
                "test_per_seed": {str(b["seed"]): b["test"]["regret_mean"] for b in m_blobs},
                "test_median_mean": float(np.mean(t_meds)),
                "test_top10_mean": float(np.mean(t_t10)),
                "test_top1_mean": float(np.mean(t_t1)),
                "test_sing_mean": float(np.nanmean(mean_h[sing_mask])) if np.any(sing_mask) else float("nan"),
                "test_nonsing_mean": float(np.nanmean(mean_h[~sing_mask])) if np.any(~sing_mask) else float("nan"),
                "mse_std_mean": float(np.mean(t_mses)),
                "shed_mw_mean": float(np.mean(t_shed)),
                "curt_mw_mean": float(np.mean(t_curt)),
                "max_n1_load_max": float(np.max(t_n1max)),
                "damp_fb_mean": float(np.mean([b["n_damp_fb"] for b in m_blobs])),
                "damp_fb_pct": float(100.0 * np.mean([b["n_damp_fb"] / u for b, u in zip(m_blobs, upd)])),
                "chol_lstsq_fb_mean": float(np.mean([b["n_chol_lstsq_fb"] for b in m_blobs])),
                "lsq_fb_mean": float(np.mean([b["n_lsq_fb"] for b in m_blobs])),
                "lsq_fb_pct": float(100.0 * np.mean([b["n_lsq_fb"] / u for b, u in zip(m_blobs, upd)])),
                "dxpp_lu_fb_mean": float(np.mean([b["n_dxpp_lu_fb"] for b in m_blobs])),
                "skips_total": int(sum(b["skips"] for b in m_blobs)),
                "nonfin_skips_total": int(sum(b["nonfin_skips"] for b in m_blobs)),
                "bwd_ms_mean": float(np.mean([b["bwd_ms_mean"] for b in m_blobs])),
                "wall_sec_mean": float(np.mean([b["wall_sec"] for b in m_blobs])),
                "n_cand_mean": float(np.mean([b["n_cand_mean"] for b in m_blobs])),
                "zero_opfc_all_passed": all(b.get("zero_opfc_import_passed", False) for b in m_blobs),
            }
            suite_out["methods"][m] = rec
            print(
                f"  {m:<29} | Val={rec['val_mean']:7.1f} | Test={rec['test_mean']:7.1f}±{rec['test_sd']:5.1f} "
                f"| T10={rec['test_top10_mean']:7.1f} | Sing={rec['test_sing_mean']:7.1f} NS={rec['test_nonsing_mean']:7.1f} "
                f"| damp={rec['damp_fb_pct']:4.1f}% lsq={rec['lsq_fb_pct']:4.1f}% | bwd={rec['bwd_ms_mean']:5.2f}ms | wall={rec['wall_sec_mean']:5.0f}s"
            )

        for ref in ("hard_kkt_raw", "dxpp_official", "dqp_lsq_exact", "sparse_p005_cap099"):
            if ref not in vecs_by_method:
                continue
            p_raw = {}
            tmp_out = {}
            for m, vec in vecs_by_method.items():
                if m == ref or suite_out["methods"][m]["n_seeds"] != suite_out["methods"][ref]["n_seeds"]:
                    continue
                diff = vec - vecs_by_method[ref]
                ok = np.isfinite(diff)
                d_ok = diff[ok]
                ci = day_block_bootstrap(diff, test_idx)
                try:
                    w_p = float(stats.wilcoxon(d_ok).pvalue)
                except Exception:
                    w_p = 1.0
                # Also day-level mean diffs for robust day-clustered Wilcoxon
                days = test_idx[ok] // 24
                d_day = np.array([np.mean(d_ok[days == d]) for d in np.unique(days)])
                try:
                    wd_p = float(stats.wilcoxon(d_day).pvalue)
                except Exception:
                    wd_p = 1.0
                p_raw[m] = wd_p
                tmp_out[m] = {
                    "diff_mean": float(np.mean(d_ok)),
                    "diff_sing": float(np.nanmean(diff[sing_mask])) if np.any(sing_mask) else float("nan"),
                    "diff_nonsing": float(np.nanmean(diff[~sing_mask])) if np.any(~sing_mask) else float("nan"),
                    "day_boot_ci95": ci,
                    "wilcoxon_hour_p": w_p,
                    "wilcoxon_day_p": wd_p,
                }
            p_holm = holm_bonferroni(p_raw)
            for m in tmp_out:
                tmp_out[m]["holm_day_p"] = p_holm[m]
            suite_out["paired_vs_refs"][ref] = tmp_out

        # Also save key summary print for hard_kkt_raw and dxpp_official
        for ref in ("hard_kkt_raw", "dxpp_official", "dqp_lsq_exact"):
            if ref not in suite_out["paired_vs_refs"]:
                continue
            print(f"  --- Paired vs {ref} (day-block 95% CI, Holm day-Wilcoxon p) ---")
            for m, d in suite_out["paired_vs_refs"][ref].items():
                print(f"    {m:<29} Δ={d['diff_mean']:+6.1f} [{d['day_boot_ci95'][0]:+6.1f}, {d['day_boot_ci95'][1]:+6.1f}] Sing={d['diff_sing']:+6.1f} NS={d['diff_nonsing']:+6.1f} hP={d['holm_day_p']:.4f}")
        all_suites[sname] = suite_out

    out_p = OUT_ROOT / "route_b_final_v1_summary.json"
    out_p.write_text(json.dumps(all_suites, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
