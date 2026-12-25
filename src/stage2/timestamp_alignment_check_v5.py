# -*- coding: utf-8 -*-
"""
Step 0.3: TwInSolar 10-Minute Timestamp Alignment Sensitivity Check (v5).

Strictly READ-ONLY with respect to 26_op-fc/data/ and data_v3/.
Zero 26_op-fc Python imports (verified at startup).

Checks:
  1. Exact head/tail/row-count/missing-timestamp audit of all 8 raw TwInSolar streams.
  2. Exact equality comparison of raw streams vs data_v3/{prepared_v3.parquet, sim_timeseries_v3.csv}.
  3. 729-day Oracle QP solve sensitivity under:
       - (A) baseline_v3: existing start-of-period interpretation (no shift)
       - (B) tariff_shed_shifted: keep load/PV labels, evaluate TOU c_buy & h_t at (ts - 10 min)
       - (C) full_stream_shifted: shift all raw streams from end-of-period label to start-of-period
             (ts -> ts - 10 min), keeping 2021-01-02..2022-12-31 (noting IUT tail gap at 2023-01-01 00:00)
  4. Dedicated inspection of: 2022-02-01 08:00, 2022-03-08 08:00, 2022-03-28 08:00, 2022-12-31 23:50,
     plus 2022-03-02 13:00-13:30 CROUS spike noted in Round 4.

Output: results/stage2_v5/timestamp_alignment_sensitivity_v5.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "pilot"))
sys.path.insert(0, str(ROOT / "src" / "stage2"))

from qp_microgrid_v4 import (
    DT_H,
    T_STEPS,
    build_microgrid_qp_v4,
    solve_sparse_qp_gurobi_v4,
)
from standalone_v4_utils import (
    load_v4_model_cfg,
    load_v4_timeseries_and_ev,
    verify_zero_opfc_imports,
)

RAW_DIR = ROOT.parent / "26_op-fc" / "data" / "6_twinsolar" / "Data Files"
OUT_PATH = ROOT / "results" / "stage2_v5" / "timestamp_alignment_sensitivity_v5.json"


def build_tou_and_shed(idx: pd.DatetimeIndex):
    hours = idx.hour + idx.minute / 60.0
    c_buy = np.full(len(idx), 0.12, dtype=np.float64)
    c_buy[(hours >= 7.0) & (hours < 8.0)] = 0.16
    c_buy[(hours >= 20.0) & (hours < 23.0)] = 0.16
    c_buy[(hours >= 8.0) & (hours < 20.0)] = 0.22
    c_sell = np.full(len(idx), 0.06, dtype=np.float64)
    h_t = np.where((hours >= 8.0) & (hours < 20.0), 0.05, 0.0).astype(np.float64)
    return c_buy, c_sell, h_t


def read_raw_stream(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    c0 = df.columns[0]
    ts = pd.to_datetime(df[c0])
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    df[c0] = ts
    return df.set_index(c0).sort_index()


def main() -> None:
    z = verify_zero_opfc_imports()
    assert z["zero_opfc_import_passed"], f"opfc import leak: {z}"
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_files = {
        "Meteo_Terre_Sainte": RAW_DIR / "Meteo_Terre_Sainte.txt",
        "CROUS_load": RAW_DIR / "load" / "CROUS_load.txt",
        "ESIROI_load": RAW_DIR / "load" / "ESIROI_load.txt",
        "IUT_load": RAW_DIR / "load" / "IUT_load.txt",
        "ESIROI_IUT2_HVAC": RAW_DIR / "load" / "ESIROI_IUT2_HVAC.txt",
        "Dpt_1_2_PV": RAW_DIR / "pv" / "Dpt_1_2_PV.txt",
        "ENERPOS_PV": RAW_DIR / "pv" / "ENERPOS_PV.txt",
        "ESIROI_PV": RAW_DIR / "pv" / "ESIROI_PV.txt",
    }

    stream_audit: Dict[str, Any] = {}
    raw_dfs: Dict[str, pd.DataFrame] = {}
    for name, path in raw_files.items():
        df = read_raw_stream(path)
        raw_dfs[name] = df
        diffs = df.index.to_series().diff().dropna()
        expected_10m = pd.Timedelta(minutes=10)
        n_gaps = int((diffs != expected_10m).sum())
        stream_audit[name] = {
            "path": str(path),
            "n_rows": int(len(df)),
            "head": str(df.index[0]),
            "tail": str(df.index[-1]),
            "n_non_10min_steps": n_gaps,
            "n_duplicate_timestamps": int(df.index.duplicated().sum()),
            "has_2023_01_01_00_00": bool(pd.Timestamp("2023-01-01 00:00:00") in df.index),
            "columns": list(df.columns),
        }

    # Check exact equality with data_v3
    ts_v3, ev_v3, meta_v3 = load_v4_timeseries_and_ev()
    prep_v3 = pd.read_parquet(ROOT / "data_v3" / "prepared_v3.parquet").sort_index()
    if getattr(prep_v3.index, "tz", None) is not None:
        prep_v3.index = prep_v3.index.tz_localize(None)

    common_idx = ts_v3.index
    eq_checks: Dict[str, Any] = {}
    for nm, col_raw, col_prep in [
        ("CROUS_load", "CROUS", "CROUS"),
        ("ESIROI_load", "ESIROI_SEASOI", "ESIROI_SEASOI"),
        ("IUT_load", "Total", "Total"),
        ("Meteo_Terre_Sainte", "GHI", "GHI"),
    ]:
        if col_prep in prep_v3.columns and col_raw in raw_dfs[nm].columns:
            inter = common_idx.intersection(raw_dfs[nm].index)
            diff = (raw_dfs[nm].loc[inter, col_raw].astype(float) - prep_v3.loc[inter, col_prep].astype(float)).abs()
            eq_checks[f"{nm}.{col_raw}_vs_prep.{col_prep}"] = {
                "n_common_rows": int(len(inter)),
                "n_exact_equal": int((diff == 0.0).sum()),
                "max_abs_diff": float(diff.max()),
            }
        else:
            eq_checks[f"{nm}.{col_raw}_vs_prep.{col_prep}"] = {"note": "column not in prepared_v3"}

    # Check total load & PV reconstruction vs sim_timeseries_v3
    l_sum = (
        raw_dfs["CROUS_load"]["CROUS"].reindex(common_idx)
        + raw_dfs["ESIROI_load"]["ESIROI_SEASOI"].reindex(common_idx).fillna(0.0)
        + raw_dfs["IUT_load"]["Total"].reindex(common_idx)
    )
    pv_sum = (
        raw_dfs["Dpt_1_2_PV"]["Dpt_1_2_Prod_kW"].reindex(common_idx).clip(lower=0.0)
        + raw_dfs["ENERPOS_PV"]["ENERPOS_Prod_kW"].reindex(common_idx).clip(lower=0.0)
        + raw_dfs["ESIROI_PV"]["ESIROI_Prod_kW"].reindex(common_idx).clip(lower=0.0)
    )
    eq_checks["raw_sum_load_vs_sim_v3"] = {
        "n_non_nan": int(l_sum.notna().sum()),
        "max_abs_diff": float((l_sum - ts_v3["L_t"]).abs().max()),
        "n_exact_equal": int(((l_sum - ts_v3["L_t"]).abs() <= 1e-9).sum()),
    }
    eq_checks["raw_sum_pv_vs_sim_v3"] = {
        "n_non_nan": int(pv_sum.notna().sum()),
        "max_abs_diff": float((pv_sum - ts_v3["p_pv"]).abs().max()),
        "n_exact_equal": int(((pv_sum - ts_v3["p_pv"]).abs() <= 1e-9).sum()),
    }

    # Special timestamps inspection
    spot_ts = [
        "2022-02-01 07:50:00", "2022-02-01 08:00:00", "2022-02-01 08:10:00",
        "2022-03-08 07:50:00", "2022-03-08 08:00:00", "2022-03-08 08:10:00",
        "2022-03-28 07:50:00", "2022-03-28 08:00:00", "2022-03-28 08:10:00",
        "2022-03-02 13:00:00", "2022-03-02 13:10:00", "2022-03-02 13:20:00", "2022-03-02 13:30:00",
        "2022-12-31 23:40:00", "2022-12-31 23:50:00",
    ]
    p_g_max = float(ts_v3["p_g_max"].iloc[0])
    p_b_max = 25.0
    spot_audit: Dict[str, Any] = {}
    for s in spot_ts:
        t_cur = pd.Timestamp(s)
        t_prev = t_cur - pd.Timedelta(minutes=10)
        _, _, h_cur = build_tou_and_shed(pd.DatetimeIndex([t_cur]))
        _, _, h_sh = build_tou_and_shed(pd.DatetimeIndex([t_prev]))
        L_val = float(ts_v3.loc[t_cur, "L_t"])
        PV_val = float(ts_v3.loc[t_cur, "p_pv"])
        crous_val = float(raw_dfs["CROUS_load"].loc[t_cur, "CROUS"]) if t_cur in raw_dfs["CROUS_load"].index else None
        gap_cur = max(0.0, (1.0 - float(h_cur[0])) * L_val - PV_val - p_g_max - p_b_max) * DT_H
        gap_sh = max(0.0, (1.0 - float(h_sh[0])) * L_val - PV_val - p_g_max - p_b_max) * DT_H
        spot_audit[s] = {
            "L_t_kw": L_val, "p_pv_kw": PV_val, "CROUS_raw_kw": crous_val,
            "h_t_start_label": float(h_cur[0]), "h_t_end_label_shifted": float(h_sh[0]),
            "deficit_lb_start_kwh": float(gap_cur), "deficit_lb_shifted_kwh": float(gap_sh),
            "delta_deficit_lb_kwh": float(gap_sh - gap_cur),
        }

    # Build shifted timeseries B (tariff/h_t shifted) and C (all streams shifted ts -> ts - 10min)
    cb_cur, cs_cur, ht_cur = build_tou_and_shed(ts_v3.index)
    cb_sh, cs_sh, ht_sh = build_tou_and_shed(ts_v3.index - pd.Timedelta(minutes=10))
    n_cb_diff = int((cb_cur != cb_sh).sum())
    n_ht_diff = int((ht_cur != ht_sh).sum())

    # Deficit lower bound comparison on 2021-2022 and 2022
    req_cur = (1.0 - ht_cur) * ts_v3["L_t"].to_numpy() - ts_v3["p_pv"].to_numpy()
    req_sh = (1.0 - ht_sh) * ts_v3["L_t"].to_numpy() - ts_v3["p_pv"].to_numpy()
    gap_all_cur = np.maximum(0.0, req_cur - p_g_max - p_b_max) * DT_H
    gap_all_sh = np.maximum(0.0, req_sh - p_g_max - p_b_max) * DT_H
    m2022 = (ts_v3.index.year == 2022)
    m2022_52559 = m2022 & (ts_v3.index != pd.Timestamp("2022-01-01 00:00:00"))

    # Full stream shift (C): shift every raw stream's timestamp back 10 min; check 2022-12-31 23:50 IUT tail
    l_crous_sh = raw_dfs["CROUS_load"]["CROUS"].copy(); l_crous_sh.index = l_crous_sh.index - pd.Timedelta(minutes=10)
    l_esi_sh = raw_dfs["ESIROI_load"]["ESIROI_SEASOI"].copy(); l_esi_sh.index = l_esi_sh.index - pd.Timedelta(minutes=10)
    l_iut_sh = raw_dfs["IUT_load"]["Total"].copy(); l_iut_sh.index = l_iut_sh.index - pd.Timedelta(minutes=10)
    pv_dpt_sh = raw_dfs["Dpt_1_2_PV"]["Dpt_1_2_Prod_kW"].copy(); pv_dpt_sh.index = pv_dpt_sh.index - pd.Timedelta(minutes=10)
    pv_ene_sh = raw_dfs["ENERPOS_PV"]["ENERPOS_Prod_kW"].copy(); pv_ene_sh.index = pv_ene_sh.index - pd.Timedelta(minutes=10)
    pv_esi_sh = raw_dfs["ESIROI_PV"]["ESIROI_Prod_kW"].copy(); pv_esi_sh.index = pv_esi_sh.index - pd.Timedelta(minutes=10)

    iut_missing_at_2022_12_31_2350 = bool(pd.Timestamp("2022-12-31 23:50:00") not in l_iut_sh.index)
    # Build ts_C on common_idx; forward-fill the single 2022-12-31 23:50 IUT boundary slot (explicitly recorded)
    ts_B = ts_v3.copy()
    ts_B["c_buy"] = cb_sh
    ts_B["c_sell"] = cs_sh
    ts_B["h_t"] = ht_sh

    ts_C = ts_v3.copy()
    ts_C["L_t"] = (
        l_crous_sh.reindex(common_idx)
        + l_esi_sh.reindex(common_idx).fillna(0.0)
        + l_iut_sh.reindex(common_idx).ffill()
    ).to_numpy(dtype=np.float64)
    ts_C["p_pv"] = (
        pv_dpt_sh.reindex(common_idx).clip(lower=0.0)
        + pv_ene_sh.reindex(common_idx).clip(lower=0.0)
        + pv_esi_sh.reindex(common_idx).clip(lower=0.0)
    ).to_numpy(dtype=np.float64)
    # Notice: after shifting streams to start-of-period, c_buy and h_t at index ts ARE the true interval-start tariff/h_t!
    ts_C["c_buy"] = cb_cur
    ts_C["c_sell"] = cs_cur
    ts_C["h_t"] = ht_cur

    # Solve 729-day Oracle QP under (A) baseline_v3, (B) tariff_shed_shifted, (C) full_stream_shifted
    model_cfg = load_v4_model_cfg()
    ev_by_date = {str(k): g.copy() for k, g in ev_v3.groupby("date")}
    target_days = sorted({d.isoformat() for d in ts_v3.index.date if d.isoformat() >= "2021-01-02"})
    assert len(target_days) == 729

    def _solve_all_729(ts_df: pd.DataFrame, label: str) -> Dict[str, Any]:
        ts_by_d = {d.isoformat(): g for d, g in ts_df.groupby(ts_df.index.date)}
        objs, ems, curts, sheds, peak_days_em = {}, {}, {}, {}, []
        for did in target_days:
            df = ts_by_d[did].iloc[:T_STEPS]
            xi = np.concatenate([df["L_t"].to_numpy(dtype=np.float64), df["p_pv"].to_numpy(dtype=np.float64)])
            sqp = build_microgrid_qp_v4(model_cfg, df, ev_by_date.get(did), keep_zero_shed_vars=False)
            b, h = sqp.rhs(xi)
            sol = solve_sparse_qp_gurobi_v4(sqp.P_sp, sqp.q, sqp.A_sp, b, sqp.G_sp, h, need_duals=False)
            assert sol["status"] == "optimal", f"{label} Oracle failed on {did}"
            sx = sqp.split_x(sol["x"])
            em = float(DT_H * np.sum(np.maximum(sx["p_em"], 0.0)))
            objs[did] = float(sol["obj"])
            ems[did] = em
            curts[did] = float(DT_H * np.sum(sx["p_curt"]))
            sheds[did] = float(DT_H * np.sum(sx["p_shed"]))
            if em > 1e-5:
                peak_days_em.append(did)
        d22 = [d for d in target_days if d.startswith("2022-")]
        return {
            "label": label,
            "n_days": len(target_days),
            "obj_mean_729d": float(np.mean([objs[d] for d in target_days])),
            "obj_mean_2022": float(np.mean([objs[d] for d in d22])),
            "em_total_729d_kwh": float(sum(ems.values())),
            "em_total_2022_kwh": float(sum(ems[d] for d in d22)),
            "n_em_days_729d": len(peak_days_em),
            "n_em_days_2022": sum(1 for d in d22 if ems[d] > 1e-5),
            "em_days_2022": sorted(d for d in d22 if ems[d] > 1e-5),
            "curt_mean_2022_kwh": float(np.mean([curts[d] for d in d22])),
            "shed_mean_2022_kwh": float(np.mean([sheds[d] for d in d22])),
            "_objs": objs,
            "_ems": ems,
        }

    print("[Step 0.3] Solving 729-day Oracle QP for (A) baseline_v3, (B) tariff_shed_shifted, (C) full_stream_shifted...")
    res_A = _solve_all_729(ts_v3, "A_baseline_v3_start_label")
    res_B = _solve_all_729(ts_B, "B_tariff_shed_shifted_10m")
    res_C = _solve_all_729(ts_C, "C_full_stream_shifted_10m_iut_ffill_last")

    def _diff_summary(ra: Dict[str, Any], rb: Dict[str, Any]) -> Dict[str, Any]:
        d22 = [d for d in target_days if d.startswith("2022-")]
        dobj_all = [rb["_objs"][d] - ra["_objs"][d] for d in target_days]
        dobj_22 = [rb["_objs"][d] - ra["_objs"][d] for d in d22]
        dem_all = [rb["_ems"][d] - ra["_ems"][d] for d in target_days]
        dem_22 = [rb["_ems"][d] - ra["_ems"][d] for d in d22]
        em_changed = [(d, ra["_ems"][d], rb["_ems"][d], rb["_ems"][d] - ra["_ems"][d]) for d in target_days if abs(rb["_ems"][d] - ra["_ems"][d]) > 1e-4]
        em_changed.sort(key=lambda x: -abs(x[3]))
        return {
            "delta_obj_mean_729d": float(np.mean(dobj_all)),
            "delta_obj_max_abs_729d": float(np.max(np.abs(dobj_all))),
            "delta_obj_mean_2022": float(np.mean(dobj_22)),
            "delta_obj_max_abs_2022": float(np.max(np.abs(dobj_22))),
            "delta_em_total_729d_kwh": float(np.sum(dem_all)),
            "delta_em_total_2022_kwh": float(np.sum(dem_22)),
            "n_days_em_changed_gt_1e4": len(em_changed),
            "top_em_changed_days": [
                {"date": d, "em_A_kwh": a, "em_other_kwh": b, "delta_kwh": delta}
                for d, a, b, delta in em_changed[:15]
            ],
            "new_em_days": sorted(set(rb["em_days_2022"]) - set(ra["em_days_2022"])),
            "lost_em_days": sorted(set(ra["em_days_2022"]) - set(rb["em_days_2022"])),
        }

    # Check 2022-12-31 23:50 specifically in raw vs shifted
    tail_2022_12_31 = {
        "IUT_missing_at_shifted_2022_12_31_23_50": iut_missing_at_2022_12_31_2350,
        "IUT_raw_2022_12_31_23_50": float(raw_dfs["IUT_load"].loc[pd.Timestamp("2022-12-31 23:50:00"), "Total"]),
        "CROUS_raw_2023_01_01_00_00": float(raw_dfs["CROUS_load"].loc[pd.Timestamp("2023-01-01 00:00:00"), "CROUS"]),
        "ESIROI_raw_2023_01_01_00_00": float(raw_dfs["ESIROI_load"].loc[pd.Timestamp("2023-01-01 00:00:00"), "ESIROI_SEASOI"]),
        "note": "In stream-shift (C), IUT Total ends at 2022-12-31 23:50 (maps to 23:40); slot 23:50 was forward-filled from 23:40 solely for this sensitivity check.",
    }

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "zero_opfc_import_passed": bool(z["zero_opfc_import_passed"]),
        "raw_stream_audit": stream_audit,
        "raw_vs_data_v3_equality": eq_checks,
        "n_tou_c_buy_changes_730d": n_cb_diff,
        "n_h_t_changes_730d": n_ht_diff,
        "deficit_lower_bound_check": {
            "total_730d_start_kwh": float(gap_all_cur.sum()),
            "total_730d_tariff_shifted_kwh": float(gap_all_sh.sum()),
            "total_2022_start_kwh": float(gap_all_cur[m2022].sum()),
            "total_2022_tariff_shifted_kwh": float(gap_all_sh[m2022].sum()),
            "total_2022_52559_common_start_kwh": float(gap_all_cur[m2022_52559].sum()),
            "total_2022_52559_common_tariff_shifted_kwh": float(gap_all_sh[m2022_52559].sum()),
            "delta_2022_52559_common_kwh": float(gap_all_sh[m2022_52559].sum() - gap_all_cur[m2022_52559].sum()),
        },
        "spot_timestamps": spot_audit,
        "tail_2022_12_31_detail": tail_2022_12_31,
        "oracle_729d": {
            "A_baseline_v3": {k: v for k, v in res_A.items() if not k.startswith("_")},
            "B_tariff_shed_shifted": {k: v for k, v in res_B.items() if not k.startswith("_")},
            "C_full_stream_shifted": {k: v for k, v in res_C.items() if not k.startswith("_")},
        },
        "diffs": {
            "B_minus_A": _diff_summary(res_A, res_B),
            "C_minus_A": _diff_summary(res_A, res_C),
        },
        "wall_sec": float(time.perf_counter() - t0),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Step 0.3 DONE] Saved {OUT_PATH} ({report['wall_sec']:.1f}s)")
    print(f"  TOU c_buy changes: {n_cb_diff}, h_t changes: {n_ht_diff}")
    print(f"  Deficit LB 2022 (52559): {report['deficit_lower_bound_check']['total_2022_52559_common_start_kwh']:.4f} -> {report['deficit_lower_bound_check']['total_2022_52559_common_tariff_shifted_kwh']:.4f} kWh (delta={report['deficit_lower_bound_check']['delta_2022_52559_common_kwh']:+.4f})")
    print(f"  Oracle 729d em: A={res_A['em_total_729d_kwh']:.4f} | B={res_B['em_total_729d_kwh']:.4f} | C={res_C['em_total_729d_kwh']:.4f} kWh")
    print(f"  Oracle 2022 em: A={res_A['em_total_2022_kwh']:.4f} | B={res_B['em_total_2022_kwh']:.4f} | C={res_C['em_total_2022_kwh']:.4f} kWh")
    print(f"  Oracle 2022 obj mean: A={res_A['obj_mean_2022']:.2f} | B={res_B['obj_mean_2022']:.2f} | C={res_C['obj_mean_2022']:.2f}")


if __name__ == "__main__":
    main()
