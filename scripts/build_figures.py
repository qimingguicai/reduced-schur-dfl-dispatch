# -*- coding: utf-8 -*-
"""
Generate all 6 publication-grade, British-English, zero-jargon, zero-overlap
SEGAN manuscript figures (Figs. 2-7) directly from frozen read-only JSONs:
  - results/stage2_v5/*.json (TwInSolar 144-slot microgrid, v5 frozen)
  - results/route_b_final_v1/*.json (NREL RTS-GMLC 73-bus N-1 SC-DC-OPF, frozen)
  - results/stage2_v4/physical_breakdown_v4.json (EV 10952 QP-parity trajectory)

Never modifies any file inside results/. Writes PDF+PNG into manuscript/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V5 = ROOT / "results" / "stage2_v5"
RB = ROOT / "results" / "route_b_final_v1"
V4 = ROOT / "results" / "stage2_v4"
OUT = ROOT / "manuscript" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Consistent colorblind-safe palette across all figures
COL = {
    "stage1": "#7f7f7f",
    "hard_kkt_raw": "#d62728",
    "hard_pear_raw": "#8c564b",
    "hard_pear_norm": "#1f77b4",
    "damped_hard_kkt": "#ff7f0e",
    "dqp": "#9467bd",
    "dxpp": "#bcbd22",
    "optnet": "#17a2b8",
    "soft_cap": "#2ca02c",
    "soft_gated": "#0f766e",
    "soft_p005": "#4daf4a",
    "dense": "#7e22ce",
    "fixed_eta": "#e377c2",
    "random_nb": "#525252",
    "oracle": "#222222",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / (stem + '.pdf')}")


# ------------------------------------------------------------------------------
# Fig. 2: Degeneracy Audits & Official Solver Scalability Probe
# ------------------------------------------------------------------------------
def make_fig2_diag_and_probe(pilot: Dict[str, Any], ext: Dict[str, Any], rb: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.25))

    # (a) TwInSolar 2021 Val-61 Brier vs AUROC (vs hard_pear_norm ref)
    ax = axes[0]
    m_specs = [
        ("hard_kkt_raw", "Hard KKT (de-red.)", "o", COL["hard_kkt_raw"], 78),
        ("hard_pear_raw", "Raw PEAR", "v", COL["hard_pear_raw"], 78),
        ("hard_pear_norm", "PEAR-norm", "s", COL["hard_pear_norm"], 82),
        ("dense_soft_0.10_0.05_p0.05", r"Soft $(0.05, 0.05)$", "^", COL["dense"], 86),
        ("soft_0.10_0.05_p0.00", r"Soft $(0, 0.05)$", "D", "#b873e6", 74),
        ("soft_0.10_0.005_p0.05", r"Soft $(0.05, 0.005)$", "P", COL["soft_p005"], 95),
        ("sparse_soft_0.10_0.005_p0", r"Soft $(0, 0.005)$", "*", COL["soft_cap"], 145),
    ]
    for key, lbl, mk, c, sz in m_specs:
        md = pilot["methods"][key]
        bx = md["brier_by_ref"]["hard_pear_norm"]
        ay = md["auroc_by_ref"]["hard_pear_norm"]
        ax.scatter(bx, ay, color=c, marker=mk, s=sz, edgecolor="#222222", lw=0.6, zorder=5, label=lbl)
    ax.axvline(0.0, color=COL["hard_pear_norm"], ls=":", lw=0.9, alpha=0.6)
    ax.invert_xaxis()
    ax.set_ylim(0.742, 0.882)
    ax.set_xlabel("Brier Score vs. PEAR-norm Mask (Lower is better)")
    ax.set_ylabel("AUROC vs. PEAR-norm Mask (Higher is better)")
    ax.set_title("(a) TwInSolar Active-Set Calibration (2021 Val, 61 d)")
    ax.legend(loc="center left", frameon=True, fontsize=6.8)
    ax.text(0.03, 0.97, "De-redundancy cuts Hard KKT\nGramDef: 74.7 -> 2.7 (PEAR-norm: 0.0)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.24", fc="#f4f6f8", ec="#aaaaaa"))

    # (b) External 144-slot microgrid probe: backward time (log scale) across 5 days
    ax = axes[1]
    days = sorted(ext["microgrid_144slot_5days"].keys(), key=lambda d: ext["microgrid_144slot_5days"][d]["dims"]["n"])
    n_vals = [ext["microgrid_144slot_5days"][d]["dims"]["n"] for d in days]
    x = np.arange(len(days))

    opt_b = [ext["microgrid_144slot_5days"][d]["solvers"]["optnet_qpth"]["total_sec"] * 1000.0 for d in days]
    ev_hk = [ext["microgrid_144slot_5days"][d]["ev_elim_production_timing"]["ev_elim_hard_kkt_bwd_sec"] * 1000.0 for d in days]
    ev_sp = [ext["microgrid_144slot_5days"][d]["ev_elim_production_timing"]["ev_elim_sparse_soft_bwd_sec"] * 1000.0 for d in days]
    dqp_b = [ext["microgrid_144slot_5days"][d]["solvers"]["dqp_official"]["bwd_sec"] * 1000.0 for d in days]
    dxpp_b = [ext["microgrid_144slot_5days"][d]["solvers"]["dxpp_official"]["bwd_sec"] * 1000.0 for d in days]

    ax.plot(x, opt_b, marker="o", markerfacecolor="white", markeredgewidth=1.4, lw=1.8, color=COL["optnet"], label="OptNet/qpth (fwd+bwd, hollow)")
    ax.plot(x, ev_sp, marker="s", lw=1.8, color=COL["soft_cap"], label="EV-elim. Soft Schur (bwd)")
    ax.plot(x, ev_hk, marker="^", lw=1.6, ls="--", color=COL["hard_kkt_raw"], label="EV-elim. Hard KKT (bwd)")
    ax.plot(x, dqp_b, marker="D", lw=1.7, ls="-.", color=COL["dqp"], label="dQP ref. impl. (bwd, 5/5 LSQ)")
    ax.plot(x, dxpp_b, marker="*", markersize=8.5, lw=1.9, color=COL["dxpp"], label="dXPP ref. impl. (bwd)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"n={nv}" for nv in n_vals], rotation=12, ha="right")
    ax.set_ylabel("Wall Time per Sample (ms, log scale)")
    ax.set_title("(b) Separate 144-Slot Probe (5 Selected Days)")
    ax.set_ylim(0.55, 28000.0)
    ax.legend(loc="lower right", frameon=True, fontsize=6.2, ncol=1)

    # (c) RTS-GMLC bare unregularised KKT singularity rates (Windows SciPy 1.10.1 vs Linux reference)
    ax = axes[2]
    cats = ["Nom\nOracle\n(4,380 h)", "Nom\nStrat. Test\n(886 h)", "Nom\nChrono Test\n(876 h)",
            "Stress\nOracle\n(4,379 h)", "Stress\nStrat. Test\n(886 h)", "Stress\nChrono Test\n(876 h)"]
    win_vals = [
        rb["stratified_nom_lte1.0_eq1e-4"]["oracle_audit"]["oracle_unreg_kkt_sing_pct"],
        rb["stratified_nom_lte1.0_eq1e-4"]["oracle_sing_test_pct"],
        rb["chrono_nom_lte1.0_eq1e-4"]["oracle_sing_test_pct"],
        rb["stratified_stress_lte0.85_eq1e-6"]["oracle_audit"]["oracle_unreg_kkt_sing_pct"],
        rb["stratified_stress_lte0.85_eq1e-6"]["oracle_sing_test_pct"],
        rb["chrono_stress_lte0.85_eq1e-6"]["oracle_sing_test_pct"],
    ]
    xc = np.arange(len(cats))
    bcol = [COL["hard_pear_norm"]] * 3 + [COL["hard_kkt_raw"]] * 3
    bars = ax.bar(xc, win_vals, width=0.58, color=bcol, alpha=0.86, edgecolor="#222222", lw=0.6,
                  label="Windows SciPy 1.10.1 SuperLU")
    # Mark Linux newer SciPy SuperLU reference on the two full-year oracle bars
    ax.scatter([0, 3], [67.8, 80.6], marker="D", s=44, color="#111111", zorder=6,
               label="Linux SciPy (full-year oracle ref.)")
    for rect, v in zip(bars, win_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax.text(0, 62.0, "67.8%", ha="center", va="top", fontsize=6.6, fontweight="bold", color="white")
    ax.text(3, 75.0, "80.6%", ha="center", va="top", fontsize=6.6, fontweight="bold", color="white")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Hours Flagged Singular by Ref. LU (%)")
    ax.set_title("(c) RTS-GMLC Oracle KKT Factorisation Audit")
    ax.legend(loc="lower right", frameon=True, fontsize=6.7)

    fig.tight_layout()
    save_fig(fig, "fig_segan_diag_and_probe")


# ------------------------------------------------------------------------------
# Fig. 3: RTS-GMLC Stratified 5-Seed Benchmarks & Fallback Reliability
# ------------------------------------------------------------------------------
def make_fig3_rts_stratified(rb: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35))
    order = [
        ("hard_pear_norm", "PEAR-norm"),
        ("hard_pear_raw", "Raw PEAR"),
        ("hard_kkt_raw", "Hard KKT"),
        ("damped_hard_kkt", "Damped KKT"),
        ("sparse_p005_cap099", "Capped Soft"),
        ("sparse_p005_cap099_gated", "Soft+Gated M2"),
        ("dxpp_official", "dXPP"),
        ("dqp_lsq_exact", "dQP"),
    ]
    colors_map = {
        "hard_pear_norm": COL["hard_pear_norm"],
        "hard_pear_raw": COL["hard_pear_raw"],
        "dxpp_official": COL["dxpp"],
        "sparse_p005_cap099_gated": COL["soft_gated"],
        "damped_hard_kkt": COL["damped_hard_kkt"],
        "sparse_p005_cap099": COL["soft_cap"],
        "hard_kkt_raw": COL["hard_kkt_raw"],
        "dqp_lsq_exact": COL["dqp"],
    }

    for ax_i, (sk, title) in enumerate([
        ("stratified_nom_lte1.0_eq1e-4", "(a) Stratified Nominal (5 Seeds, 886 h)"),
        ("stratified_stress_lte0.85_eq1e-6", "(b) Stratified Joint Stress (5 Seeds, 886 h)"),
    ]):
        ax = axes[ax_i]
        ms = rb[sk]["methods"]
        sub_order = order  # Fixed canonical order across all 4 RTS-GMLC panels
        xs = np.arange(len(sub_order))
        means = [ms[k]["test_mean"] for k, _ in sub_order]
        sds = [ms[k]["test_sd"] for k, _ in sub_order]
        cs = [colors_map[k] for k, _ in sub_order]
        bars = ax.bar(xs, means, yerr=sds, capsize=3.0, color=cs, alpha=0.88, edgecolor="#222222", lw=0.6)
        # Overlay individual seeds and place value label cleanly above both whiskers & dots
        for xi, (k, _), rect, m, s in zip(xs, sub_order, bars, means, sds):
            pts = list(ms[k]["test_per_seed"].values()) if isinstance(ms[k]["test_per_seed"], dict) else list(ms[k]["test_per_seed"])
            ax.scatter(np.full(len(pts), xi) + np.linspace(-0.14, 0.14, len(pts)), pts,
                       color="#111111", s=11, alpha=0.72, zorder=5)
            ax.text(rect.get_x() + rect.get_width() / 2, max(m + s, max(pts)) + 14, f"{m:.0f}",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        s1 = rb[sk]["stage1_mse"]["test_mean"]
        ax.axhline(s1, color=COL["stage1"], ls=":", lw=1.1, label=f"Stage-1 MSE ({s1:.0f})")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in sub_order], rotation=28, ha="right", fontsize=7.2)
        ax.set_ylabel("Test Dispatch Regret (USD/h)")
        ymin = 1850 if "stress" in sk else 2250
        ymax = s1 + 85
        ax.set_ylim(ymin, ymax)
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, fontsize=6.9)

    # (c) Backward time vs total fallback rate across nom & stress
    ax = axes[2]
    for sk, mk, edge, s_lbl in [
        ("stratified_nom_lte1.0_eq1e-4", "o", "#222222", "Nom"),
        ("stratified_stress_lte0.85_eq1e-6", "s", "#222222", "Stress"),
    ]:
        ms = rb[sk]["methods"]
        n_steps = rb[sk]["n_train"] * 15
        for k, lbl in order:
            md = ms[k]
            bwd = md["bwd_ms_mean"]
            # Total fallback fraction = damp% + lsq% + 100*lu/steps
            fb_pct = md["damp_fb_pct"] + md["lsq_fb_pct"] + 100.0 * md["dxpp_lu_fb_mean"] / n_steps
            y_off = {"damped_hard_kkt": -1.5, "sparse_p005_cap099": 0.0, "sparse_p005_cap099_gated": 1.5}.get(k, 0.0) if fb_pct == 0.0 else 0.0
            fb_plot = fb_pct + y_off
            ax.scatter(bwd, fb_plot, color=colors_map[k], marker=mk, s=78, edgecolor=edge, lw=0.7, zorder=5)
            # Annotate cleanly once per key cluster with zero overlap
            if sk == "stratified_stress_lte0.85_eq1e-6" and k in ("dqp_lsq_exact", "hard_pear_norm", "dxpp_official", "sparse_p005_cap099"):
                cfg_ann = {
                    "dqp_lsq_exact": ("dQP (76.1% LSQ,\n41.2 ms)", (-14, -2), "right", "center"),
                    "hard_pear_norm": ("Hard Schur\n(27.8–30.2% damp)", (10, 12), "left", "bottom"),
                    "dxpp_official": ("dXPP (1.3% LU,\n4.9 ms)", (24, 18), "left", "bottom"),
                    "sparse_p005_cap099": ("Capped Soft / Damped\n(0.0% fallback rate)", (42, -2), "left", "center"),
                }
                tag, (tx, ty), ha, va = cfg_ann[k]
                ax.annotate(tag, (bwd, fb_plot), xytext=(tx, ty), textcoords="offset points",
                            fontsize=6.5, color="#222222", ha=ha, va=va,
                            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65))
    # Small marker legend for Nom vs Stress
    ax.scatter([], [], marker="o", color="#888888", edgecolor="#222222", s=50, label="Strat. Nom (○)")
    ax.scatter([], [], marker="s", color="#888888", edgecolor="#222222", s=50, label="Strat. Stress (□)")
    ax.set_xscale("log")
    ax.set_xlim(3.0, 58.0)
    ax.set_ylim(-5, 92)
    ax.set_xlabel("Mean Backward-Pass Time (ms/step, log scale)")
    ax.set_ylabel("Fallback Events (% of Training Steps)")
    ax.set_title("(c) Solver Reliability vs. Backward Speed")
    ax.legend(loc="upper left", frameon=True, fontsize=6.9)

    fig.tight_layout()
    save_fig(fig, "fig_segan_rts_stratified")


# ------------------------------------------------------------------------------
# Fig. 4: RTS-GMLC Chronological Oct-Dec OOT Benchmarks & LU Fallback Surge
# ------------------------------------------------------------------------------
def make_fig4_rts_chrono(rb: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.30))
    order = [
        ("hard_pear_norm", "PEAR-norm"),
        ("hard_pear_raw", "Raw PEAR"),
        ("hard_kkt_raw", "Hard KKT"),
        ("damped_hard_kkt", "Damped KKT"),
        ("sparse_p005_cap099", "Capped Soft"),
        ("sparse_p005_cap099_gated", "Soft+Gated M2"),
        ("dxpp_official", "dXPP"),
        ("dqp_lsq_exact", "dQP"),
    ]
    colors_map = {
        "hard_pear_norm": COL["hard_pear_norm"],
        "hard_pear_raw": COL["hard_pear_raw"],
        "dxpp_official": COL["dxpp"],
        "sparse_p005_cap099_gated": COL["soft_gated"],
        "damped_hard_kkt": COL["damped_hard_kkt"],
        "sparse_p005_cap099": COL["soft_cap"],
        "hard_kkt_raw": COL["hard_kkt_raw"],
        "dqp_lsq_exact": COL["dqp"],
    }

    for ax_i, (sk, title, ymin) in enumerate([
        ("chrono_nom_lte1.0_eq1e-4", "(a) Chrono Oct-Dec Nominal (3 Seeds, 876 h)", 2000),
        ("chrono_stress_lte0.85_eq1e-6", "(b) Chrono Oct-Dec Joint Stress (3 Seeds, 876 h)", 1650),
    ]):
        ax = axes[ax_i]
        ms = rb[sk]["methods"]
        sub_order = order  # Fixed canonical order across all 4 RTS-GMLC panels
        xs = np.arange(len(sub_order))
        means = [ms[k]["test_mean"] for k, _ in sub_order]
        sds = [ms[k]["test_sd"] for k, _ in sub_order]
        bars = ax.bar(xs, means, yerr=sds, capsize=3.0, color=[colors_map[k] for k, _ in sub_order],
                      alpha=0.88, edgecolor="#222222", lw=0.6)
        for xi, (k, _), rect, m, s in zip(xs, sub_order, bars, means, sds):
            pts = list(ms[k]["test_per_seed"].values()) if isinstance(ms[k]["test_per_seed"], dict) else list(ms[k]["test_per_seed"])
            ax.scatter(np.full(len(pts), xi) + np.linspace(-0.12, 0.12, len(pts)), pts,
                       color="#111111", s=12, alpha=0.75, zorder=5)
            ax.text(rect.get_x() + rect.get_width() / 2, max(m + s, max(pts)) + 22, f"{m:.0f}",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        s1 = rb[sk]["stage1_mse"]["test_mean"]
        ax.axhline(s1, color=COL["stage1"], ls=":", lw=1.1, label=f"Stage-1 MSE ({s1:.0f})")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in sub_order], rotation=28, ha="right", fontsize=7.2)
        ax.set_ylabel("Test Dispatch Regret (USD/h)")
        ax.set_ylim(ymin, s1 + 140)
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, fontsize=6.9)

    # (c) dXPP Cholesky->LU fallback surge across all 4 RTS-GMLC suites vs Capped Soft (0.0)
    ax = axes[2]
    suites = [
        ("stratified_nom_lte1.0_eq1e-4", "Strat.\nNom"),
        ("chrono_nom_lte1.0_eq1e-4", "Chrono\nNom"),
        ("stratified_stress_lte0.85_eq1e-6", "Strat.\nStress"),
        ("chrono_stress_lte0.85_eq1e-6", "Chrono\nStress"),
    ]
    xs = np.arange(len(suites))
    w = 0.36
    lu_dxpp = [rb[sk]["methods"]["dxpp_official"]["dxpp_lu_fb_mean"] for sk, _ in suites]
    lu_soft = [rb[sk]["methods"]["sparse_p005_cap099"]["dxpp_lu_fb_mean"] for sk, _ in suites]
    b1 = ax.bar(xs - w / 2, lu_dxpp, width=w, color=COL["dxpp"], edgecolor="#222222", lw=0.6,
                label="Official dXPP (Cholesky -> LU)")
    b2 = ax.bar(xs + w / 2, lu_soft, width=w, color=COL["soft_cap"], edgecolor="#222222", lw=0.6,
                label="Capped Soft Schur (all fallbacks = 0)")
    for rect, v in zip(b1, lu_dxpp):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 14, f"{v:.1f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold")
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, 14, "0.0", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=COL["soft_cap"])
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in suites], fontsize=8.0)
    ax.set_ylabel("Mean LU Switches per Run")
    ax.set_ylim(0, 725)
    ax.set_title("(c) LU Switches per Run Across Both Splits")
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig_segan_rts_chrono")


# ------------------------------------------------------------------------------
# Fig. 5: Contrasting M2 Retrieval Effect Across Both Regimes (Positive vs Neutral)
# ------------------------------------------------------------------------------
def make_fig5_m2_contrast(cl_v5: Dict[str, Any], rb: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.25))
    matched_seeds = ("42", "43", "44")

    # (a) TwInSolar v5 chrono_lag: MATCHED SEEDS 42-44 only (mean +/- sample SD + dots)
    ax = axes[0]
    runs_a = cl_v5["runs"]
    items_a = [
        ("hard_kkt_raw", "Hard KKT\n(ref.)", COL["hard_kkt_raw"]),
        ("sparse_gated_tp0.10_tn0.005", "Gated M2\n(p0=0)", COL["soft_gated"]),
        ("sparse_soft_tp0.10_tn0.005", "No M2\n(p0=0)", COL["soft_cap"]),
        ("sparse_random_nb", "Random Nb.\n(p0=0)", COL["random_nb"]),
        ("sparse_fixed_eta", "Fixed-eta\n(p0=0)", COL["fixed_eta"]),
    ]
    x = np.arange(len(items_a))
    pts_a = [[runs_a[k][s]["test"]["regret_mean"] for s in matched_seeds] for k, _, _ in items_a]
    means_a = [float(np.mean(p)) for p in pts_a]
    sds_a = [float(np.std(p, ddof=1)) for p in pts_a]
    ax.axhline(means_a[2], color=COL["soft_cap"], ls=":", lw=1.0, alpha=0.65, label="No M2 mean")
    for xi, (k, _, c), pts, m, s in zip(x, items_a, pts_a, means_a, sds_a):
        ax.errorbar(xi, m, yerr=s, fmt="D", markersize=7.5, color=c, ecolor=c,
                    elinewidth=1.8, capsize=4.5, markeredgecolor="#222222", markeredgewidth=0.7, zorder=5)
        ax.scatter(np.full(3, xi) + np.array([-0.13, 0.0, 0.13]), pts,
                   color="#111111", s=16, alpha=0.72, zorder=6)
        ax.text(xi, m + s + 6.5, f"{m:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in items_a], fontsize=7.8)
    ax.set_ylabel("2022 Mean Regret (EUR-eq./day)")
    ax.set_ylim(140, 368)
    ax.set_title("(a) TwInSolar Previous-Day Weather (Seeds 42–44)")
    ax.text(0.03, 0.96, "Matched 3 seeds (42–44); soft base: p0=0, uncap.\nGated vs. Fixed-eta: -81.7 (hM=0.0068)\nGated vs. Random Nb.: -23.8 (hM=0.0068)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.26", fc="#f4f8f7", ec=COL["soft_gated"], lw=0.7))

    # (b) RTS-GMLC stratified_stress: MATCHED SEEDS 42-44 only (mean +/- sample SD + dots)
    ax = axes[1]
    ms = rb["stratified_stress_lte0.85_eq1e-6"]["methods"]
    items_b = [
        ("hard_kkt_raw", "Hard KKT\n(ref.)", COL["hard_kkt_raw"]),
        ("sparse_p005_cap099_gated", "Gated M2\n(cap 0.99)", COL["soft_gated"]),
        ("sparse_p005_cap099", "No M2\n(cap 0.99)", COL["soft_cap"]),
        ("sparse_p005_cap099_random_nb", "Random Nb.\n(cap 0.99)", COL["random_nb"]),
        ("sparse_p005_cap099_fixed_eta", "Fixed-eta\n(cap 0.99)", COL["fixed_eta"]),
    ]
    xb = np.arange(len(items_b))
    pts_b = [[ms[k]["test_per_seed"][s] for s in matched_seeds] for k, _, _ in items_b]
    means_b = [float(np.mean(p)) for p in pts_b]
    sds_b = [float(np.std(p, ddof=1)) for p in pts_b]
    ax.axhline(means_b[2], color=COL["soft_cap"], ls=":", lw=1.0, alpha=0.65, label="No M2 mean")
    for xi, (k, _, c), pts, m, s in zip(xb, items_b, pts_b, means_b, sds_b):
        ax.errorbar(xi, m, yerr=s, fmt="D", markersize=7.5, color=c, ecolor=c,
                    elinewidth=1.8, capsize=4.5, markeredgecolor="#222222", markeredgewidth=0.7, zorder=5)
        ax.scatter(np.full(3, xi) + np.array([-0.13, 0.0, 0.13]), pts,
                   color="#111111", s=16, alpha=0.72, zorder=6)
        ax.text(xi, max(max(pts), m + s) + 7.5, f"{m:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in items_b], fontsize=7.8)
    ax.set_ylabel("Test Mean Regret (USD/h)")
    ax.set_ylim(1960, 2265)
    ax.set_title("(b) RTS-GMLC Stratified Stress Test (Seeds 42–44)")
    ax.text(0.03, 0.96, "Matched 3 seeds (42–44); soft base: p0=0.05, cap=0.99\nNo M2 2044.8 | Gated 2066.8 | Random 2043.6\n(Full 5-seed means reported in Tables 3 & 6)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.26", fc="#f6f6f6", ec="#999999", lw=0.7))

    fig.tight_layout()
    save_fig(fig, "fig_segan_m2_contrast")


# ------------------------------------------------------------------------------
# Fig. 6: TwInSolar v5 Multi-Protocol Benchmarks & 2x2 (p0 x tau_neg) Factorial
# ------------------------------------------------------------------------------
def make_fig6_twinsolar_v5(cl: Dict[str, Any], ob: Dict[str, Any], st: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35))

    # (a) chrono_lag full benchmark
    ax = axes[0]
    fs = cl["family_summaries"]
    order_a = [
        ("hard_kkt_raw", "Hard KKT (n=5)", COL["hard_kkt_raw"]),
        ("sparse_gated_tp0.10_tn0.005", "Gated M2 (n=5)", COL["soft_gated"]),
        ("soft_p0.05_tn0.005", "Soft p0=.05/.005 (3)", COL["soft_p005"]),
        ("dense_soft_tp0.10_tn0.05_p0.05", "Dense p0=.05/.05 (3)", COL["dense"]),
        ("hard_pear_raw", "Raw PEAR (n=3)", COL["hard_pear_raw"]),
        ("soft_p0.00_tn0.05", "Soft p0=0/.05 (3)", "#b873e6"),
        ("sparse_soft_tp0.10_tn0.005", "Soft p0=0/.005 (5)", COL["soft_cap"]),
        ("hard_pear_norm", "PEAR-norm (n=5)", COL["hard_pear_norm"]),
        ("damped_hard_kkt_g0.001", "Damped KKT (n=5)", COL["damped_hard_kkt"]),
    ]
    xa = np.arange(len(order_a))
    ma = [fs[k]["test_regret_mean"]["mean"] for k, _, _ in order_a]
    sa = [fs[k]["test_regret_mean"]["sd"] for k, _, _ in order_a]
    bars = ax.bar(xa, ma, yerr=sa, capsize=2.8, color=[c for _, _, c in order_a],
                  alpha=0.88, edgecolor="#222222", lw=0.55)
    for rect, m, s in zip(bars, ma, sa):
        ax.text(rect.get_x() + rect.get_width() / 2, m + s + 4, f"{m:.1f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.text(0.03, 0.96, "Stage-1 & MSE(+15ep):\n492.9 +/- 85.9 EUR-eq./d",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f5f5f5", ec="#aaaaaa"))
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl, _ in order_a], rotation=29, ha="right", fontsize=6.8)
    ax.set_ylabel("2022 Full-Year Regret (EUR-eq./day)")
    ax.set_ylim(0, 355)
    ax.set_title("(a) TwInSolar Previous-Day Weather (365 d)")

    # (b) chrono_obs vs stratified
    ax = axes[1]
    core4 = [
        ("hard_kkt_raw", "Hard KKT"),
        ("hard_pear_norm", "PEAR-norm"),
        ("sparse_soft_tp0.10_tn0.005", "Soft\n(p0=0)"),
        ("damped_hard_kkt_g0.001", "Damped\nKKT"),
    ]
    xb = np.arange(len(core4))
    w = 0.36
    m_ob = [ob["family_summaries"][k]["test_regret_mean"]["mean"] for k, _ in core4]
    s_ob = [ob["family_summaries"][k]["test_regret_mean"]["sd"] for k, _ in core4]
    m_st = [st["family_summaries"][k]["test_regret_mean"]["mean"] for k, _ in core4]
    s_st = [st["family_summaries"][k]["test_regret_mean"]["sd"] for k, _ in core4]
    b1 = ax.bar(xb - w / 2, m_ob, yerr=s_ob, width=w, capsize=3, color="#3182bd",
                alpha=0.88, edgecolor="#222222", lw=0.6, label="Observed Weather (365 d, n=3)")
    b2 = ax.bar(xb + w / 2, m_st, yerr=s_st, width=w, capsize=3, color="#31a354",
                alpha=0.78, hatch="//", edgecolor="#222222", lw=0.6, label="Stratified Split (142 d, n=3)")
    for rect, m, s in zip(b1, m_ob, s_ob):
        ax.text(rect.get_x() + rect.get_width() / 2, m + s + 3.5, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0)
    for rect, m, s in zip(b2, m_st, s_st):
        ax.text(rect.get_x() + rect.get_width() / 2, m + s + 3.5, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in core4], fontsize=7.8)
    ax.set_ylabel("Test Mean Regret (EUR-eq./day)")
    ax.set_ylim(0, 315)
    ax.set_title("(b) Observed Weather (365 d) & Stratified (142 d)")
    ax.legend(loc="upper left", frameon=True, fontsize=6.9)

    # (c) 2x2 factorial heatmap (p0 x tau_neg, seeds 42-44, tau_pos=0.10, no M2)
    ax = axes[2]
    cells = cl["factorial_2x2_p0_x_tau_neg"]["cells"]
    mat_mean = np.array([
        [cells["p0.00_tn0.005"]["regret_mean"], cells["p0.00_tn0.050"]["regret_mean"]],
        [cells["p0.05_tn0.005"]["regret_mean"], cells["p0.05_tn0.050"]["regret_mean"]],
    ])
    mat_sd = np.array([
        [cells["p0.00_tn0.005"]["regret_sd"], cells["p0.00_tn0.050"]["regret_sd"]],
        [cells["p0.05_tn0.005"]["regret_sd"], cells["p0.05_tn0.050"]["regret_sd"]],
    ])
    mat_brier = np.array([
        [cells["p0.00_tn0.005"]["pilot_brier_vs_pear"], cells["p0.00_tn0.050"]["pilot_brier_vs_pear"]],
        [cells["p0.05_tn0.005"]["pilot_brier_vs_pear"], cells["p0.05_tn0.050"]["pilot_brier_vs_pear"]],
    ])
    mat_wall = np.array([
        [cells["p0.00_tn0.005"]["train_wall_min_mean"], cells["p0.00_tn0.050"]["train_wall_min_mean"]],
        [cells["p0.05_tn0.005"]["train_wall_min_mean"], cells["p0.05_tn0.050"]["train_wall_min_mean"]],
    ])
    im = ax.imshow(mat_mean, cmap="YlGnBu_r", vmin=190.0, vmax=212.0, aspect="auto")
    for r in range(2):
        for c in range(2):
            txt_col = "white" if mat_mean[r, c] < 198.0 else "#111111"
            ax.text(c, r,
                    f"{mat_mean[r,c]:.1f} +/- {mat_sd[r,c]:.1f}\n"
                    f"Brier {mat_brier[r,c]:.4f}\n"
                    f"Wall {mat_wall[r,c]:.1f} min",
                    ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$\tau_- = 0.005$", r"$\tau_- = 0.050$"], fontsize=8.4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r"$p_0 = 0.00$", r"$p_0 = 0.05$"], fontsize=8.4)
    ax.set_xlabel(r"Inactive-Side Temperature $\tau_-$")
    ax.set_ylabel(r"Weak-Activity Prior $p_0$")
    ax.set_title(r"(c) $2\times 2$ Soft-Margin Factorial (Seeds 42–44, $\tau_+{=}0.10$)")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Regret (EUR-eq./day)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig_segan_twinsolar_v5")


# ------------------------------------------------------------------------------
# Fig. 7: EV Continuous-Window Audit, Serial Runtime Breakdown & Timestamp Shift
# ------------------------------------------------------------------------------
def make_fig7_physics_timing(phys_v4: Dict[str, Any], ts_sens: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.25))

    # (a) EV 10952 continuous-timestamp audit (2022-12-26, seed 42 recourse; QP verified identical to v5)
    ax = axes[0]
    tr = phys_v4["trajectory_2022_12_26_ev10952"]
    t_h = np.arange(144) / 6.0
    cap = np.asarray(tr["slot_exact_cap_kw"])
    a_h, d_h = float(tr["arr_h"]), float(tr["dep_h"])
    ax.axvspan(a_h, d_h, color="#e0f3db", alpha=0.55, label=f"Connected [{a_h:.2f} h, {d_h:.2f} h)")
    ax.step(t_h, cap, where="post", color="#111111", lw=1.8, ls="--",
            label=r"Exact cap $\bar{p}_e^{\max}\ell_{e,t}/\Delta t$")
    ax.step(t_h, tr["oracle"]["ev10952_kw"], where="post", color=COL["oracle"], lw=1.5, ls=":", label="Oracle")
    ax.step(t_h, tr["hard_kkt_raw"]["ev10952_kw"], where="post", color=COL["hard_kkt_raw"], lw=1.5, ls="-.", label="Hard KKT (s42)")
    ax.step(t_h, tr["sparse_soft_tp0.10_tn0.005"]["ev10952_kw"], where="post",
            color=COL["soft_cap"], lw=1.9, label="Soft Schur (s42)")
    ax.set_xlim(max(0.0, a_h - 1.0), min(24.0, d_h + 1.0))
    ax.set_ylim(-0.3, float(tr["p_max_kw"]) * 1.62)
    ax.set_xlabel("Local Time on 26 Dec 2022 (h, UTC+4)")
    ax.set_ylabel("EV 10952 AC Power (kW)")
    ax.set_title("(a) EV 10952 Schedule (26 Dec 2022; archived run)")
    ax.legend(loc="upper left", frameon=True, fontsize=6.5)

    ax_in = ax.inset_axes([0.58, 0.58, 0.39, 0.37])
    ax_in.plot(t_h, tr["oracle"]["fleet_kw"], color=COL["oracle"], lw=1.1, ls=":")
    ax_in.plot(t_h, tr["sparse_soft_tp0.10_tn0.005"]["fleet_kw"], color=COL["soft_cap"], lw=1.2)
    ax_in.set_title("Fleet Total (kW)", fontsize=6.8)
    ax_in.tick_params(labelsize=6.1)
    ax_in.set_xlim(4, 22)

    # (b) Stacked single-process 15-epoch runtime breakdown (serial_timing_v5, seed 42)
    ax = axes[1]
    st_specs = [
        ("damped_hard_kkt_g0.001_s42", "Damped\nKKT"),
        ("hard_kkt_raw_s42", "Hard\nKKT"),
        ("hard_pear_norm_s42", "PEAR-\nnorm"),
        ("sparse_soft_tp0.10_tn0.005_s42", "Soft\n(p0=0)"),
        ("sparse_gated_tp0.10_tn0.005_s42", "Gated\nM2"),
        ("dense_soft_tp0.10_tn0.05_p0.05_s42", "Dense\nSoft"),
    ]
    g_qp, la_b, pt_s, val_s, wm_s = [], [], [], [], []
    for folder, _ in st_specs:
        d = json.loads((V5 / "serial_timing_v5" / folder / "summary.json").read_text())
        tb = d["timing_breakdown"]
        g_qp.append((tb["gurobi_pred_sec"] + tb["gurobi_recourse_sec"]) / 60.0)
        la_b.append(tb["linalg_backward_sec"] / 60.0)
        pt_s.append(tb["pytorch_step_sec"] / 60.0)
        val_s.append(tb["val_eval_sec"] / 60.0)
        wm_s.append(tb["warm_cache_sec"] / 60.0)
    xb = np.arange(len(st_specs))
    bot = np.zeros(len(st_specs))
    for lbl, arr, c in [
        ("Gurobi QPs (pred+rec.)", g_qp, "#3182bd"),
        ("Linear algebra bwd", la_b, "#e6550d"),
        ("PyTorch step", pt_s, "#31a354"),
        ("Val eval + overhead", val_s, "#969696"),
        ("Cold-start M2 cache", wm_s, "#756bb1"),
    ]:
        arr_np = np.array(arr)
        ax.bar(xb, arr_np, bottom=bot, width=0.56, color=c, edgecolor="#222222", lw=0.45, label=lbl)
        bot += arr_np
    for xi, (folder, _) in enumerate(st_specs):
        tot = json.loads((V5 / "serial_timing_v5" / folder / "summary.json").read_text())["timing_breakdown"]["total_wall_min"]
        ax.text(xi, max(bot[xi], tot) + 0.5, f"{tot:.1f}m", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in st_specs], fontsize=7.4)
    ax.set_ylim(0, 36.5)
    ax.set_ylabel("15-Epoch Single-Process Wall Time (min)")
    ax.set_title("(b) TwInSolar Serial Runtime Breakdown (s42)")
    ax.legend(loc="upper left", frameon=True, fontsize=6.4)

    # (c) Timestamp convention sensitivity & exact deficit lower bound
    ax = axes[2]
    dlb = ts_sens["deficit_lower_bound_check"]
    cats_c = ["2021-2022\nStart Label", "2021-2022\nEnd-Shifted", "2022 Common\nStart Label", "2022 Common\nEnd-Shifted"]
    vals_c = [
        dlb["total_730d_start_kwh"],
        dlb["total_730d_tariff_shifted_kwh"],
        dlb["total_2022_52559_common_start_kwh"],
        dlb["total_2022_52559_common_tariff_shifted_kwh"],
    ]
    xc = np.arange(len(cats_c))
    bc = ax.bar(xc, vals_c, width=0.52, color=["#1f77b4", "#aec7e8", "#2ca02c", "#98df8a"],
                edgecolor="#222222", lw=0.6)
    for rect, v in zip(bc, vals_c):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 4.5, f"{v:.2f}\nkWh", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.annotate("+0.99 kWh\n(3 x 08:00 slots)", xy=(3, vals_c[3]), xytext=(2.45, 165),
                ha="center", fontsize=6.9, color="#222222",
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9))
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=7.4)
    ax.set_ylim(0, 275)
    ax.set_ylabel("Physical Deficit Lower Bound (kWh)")
    ax.set_title("(c) Deficit Lower Bound (52,559 Common Intervals)")
    ax.text(0.97, 0.96, "VOLL = 10,000 EUR/kWh\nNormal 703 d max: 7.7e-13 kWh",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f5f5f5", ec="#aaaaaa"))

    fig.tight_layout()
    save_fig(fig, "fig_segan_physics_timing")


def main() -> None:
    pilot = json.loads((V5 / "pilot_a_v5.json").read_text())
    ext = json.loads((V5 / "external_diffqp_probe_v5.json").read_text())
    rb = json.loads((RB / "route_b_final_v1_summary.json").read_text())
    cl = json.loads((V5 / "eval_chrono_lag_v5.json").read_text())
    ob = json.loads((V5 / "eval_chrono_obs_v5.json").read_text())
    st = json.loads((V5 / "eval_stratified_v5.json").read_text())
    phys_v4 = json.loads((V4 / "physical_breakdown_v4.json").read_text())
    ts_sens = json.loads((V5 / "timestamp_alignment_sensitivity_v5.json").read_text())

    make_fig2_diag_and_probe(pilot, ext, rb)
    make_fig3_rts_stratified(rb)
    make_fig4_rts_chrono(rb)
    make_fig5_m2_contrast(cl, rb)
    make_fig6_twinsolar_v5(cl, ob, st)
    make_fig7_physics_timing(phys_v4, ts_sens)


if __name__ == "__main__":
    main()
