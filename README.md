# Reduced Schur Differentiation for Decision-Focused Transmission Dispatch and Microgrid Scheduling

Public data, split manifests, per-seed outcome matrices, SHA-256 inventories, and reproduction code accompanying the manuscript:

> **Reduced Schur Differentiation for Decision-Focused Transmission Dispatch and Microgrid Scheduling**  
> Chang Wang, Zhiran Guan, and Xinyue Kong\*  
> School of Business & Research Center for Smart Business and Data Science, Nanjing University, Nanjing, Jiangsu, China  
> \*Corresponding author: `602025020068@smail.nju.edu.cn`

---

## Repository Structure

```text
reduced-schur-dfl-dispatch/
├── data_v3/                  # Processed TwInSolar microgrid time series, parquet table, synthetic EV calendar, metadata
├── manifests/                # Explicit split manifests & SHA-256 inventories
│   ├── rts_gmlc_4380_hours.csv       # All 4,380 sampled RTS-GMLC hours (stratified & chronological splits)
│   ├── rts_gmlc_splits.json          # RTS-GMLC commit hash & split summary
│   ├── twinsolar_729_target_days.csv # All 729 TwInSolar target operating days (2021-01-02 to 2022-12-31)
│   ├── twinsolar_splits.json         # TwInSolar split summary (causal lag, observed weather, monthly-stratified)
│   └── sha256_inventory.json         # Machine-readable SHA-256 & byte-size manifest
├── results/
│   ├── route_b_final_v1/     # RTS-GMLC 73-bus N-1 SC-DC-OPF (16 Stage-1 + 134 DFL runs: summaries, per-hour test vectors, dQP/dXPP parity)
│   ├── stage2_v5/            # TwInSolar 144-slot microgrid (eval JSONs, daily seed matrices, serial timing, unit tests T1-T6, external solver probes, timestamp shift)
│   ├── pilot_v2/             # Cost-QP portfolio benchmark (Supplementary Section S.5)
│   └── round6_local_audit/   # Non-retrained Linux Gurobi 13.0.2 audits (QR nullspace, 80->60 dedup, unmonitored outages, cell-wise pairing, 18-checkpoint replay)
├── src/
│   ├── route_b/              # RTS-GMLC QP engine, reduced Schur & baseline differentiation, training, evaluation, parity checks
│   ├── stage2/               # TwInSolar preprocessing, de-redundant microgrid QP, EV-slot elimination, training, evaluation, audits
│   └── pilot/                # Core P_A-metric margin/consensus routines & Cost-QP portfolio verification
├── scripts/                  # Standalone audit, cell-wise pairing, checkpoint replay, and figure-reproduction scripts
├── configs/model_v4.yaml     # Locked microgrid model and QP configuration
├── SHA256SUMS.txt            # Standard sha256sum verification file for data_v3/, manifests/, and results/
└── LICENSE                   # MIT License (code) and upstream dataset attribution
```

---

## Upstream Open Datasets

1. **TwInSolar Campus Microgrid Dataset (University of La Réunion / Laboratoire PIMENT)**:  
   Original demand, meteorological, and calibrated PV series are publicly available at <https://github.com/Laboratoire-PIMENT/TwInSolar_consolidated_data>. Processed tables and synthetic exogenous EV reservation calendars (`ev_calendar_v3.csv`) are provided in `data_v3/`.
2. **IEEE/NREL RTS-GMLC 73-Bus Reliability Test System**:  
   Network tables and 2020 hourly time series are publicly distributed at <https://github.com/GridMod/RTS-GMLC> (pinned commit `3ece0d3725c844056132393ee252b3083dd4eab4`). The exact `4,380` retained hours and split assignments are documented in `manifests/rts_gmlc_4380_hours.csv`.

---

## Verification & Reproduction Notes

- **Verify file integrity**:
  ```bash
  sha256sum -c SHA256SUMS.txt
  ```
- **Re-aggregate RTS-GMLC paired statistics (no Gurobi required for aggregation)**:
  ```bash
  python src/route_b/eval_route_b_final_v1.py
  ```
- **Re-generate manuscript figures from archived results**:
  ```bash
  python scripts/build_figures.py
  ```
- **Solving the underlying quadratic programmes** (re-training or running the local Gurobi audits under `scripts/`) requires Python 3.10+, PyTorch, NumPy, SciPy, Pandas, and a valid **Gurobi** licence (`gurobipy`), plus cloning the upstream `RTS-GMLC` repository at the pinned commit above into `route_b_probe/RTS-GMLC`. Trained `.pt` weight checkpoints are excluded from this repository to keep the archive lightweight and are available from the corresponding author upon reasonable request.
