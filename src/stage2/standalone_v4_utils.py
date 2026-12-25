# -*- coding: utf-8 -*-
"""
100% Self-Contained v4 Standalone Pipeline & Neural Forecasting Utilities.

ZERO runtime dependency on 26_op-fc (no sys.path injection, no config reads from 26_op-fc).
Bit-for-bit compatible with all v4 Stage-1 and Stage-2 checkpoints (strict=True state_dict load).

Provides:
  - verify_zero_opfc_imports()
  - set_seed, Standardizer, LSTMEncHead, denorm_targets, masked_mse_stdspace,
    to_BTF, to_BTF_or_none, enforce_nonneg, xi_vec_from_Tx2
  - SplitBundle, build_splits (chronological & monthly_stratified 70/10/20)
  - StandaloneNextDayDataset, CausalCalendarSubset
  - load_v4_model_cfg, load_v4_timeseries_and_ev, load_v4_prepared
  - build_pipeline_v4 (protocol in {"chrono", "stratified"}, causal_lag_weather)
  - extract_unified_day_embeddings_v4, retrieve_topk_from_embs_v4, build_unified_neighbor_bank_v4
  - forward_model_sample_v4 (returns day0, xi_hat, mse_net, Y_raw, yhat_dn, yhat_real)
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import linalg
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
T_STEPS = 144
H_HOURS = 24
DT_H = 10.0 / 60.0

WEATHER_COLS_V4 = ["GHI", "DHI", "BNI", "DBT", "RH", "Ws10", "Patmo", "CLOUD_COVER_IDX"]
ALL_TARGET_DAY_WEATHER_COLS = [
    "GHI", "DHI", "BNI", "DBT", "RH", "Ws10", "Wd10", "Patmo", "Rainfall", "ABS_HUMID", "CLOUD_COVER_IDX",
]
LEGITIMATE_KF_COLS_V4 = set(ALL_TARGET_DAY_WEATHER_COLS) | {
    "hour", "minute", "dow", "month", "is_weekend", "sin_time", "cos_time", "is_holiday",
    "L_TOTAL_prevday", "PV_TOTAL_prevday",
}

P_G_MAX_V4_DEFAULT = 241.84336058756213
P_B_MAX_V4_DEFAULT = 25.0

_SOUTH_HEMI_SEASON = {
    12: "DJF (Summer)", 1: "DJF (Summer)", 2: "DJF (Summer)",
    3: "MAM (Autumn)", 4: "MAM (Autumn)", 5: "MAM (Autumn)",
    6: "JJA (Winter)", 7: "JJA (Winter)", 8: "JJA (Winter)",
    9: "SON (Spring)", 10: "SON (Spring)", 11: "SON (Spring)",
}


def verify_zero_opfc_imports() -> Dict[str, Any]:
    """Verify strictly zero 26_op-fc source/config entries in sys.path or loaded sys.modules (ignoring third-party site-packages)."""
    def _is_opfc_code(p: str) -> bool:
        s = str(p).replace("\\", "/")
        return ("26_op-fc" in s) and ("site-packages" not in s) and ("/.venv/" not in s)

    bad_paths = [p for p in sys.path if _is_opfc_code(p)]
    bad_mods = []
    for mname, mod in list(sys.modules.items()):
        mf = getattr(mod, "__file__", None)
        if mf and _is_opfc_code(mf):
            bad_mods.append(f"{mname}:{mf}")
    passed = (len(bad_paths) == 0) and (len(bad_mods) == 0)
    return {
        "zero_opfc_import_passed": bool(passed),
        "bad_sys_paths": bad_paths,
        "bad_modules": bad_mods,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


# ==============================================================================
# Standalone Config, Standardizer, and Forecasting Model (Bit-Exact with v4)
# ==============================================================================

@dataclass
class ForecastCfgV4:
    history_days: int = 1
    lstm_hidden: int = 256
    lstm_layers: int = 2
    lstm_dropout: float = 0.2
    nonneg_enable: bool = True
    nonneg_method: str = "softplus"
    nonneg_beta: float = 5.0
    nonneg_eps: float = 1e-6


class Standardizer:
    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        if x.ndim == 3:
            self.mean_ = np.nanmean(x, axis=(0, 1), keepdims=True)
            self.std_ = np.nanstd(x, axis=(0, 1), keepdims=True) + 1e-8
        elif x.ndim == 2:
            self.mean_ = np.nanmean(x, axis=0, keepdims=True)
            self.std_ = np.nanstd(x, axis=0, keepdims=True) + 1e-8
        else:
            raise ValueError("Standardizer.fit: x must be 2D/3D")
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer not fitted")
        return (x - self.mean_) / self.std_


def denorm_targets(y_std: torch.Tensor, scalers: Dict[str, Standardizer]) -> torch.Tensor:
    y_mu = torch.tensor(scalers["y"].mean_.squeeze(0), dtype=torch.float32, device=y_std.device)
    y_sd = torch.tensor(scalers["y"].std_.squeeze(0), dtype=torch.float32, device=y_std.device)
    return y_std * y_sd + y_mu


def _squeeze_all_ones(x: torch.Tensor) -> torch.Tensor:
    if x is None:
        return x
    while x.dim() > 3 and (x.size(-1) == 1 or x.size(1) == 1):
        if x.size(-1) == 1:
            x = x.squeeze(-1)
        elif x.size(1) == 1:
            x = x.squeeze(1)
        else:
            break
    return x


def to_BTF(x: torch.Tensor, horizon: int) -> torch.Tensor:
    x = _squeeze_all_ones(x)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    elif x.dim() > 3:
        x = x.squeeze()
        if x.dim() == 2:
            x = x.unsqueeze(0)
    if x.dim() == 3 and x.size(1) != horizon and x.size(2) == horizon:
        x = x.permute(0, 2, 1)
    return x


def to_BTF_or_none(x: Optional[torch.Tensor], horizon: int) -> Optional[torch.Tensor]:
    if x is None or (isinstance(x, torch.Tensor) and x.numel() == 0):
        return None
    return to_BTF(x, horizon)


def masked_mse_stdspace(yhat: torch.Tensor, Y: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    if vm.dtype != torch.bool:
        vm = vm > 0.5
    err = (yhat - Y) ** 2
    err = torch.where(vm[:, :, None], err, torch.zeros(1, dtype=Y.dtype, device=Y.device))
    denom = torch.clamp(vm.float().sum() * float(Y.size(2)), min=1.0)
    return err.sum() / denom


def enforce_nonneg(y: torch.Tensor, method: str = "softplus", beta: float = 5.0, eps: float = 1e-6) -> torch.Tensor:
    if method == "clamp":
        return torch.clamp(y, min=0.0)
    if method == "relu":
        return F.relu(y) + eps
    return F.softplus(y, beta=beta) + eps


def xi_vec_from_Tx2(y_T2: torch.Tensor) -> torch.Tensor:
    if y_T2.dim() == 2:
        return torch.cat([y_T2[:, 0], y_T2[:, 1]], dim=0)
    if y_T2.dim() == 3:
        return torch.cat([y_T2[:, :, 0], y_T2[:, :, 1]], dim=1)
    raise ValueError("expects (T,2) or (B,T,2)")


class LSTMEncHead(nn.Module):
    """Exact standalone copy of LSTMEncHead matching existing v4 checkpoint parameter names."""
    def __init__(
        self,
        in_hist: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        fut_flat_dim: int,
        horizon: int,
        out_dim: int,
        head_hidden: Tuple[int, ...] = (512, 256),
    ):
        super().__init__()
        self.use_hist = in_hist > 0
        self.horizon = int(horizon)
        self.out_dim = int(out_dim)

        if self.use_hist:
            self.lstm = nn.LSTM(
                input_size=in_hist,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=(dropout if num_layers > 1 else 0.0),
            )
            last_dim = hidden_size
        else:
            self.lstm = None
            last_dim = 0

        in_head = last_dim + int(fut_flat_dim)
        layers: List[nn.Module] = []
        prev = in_head
        for h in head_hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, self.horizon * self.out_dim)]
        self.head = nn.Sequential(*layers)

    def forward(self, x_hist: Optional[torch.Tensor], x_fut: torch.Tensor) -> torch.Tensor:
        if x_fut.dim() == 3 and x_fut.size(1) != self.horizon and x_fut.size(2) == self.horizon:
            x_fut = x_fut.permute(0, 2, 1)
        B, Tn, F_dim = x_fut.shape
        if Tn != self.horizon:
            raise ValueError(f"x_fut time dim={Tn}, expected horizon={self.horizon}")
        fut_flat = x_fut.reshape(B, Tn * F_dim)
        if self.use_hist and x_hist is not None and x_hist.numel() > 0:
            h, _ = self.lstm(x_hist)
            z = torch.cat([h[:, -1, :], fut_flat], dim=1)
        else:
            z = fut_flat
        return self.head(z).view(B, self.horizon, self.out_dim)


# ==============================================================================
# Standalone Dataset & Monthly-Stratified Splitting
# ==============================================================================

@dataclass
class SplitBundleV4:
    train_days: List[date]
    val_days: List[date]
    test_days: List[date]
    season_of_day: Dict[date, str] = field(default_factory=dict)
    strategy: str = "monthly_stratified"


def build_monthly_stratified_splits_v4(
    full_df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    order: str = "chronological_within_month",
    seed: int = 42,
) -> SplitBundleV4:
    all_days = sorted({pd.Timestamp(ts).date() for ts in full_df.index})
    rng = np.random.default_rng(seed)
    by_month: Dict[Tuple[int, int], List[date]] = {}
    for d in all_days:
        by_month.setdefault((d.year, d.month), []).append(d)

    train_days: List[date] = []
    val_days: List[date] = []
    test_days: List[date] = []
    for ym in sorted(by_month):
        days = sorted(by_month[ym])
        if order == "random_within_month":
            idx = np.arange(len(days))
            rng.shuffle(idx)
            days = [days[i] for i in idx]
        n = len(days)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        if n_tr + n_va > n:
            n_va = max(0, n - n_tr)
        train_days.extend(days[:n_tr])
        val_days.extend(days[n_tr:n_tr + n_va])
        test_days.extend(days[n_tr + n_va:])

    train_days.sort(); val_days.sort(); test_days.sort()
    return SplitBundleV4(
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        season_of_day={d: _SOUTH_HEMI_SEASON[d.month] for d in all_days},
        strategy="monthly_stratified",
    )


class StandaloneNextDayDatasetV4(Dataset):
    """Exact standalone next-day dataset matching End2EndNextDayDataset sample layout."""
    def __init__(
        self,
        df: pd.DataFrame,
        kf_cols: List[str],
        target_cols: List[str],
        history_days: int,
        history_cols: List[str],
        scalers: Dict[str, Standardizer],
        require_full_day: bool = True,
        weather_cols: Optional[List[str]] = None,
    ):
        self.df = df.sort_index().copy()
        self.kf_cols = [c for c in kf_cols if c in self.df.columns]
        self.target_cols = [c for c in target_cols if c in self.df.columns]
        self.weather_cols = weather_cols or []
        self.history_days = int(max(0, history_days))
        self.history_cols = history_cols if history_cols else self.target_cols
        self.require_full_day = bool(require_full_day)
        self.scalers = scalers
        self.samples: List[Tuple[Any, ...]] = []
        self._build_samples()

    def _build_samples(self) -> None:
        tz = self.df.index.tz
        days = [pd.Timestamp(d, tz=tz) for d in sorted({ts.date() for ts in self.df.index})]

        def _slice(day0: pd.Timestamp) -> pd.DataFrame:
            return self.df[(self.df.index >= day0) & (self.df.index < day0 + pd.Timedelta(days=1))].sort_index()

        w_valid = [c for c in self.weather_cols if c in self.df.columns]
        for i in range(len(days) - 1):
            D, D1 = days[i], days[i + 1]
            g_fut = _slice(D1)
            if (self.require_full_day and len(g_fut) != T_STEPS) or len(g_fut) < T_STEPS:
                continue

            Xf = np.nan_to_num(g_fut[self.kf_cols].to_numpy(np.float32)[:T_STEPS], nan=0.0, posinf=0.0, neginf=0.0)
            Y = np.nan_to_num(g_fut[self.target_cols].to_numpy(np.float32)[:T_STEPS], nan=0.0, posinf=0.0, neginf=0.0)
            Y_raw = Y.copy()

            Xh = np.zeros((0,), dtype=np.float32)
            if self.history_days > 0:
                hist_dfs = []
                for h in range(self.history_days, 0, -1):
                    Dh = D - pd.Timedelta(days=h - 1)
                    gh = _slice(Dh)
                    if len(gh) >= T_STEPS:
                        hist_dfs.append(gh[self.history_cols].to_numpy(np.float32)[:T_STEPS])
                if hist_dfs:
                    Xh = np.nan_to_num(np.concatenate(hist_dfs, axis=0), nan=0.0, posinf=0.0, neginf=0.0)

            weather = (
                np.nan_to_num(g_fut[w_valid].to_numpy(np.float32)[:T_STEPS], nan=0.0, posinf=0.0, neginf=0.0)
                if w_valid else np.zeros((T_STEPS, 1), dtype=np.float32)
            )
            date_feat = np.array([D1.month / 12.0, D1.dayofweek / 6.0], dtype=np.float32)
            dec_feat = np.zeros(12, dtype=np.float32)
            vm = np.ones(T_STEPS, dtype=np.float32)
            self.samples.append((str(D1.date()), Xh, Xf, Y, vm, Y_raw, weather, date_feat, dec_feat))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        day_str, Xh, Xf, Y, vm, Y_raw, weather, date_feat, dec_feat = self.samples[idx]
        Xf_s = self.scalers["x_fut"].transform(Xf) if self.scalers["x_fut"].mean_ is not None else Xf
        Y_s = self.scalers["y"].transform(Y) if self.scalers["y"].mean_ is not None else Y
        Xh_s = self.scalers["x_hist"].transform(Xh) if (Xh.size > 0 and self.scalers["x_hist"].mean_ is not None) else Xh
        return (
            day_str,
            torch.from_numpy(Xh_s.astype(np.float32)),
            torch.from_numpy(Xf_s.astype(np.float32)),
            torch.from_numpy(Y_s.astype(np.float32)),
            torch.from_numpy(vm.astype(np.float32)),
            torch.from_numpy(Y_raw.astype(np.float32)),
            torch.from_numpy(weather.astype(np.float32)),
            torch.from_numpy(date_feat.astype(np.float32)),
            torch.from_numpy(dec_feat.astype(np.float32)),
        )


class CausalCalendarSubsetV4:
    """Dataset view enforcing exact hist_date == target_date - 1 calendar day."""
    def __init__(self, full_set: StandaloneNextDayDatasetV4, indices: List[int], hist_date_map: Dict[str, str]):
        self.full_set = full_set
        self.indices = list(indices)
        self.hist_date_map = dict(hist_date_map)
        for idx in self.indices:
            day_str = str(self.full_set.samples[idx][0])
            hist_str = self.hist_date_map[day_str]
            assert (date.fromisoformat(day_str) - date.fromisoformat(hist_str)) == timedelta(days=1)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.full_set[self.indices[idx]]


# ==============================================================================
# Standalone Data & Pipeline Loaders (Zero 26_op-fc Dependency)
# ==============================================================================

def load_v4_model_cfg() -> Dict[str, Any]:
    cfg_path = ROOT / "configs" / "model_v4.yaml"
    assert cfg_path.exists(), f"Missing standalone config {cfg_path}"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def load_v4_timeseries_and_ev() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    data_dir = ROOT / "data_v3"
    meta = json.loads((data_dir / "metadata_v3.json").read_text(encoding="utf-8"))
    ts_raw = pd.read_csv(data_dir / "sim_timeseries_v3.csv")
    c0 = ts_raw.columns[0]
    dt_s = pd.to_datetime(ts_raw[c0])
    if getattr(dt_s.dt, "tz", None) is not None:
        dt_s = dt_s.dt.tz_localize(None)
    ts_raw[c0] = dt_s
    ts_all = ts_raw.set_index(c0).sort_index()
    ev_all = pd.read_csv(data_dir / "ev_calendar_v3.csv")
    return ts_all, ev_all, meta


def load_v4_prepared(causal_lag_weather: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data_v3" / "prepared_v3.parquet").sort_index()
    if causal_lag_weather:
        for col in ALL_TARGET_DAY_WEATHER_COLS:
            if col in df.columns:
                df[f"{col}_prevday"] = df[col].shift(T_STEPS)
    return df


def build_pipeline_v4(
    protocol: str,
    work_dir: Path,
    causal_lag_weather: bool = False,
    load_scalers_if_exists: bool = True,
    save_scalers: bool = True,
) -> Dict[str, Any]:
    """
    100% standalone v4 pipeline for:
      - protocol="chrono"     (2021.01-10 Train 303d, 2021.11-12 Val 61d, 2022 Test 365d)
      - protocol="stratified" (Monthly stratified 70/10/20 chronological_within_month, seed=42)
    """
    assert protocol in ("chrono", "stratified"), f"Unknown protocol: {protocol}"
    cfg = ForecastCfgV4()
    model_cfg = load_v4_model_cfg()
    all_df = load_v4_prepared(causal_lag_weather=causal_lag_weather)
    ts_all, ev_all, data_meta = load_v4_timeseries_and_ev()

    cal_days = sorted({d for d in all_df.index.date})
    assert len(cal_days) == 730
    assert all((cal_days[i + 1] - cal_days[i]) == timedelta(days=1) for i in range(len(cal_days) - 1))

    target_cols = ["L_TOTAL", "PV_TOTAL"]
    history_cols = [
        c for c in all_df.columns
        if not (causal_lag_weather and any(c == f"{w}_prevday" for w in ALL_TARGET_DAY_WEATHER_COLS))
    ]
    if causal_lag_weather:
        weather_cols = [f"{c}_prevday" for c in WEATHER_COLS_V4 if f"{c}_prevday" in all_df.columns]
        kf_cols = [
            (f"{c}_prevday" if c in ALL_TARGET_DAY_WEATHER_COLS else c)
            for c in history_cols
            if c in LEGITIMATE_KF_COLS_V4
        ]
    else:
        weather_cols = [c for c in WEATHER_COLS_V4 if c in all_df.columns]
        kf_cols = [c for c in all_df.columns if c in LEGITIMATE_KF_COLS_V4]

    if protocol == "chrono":
        tr_days = {d.isoformat() for d in cal_days if date(2021, 1, 2) <= d <= date(2021, 10, 31)}
        va_days = {d.isoformat() for d in cal_days if date(2021, 11, 1) <= d <= date(2021, 12, 31)}
        te_days = {d.isoformat() for d in cal_days if date(2022, 1, 1) <= d <= date(2022, 12, 31)}
        scaler_row_mask = (all_df.index.date >= date(2021, 1, 2)) & (all_df.index.date <= date(2021, 10, 31))
    else:
        bundle = build_monthly_stratified_splits_v4(
            all_df, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2,
            order="chronological_within_month", seed=42,
        )
        tr_days = {str(d) for d in bundle.train_days} - {cal_days[0].isoformat()}
        va_days = {str(d) for d in bundle.val_days} - {cal_days[0].isoformat()}
        te_days = {str(d) for d in bundle.test_days} - {cal_days[0].isoformat()}
        tr_date_objs = {date.fromisoformat(s) for s in tr_days}
        scaler_row_mask = np.array([d in tr_date_objs for d in all_df.index.date], dtype=bool)

    sc_name = "scalers_causal_lag.json" if causal_lag_weather else "scalers.json"
    sc_path = Path(work_dir) / sc_name
    if load_scalers_if_exists and sc_path.exists():
        sc_raw = json.loads(sc_path.read_text(encoding="utf-8"))
        scalers = {}
        for k in ("x_hist", "x_fut", "y"):
            st = Standardizer()
            st.mean_ = np.array(sc_raw[k]["mean"], dtype=np.float64)
            st.std_ = np.array(sc_raw[k]["std"], dtype=np.float64)
            scalers[k] = st
    else:
        tr_rows = all_df.loc[scaler_row_mask]
        scalers = {
            "x_hist": Standardizer().fit(tr_rows[history_cols].to_numpy(dtype=np.float64)),
            "x_fut": Standardizer().fit(tr_rows[kf_cols].to_numpy(dtype=np.float64)),
            "y": Standardizer().fit(tr_rows[target_cols].to_numpy(dtype=np.float64)),
        }
        if save_scalers:
            Path(work_dir).mkdir(parents=True, exist_ok=True)
            sc_json = {
                "protocol": protocol,
                "causal_lag_weather": bool(causal_lag_weather),
                "history_cols": history_cols,
                "kf_cols": kf_cols,
                "target_cols": target_cols,
                **{k: {"mean": v.mean_.tolist(), "std": v.std_.tolist()} for k, v in scalers.items()},
            }
            tmp_sc = sc_path.with_name(f"{sc_path.name}.tmp.{os.getpid()}")
            tmp_sc.write_text(json.dumps(sc_json, indent=2), encoding="utf-8")
            try:
                os.replace(tmp_sc, sc_path)
            except OSError:
                tmp_sc.unlink(missing_ok=True)

    full_set = StandaloneNextDayDatasetV4(
        df=all_df, kf_cols=kf_cols, target_cols=target_cols,
        history_days=cfg.history_days, history_cols=history_cols,
        scalers=scalers, require_full_day=True, weather_cols=weather_cols,
    )
    hist_date_map = {cal_days[i + 1].isoformat(): cal_days[i].isoformat() for i in range(len(cal_days) - 1)}
    tr_idx = [i for i, s in enumerate(full_set.samples) if str(s[0]) in tr_days]
    va_idx = [i for i, s in enumerate(full_set.samples) if str(s[0]) in va_days]
    te_idx = [i for i, s in enumerate(full_set.samples) if str(s[0]) in te_days]

    train_set = CausalCalendarSubsetV4(full_set, tr_idx, hist_date_map)
    val_set = CausalCalendarSubsetV4(full_set, va_idx, hist_date_map)
    test_set = CausalCalendarSubsetV4(full_set, te_idx, hist_date_map)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMEncHead(
        in_hist=len(history_cols),
        hidden_size=cfg.lstm_hidden,
        num_layers=cfg.lstm_layers,
        dropout=cfg.lstm_dropout,
        fut_flat_dim=len(kf_cols) * T_STEPS,
        horizon=T_STEPS,
        out_dim=2,
    ).to(device)

    return {
        "protocol": protocol,
        "causal_lag_weather": bool(causal_lag_weather),
        "cfg": cfg,
        "model_cfg": model_cfg,
        "data_meta": data_meta,
        "train_set": train_set,
        "val_set": val_set,
        "test_set": test_set,
        "train_days": sorted(tr_days),
        "val_days": sorted(va_days),
        "test_days": sorted(te_days),
        "ts_all": ts_all,
        "ev_all": ev_all,
        "all_df": all_df,
        "scalers": scalers,
        "model": model,
        "device": device,
        "kf_cols": kf_cols,
        "history_cols": history_cols,
        "target_cols": target_cols,
        "weather_cols": weather_cols,
    }


# ==============================================================================
# Unified 144-D Cosine Neighbor Bank (M2) & Forward Helper
# ==============================================================================

def retrieve_topk_from_embs_v4(
    embs_bank: np.ndarray,
    embs_query: np.ndarray,
    top_k: int = 8,
    temperature: float = 1.0,
    exclude_self: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    eb = embs_bank / np.maximum(linalg.norm(embs_bank, axis=1, keepdims=True), 1e-8)
    eq = embs_query / np.maximum(linalg.norm(embs_query, axis=1, keepdims=True), 1e-8)
    sims = eq @ eb.T
    if exclude_self and embs_bank.shape[0] == embs_query.shape[0]:
        np.fill_diagonal(sims, -1e9)
    idx = np.argpartition(-sims, kth=top_k, axis=1)[:, :top_k]
    rows = np.arange(embs_query.shape[0])[:, None]
    s_top = sims[rows, idx]
    order = np.argsort(-s_top, axis=1)
    idx = idx[rows, order]
    s_top = s_top[rows, order]
    scaled = (s_top - s_top.max(axis=1, keepdims=True)) / max(temperature, 1e-6)
    w = np.exp(scaled)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return idx, w


def extract_unified_day_embeddings_v4(
    dataset,
    indices: List[int],
    kf_cols: List[str],
    history_cols: List[str],
) -> Tuple[List[str], np.ndarray]:
    w_cols = [c for c in ("GHI", "DHI", "BNI", "DBT") if c in kf_cols]
    if not w_cols:
        w_cols = [f"{c}_prevday" for c in ("GHI", "DHI", "BNI", "DBT") if f"{c}_prevday" in kf_cols]
    w_idx = [kf_cols.index(c) for c in w_cols]
    h_cols = [c for c in ("L_TOTAL", "PV_TOTAL") if c in history_cols]
    h_idx = [history_cols.index(c) for c in h_cols]

    day_ids: List[str] = []
    vecs: List[np.ndarray] = []
    for idx in indices:
        day0, Xh, Xf, *_ = dataset[idx]
        day_ids.append(str(day0))
        xf_np = (Xf.cpu().numpy() if isinstance(Xf, torch.Tensor) else np.asarray(Xf)).reshape(-1, len(kf_cols))
        xh_np = (Xh.cpu().numpy() if isinstance(Xh, torch.Tensor) else np.asarray(Xh)).reshape(-1, len(history_cols))
        xf_h = np.nan_to_num(xf_np[-T_STEPS:, w_idx], nan=0.0).reshape(24, 6, -1).mean(axis=1).reshape(-1)
        xh_h = np.nan_to_num(xh_np[-T_STEPS:, h_idx], nan=0.0).reshape(24, 6, -1).mean(axis=1).reshape(-1)
        vecs.append(np.concatenate([xf_h, xh_h], axis=0))
    return day_ids, np.stack(vecs, axis=0).astype(np.float64)


def build_unified_neighbor_bank_v4(
    train_set,
    valid_train_indices: List[int],
    kf_cols: List[str],
    history_cols: List[str],
    top_k: int = 8,
    temperature: float = 1.0,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, np.ndarray]]:
    day_ids, embs = extract_unified_day_embeddings_v4(train_set, valid_train_indices, kf_cols, history_cols)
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


def forward_model_sample_v4(
    model: torch.nn.Module,
    sample,
    scalers: Dict[str, Standardizer],
    cfg: ForecastCfgV4,
    device: torch.device,
    return_extra: bool = False,
):
    """Forward pass returning (day0, xi_hat [2T], mse_net, Y_raw) [+ (yhat_dn, yhat_real) if return_extra]."""
    day0, Xh, Xf, Yn, vm, Y_raw, weather, date_feat, dec_feat = sample
    Xf_t = torch.nan_to_num(to_BTF(Xf.to(device).float(), horizon=T_STEPS), nan=0.0)
    Xh_t = to_BTF_or_none(Xh.to(device).float(), horizon=T_STEPS)
    if Xh_t is not None and Xh_t.numel() > 0:
        Xh_t = torch.nan_to_num(Xh_t, nan=0.0)
    Yn_t = torch.nan_to_num(to_BTF(Yn.to(device).float(), horizon=T_STEPS), nan=0.0)
    vm_t = vm.to(device).float()
    if vm_t.dim() == 1:
        vm_t = vm_t.unsqueeze(0)

    yhat_std = model(Xh_t, Xf_t)
    mse_net = masked_mse_stdspace(yhat_std, Yn_t, vm_t)
    yhat_dn = denorm_targets(yhat_std, scalers)
    if cfg.nonneg_enable:
        yhat_real = enforce_nonneg(yhat_dn, method=cfg.nonneg_method, beta=cfg.nonneg_beta, eps=cfg.nonneg_eps)
    else:
        yhat_real = yhat_dn
    xi_hat = xi_vec_from_Tx2(yhat_real).squeeze(0)
    if return_extra:
        return str(day0), xi_hat, mse_net, Y_raw, yhat_dn.squeeze(0), yhat_real.squeeze(0)
    return str(day0), xi_hat, mse_net, Y_raw
