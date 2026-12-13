"""
dashboard/server.py — Interactive Engineering & Signal Analysis Studio for EAS SPS PINN
(Zero external web dependencies; powered by pure-NumPy `enose_sps.dsp`, `eas_data.py`,
`eas_physics.py`, and verified outputs in `results/`).

Usage:
    python dashboard/server.py --port 8050
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import pathlib
import sys
import threading
import time
import urllib.parse
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal as sp_signal

DASH_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = DASH_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_DIR = ROOT_DIR / "report"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eas_data import (  # noqa: E402
    cache_322,
    get_data_root,
    interpolate_uniform_100hz,
    load_uci270,
    load_uci308,
    load_uci322_raw,
)
from eas_physics import ema_tau_from_alpha  # noqa: E402
from enose_sps import dsp  # noqa: E402

BOOT_TS = time.time()


# =============================================================================
# CACHED DATA & JSON LOADERS
# =============================================================================

@lru_cache(maxsize=16)
def _load_json_cached(rel_path: str) -> Dict[str, Any]:
    p = ROOT_DIR / rel_path
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _get_uci308() -> Dict[str, Any]:
    return load_uci308()


@lru_cache(maxsize=1)
def _get_uci270() -> Dict[str, Any]:
    return load_uci270()


@lru_cache(maxsize=2)
def _get_uci322_1hz(mixture: str) -> Dict[str, Any]:
    return cache_322(mixture=mixture)


@lru_cache(maxsize=2)
def _get_uci322_100hz_head(mixture: str) -> Dict[str, Any]:
    """Load first 200,000 rows (~2000 s @ 100 Hz) for fast raw PSD/jitter/aliasing inspection."""
    raw = load_uci322_raw(mixture=mixture, max_rows=200000)
    combined = np.column_stack([raw["setpoint"], raw["conductance"]])
    interp = interpolate_uniform_100hz(raw["time"], combined, dt=0.01)
    return {
        "raw_time": raw["time"],
        "time": interp["time"],
        "setpoint": interp["signals"][:, :2],
        "conductance": interp["signals"][:, 2:],
        "n_duplicates": interp["n_duplicates"],
        "n_skipped": interp["n_skipped"],
    }


@lru_cache(maxsize=1)
def _build_uci308_classifier_cache() -> Dict[str, Any]:
    """Build 2D PCA + Leave-One-Out k-NN classifier across 58 UCI 308 samples (12 classes)."""
    ds = _get_uci308()
    rows = ds["features_rows"]
    meta = ds["sample_meta"]

    # Extract 16 S*_max + S*_r5_Alf + S*_r11_Alf + S*_r3_Ahf features cleanly
    feat_cols = [f"S{s}_max" for s in range(1, 17)]
    alf_cols = [f"S{s}_r6_Alf" for s in range(1, 17)]
    ahf_cols = [f"S{s}_r3_Ahf" for s in range(1, 17)]
    all_cols = feat_cols + alf_cols + ahf_cols

    row_by_exp = {int(r["exp"]): r for r in rows}
    X = np.zeros((len(meta), len(all_cols)), dtype=np.float64)
    smax_mat = np.zeros((len(meta), 16), dtype=np.float64)
    labels: List[str] = []
    for i, m in enumerate(meta):
        r = row_by_exp[int(m["exp"])]
        X[i] = [float(r[c]) for c in all_cols]
        smax_mat[i] = [float(r[c]) for c in feat_cols]
        labels.append(str(m["lab"]))

    # Z-score + SVD PCA
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd[sd < 1e-12] = 1.0
    Xz = (X - mu) / sd
    U, S, _ = np.linalg.svd(Xz, full_matrices=False)
    eig = (S ** 2) / max(1, Xz.shape[0] - 1)
    var_pct = (eig / max(float(np.sum(eig)), 1e-12) * 100.0).tolist()
    coords = U[:, :2] * S[:2]

    # Pairwise Euclidean distance in standardized feature space
    diff = Xz[:, None, :] - Xz[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))

    # Leave-One-Out k-NN accuracy for k in (1, 3, 5)
    loo_acc: Dict[str, float] = {}
    preds_k3: List[str] = []
    for k in (1, 3, 5):
        correct = 0
        for i in range(len(meta)):
            order = np.argsort(dist_mat[i])
            nbrs = [j for j in order if j != i][:k]
            # Inverse-distance weighted vote
            votes: Dict[str, float] = {}
            for j in nbrs:
                w = 1.0 / max(float(dist_mat[i, j]), 1e-6)
                votes[labels[j]] = votes.get(labels[j], 0.0) + w
            pred = max(votes.items(), key=lambda kv: kv[1])[0]
            if k == 3:
                preds_k3.append(pred)
            if pred == labels[i]:
                correct += 1
        loo_acc[f"k={k}"] = round(100.0 * correct / len(meta), 2)

    class_counts: Dict[str, int] = {}
    for lb in labels:
        class_counts[lb] = class_counts.get(lb, 0) + 1

    return {
        "Xz": Xz,
        "smax_mat": smax_mat,
        "dist_mat": dist_mat,
        "coords": coords,
        "var_pct": [round(float(v), 2) for v in var_pct[:3]],
        "labels": labels,
        "preds_k3": preds_k3,
        "loo_acc": loo_acc,
        "class_counts": class_counts,
        "meta": meta,
    }


@lru_cache(maxsize=1)
def _build_uci270_classifier_cache() -> Dict[str, Any]:
    """Build 2D PCA of log(Delta R) + Batch-1 Ridge gas classifier across Batches 1..10."""
    ds = _get_uci270()
    X = ds["X"]
    cls = ds["class_id"]
    conc = ds["conc_ppmv"]
    batch = ds["batch"]
    names = ds["class_names"]

    # Extract 16 steady-state Delta R features (indices 0, 8, ..., 120)
    dr = X[:, 0::8]
    valid_mask = np.all(dr > 0.0, axis=1)
    log_dr = np.log(np.maximum(dr, 1e-6))

    # PCA on valid samples
    X_val = log_dr[valid_mask]
    mu = np.mean(X_val, axis=0)
    sd = np.std(X_val, axis=0)
    sd[sd < 1e-12] = 1.0
    Xz = (log_dr - mu) / sd
    _, S, Vt = np.linalg.svd((X_val - mu) / sd, full_matrices=False)
    eig = (S ** 2) / max(1, X_val.shape[0] - 1)
    var_pct = (eig / max(float(np.sum(eig)), 1e-12) * 100.0).tolist()
    proj = Xz @ Vt[:2].T  # (13910, 2)

    # Batch centroids in PCA space
    centroids = []
    for b in range(1, 11):
        m = (batch == b) & valid_mask
        centroids.append({
            "batch": b,
            "n": int(np.sum(batch == b)),
            "pc1": round(float(np.mean(proj[m, 0])), 4),
            "pc2": round(float(np.mean(proj[m, 1])), 4),
        })

    # Subsample 900 valid points stratified across batches for fast UI scatter
    rng = np.random.default_rng(2026)
    scatter = []
    for b in range(1, 11):
        idx_b = np.where((batch == b) & valid_mask)[0]
        take = rng.choice(idx_b, size=min(90, idx_b.size), replace=False) if idx_b.size else []
        for idx in take:
            scatter.append({
                "pc1": round(float(proj[idx, 0]), 3),
                "pc2": round(float(proj[idx, 1]), 3),
                "batch": int(b),
                "gas": names[int(cls[idx])],
                "conc": round(float(conc[idx]), 2),
            })

    # Train 6-gas Ridge one-hot classifier on Batch 1 ONLY (reproduces PDF Fig. 5 left)
    b1_mask = (batch == 1) & valid_mask
    X_b1 = Xz[b1_mask]
    Y_b1 = np.zeros((X_b1.shape[0], 6), dtype=np.float64)
    for row_i, c_id in enumerate(cls[b1_mask]):
        Y_b1[row_i, int(c_id) - 1] = 1.0
    reg = 10.0 * np.eye(X_b1.shape[1])
    W_b1 = np.linalg.solve(X_b1.T @ X_b1 + reg, X_b1.T @ Y_b1)

    b12_mask = np.isin(batch, [1, 2]) & valid_mask
    X_b12 = Xz[b12_mask]
    Y_b12 = np.zeros((X_b12.shape[0], 6), dtype=np.float64)
    for row_i, c_id in enumerate(cls[b12_mask]):
        Y_b12[row_i, int(c_id) - 1] = 1.0
    W_b12 = np.linalg.solve(X_b12.T @ X_b12 + reg, X_b12.T @ Y_b12)

    batch_acc = []
    for b in range(1, 11):
        mb = batch == b
        pred1 = np.argmax(Xz[mb] @ W_b1, axis=1) + 1
        pred12 = np.argmax(Xz[mb] @ W_b12, axis=1) + 1
        acc1 = round(float(100.0 * np.mean(pred1 == cls[mb])), 2)
        acc12 = round(float(100.0 * np.mean(pred12 == cls[mb])), 2)
        gas_counts = {names[c]: int(np.sum(mb & (cls == c))) for c in range(1, 7)}
        batch_acc.append({
            "batch": b,
            "n_samples": int(np.sum(mb)),
            "acc_train_b1_pct": acc1,
            "acc_train_b1_2_pct": acc12,
            "gas_counts": gas_counts,
        })

    return {
        "var_pct": [round(float(v), 2) for v in var_pct[:2]],
        "centroids": centroids,
        "scatter": scatter,
        "batch_acc": batch_acc,
        "proj": proj,
        "preds_b1": np.argmax(Xz @ W_b1, axis=1) + 1,
    }


# =============================================================================
# SIGNAL LAB DSP PIPELINE (100% PURE-NUMPY enose_sps.dsp + SCIPY VERIFICATION)
# =============================================================================

def _downsample_xy(x: np.ndarray, y: np.ndarray, max_pts: int = 1200) -> Tuple[np.ndarray, np.ndarray]:
    if x.size <= max_pts:
        return x, y
    step = max(1, int(math.ceil(x.size / max_pts)))
    return x[::step], y[::step]


def _run_signal_pipeline(params: Dict[str, str]) -> Dict[str, Any]:
    dataset = params.get("dataset", "uci322_1hz")
    mixture = params.get("mixture", "ethylene_CO")
    sample_idx = max(0, min(57, int(params.get("sample_idx", "2"))))
    channel = max(0, min(15, int(params.get("channel", "0"))))
    unit = params.get("unit", "conductance")

    engine = params.get("engine", "savgol")
    win_sz = max(3, int(params.get("window_size", "15")))
    if win_sz % 2 == 0:
        win_sz += 1
    poly = max(1, min(4, int(params.get("polyorder", "2"))))
    deriv = max(0, min(2, int(params.get("deriv", "0"))))
    filter_kind = params.get("filter_kind", "lowpass")
    fc_low = float(params.get("cutoff_hz", "0.05"))
    fc_high = float(params.get("cutoff_high_hz", "0.20"))
    order = max(1, min(6, int(params.get("butter_order", "3"))))
    zero_phase = params.get("zero_phase", "1") == "1"
    spec_win = params.get("spec_window", "hann")

    sp_ref_val: np.ndarray | None = None
    sp_label = ""
    extra_info: Dict[str, Any] = {}

    if dataset == "uci308":
        ds = _get_uci308()
        fs = 25.0
        raw_full = ds["series"][sample_idx, channel]  # 7500 pts (300 s)
        t_full = np.arange(raw_full.size, dtype=np.float64) / fs
        t_start = max(0.0, float(params.get("t_start", "0")))
        t_end = min(300.0, float(params.get("t_end", "300")))
        if t_end <= t_start + 2.0:
            t_start, t_end = 0.0, 300.0
        mask = (t_full >= t_start) & (t_full <= t_end)
        t = t_full[mask]
        x_raw = raw_full[mask]
        # Reference signal: S4 or S7 for cross-correlation comparison
        ref_ch = 3 if channel != 3 else 0
        sp_ref_val = ds["series"][sample_idx, ref_ch][mask]
        sp_label = f"Sensor S{ref_ch+1} (Referensi)"
        m_meta = ds["sample_meta"][sample_idx]
        extra_info = {
            "sample_label": m_meta["lab"],
            "exp_id": m_meta["exp"],
            "ace_conc": m_meta["ace_conc"],
            "eth_conc": m_meta["eth_conc"],
            "unit_label": "Delta R / R0",
        }
    elif dataset == "uci322_100hz":
        d100 = _get_uci322_100hz_head(mixture)
        fs = 100.0
        t_full = d100["time"]
        t_start = max(float(t_full[0]), float(params.get("t_start", "1200")))
        t_end = min(float(t_full[-1]), float(params.get("t_end", "1400")))
        if t_end <= t_start + 5.0:
            t_start = float(t_full[0])
            t_end = min(float(t_full[-1]), t_start + 200.0)
        mask = (t_full >= t_start) & (t_full <= t_end)
        t = t_full[mask]
        x_raw = d100["conductance"][mask, channel]
        sp_ref_val = d100["setpoint"][mask, 0]
        sp_label = "CO Set Point (ppm)" if "co" in mixture.lower() else "CH4 Set Point (ppm)"
        if unit == "resistance_kohm":
            x_raw = 40000.0 / np.where(np.abs(x_raw) > 1e-3, x_raw, np.nan_to_num(x_raw) + 1e-3)
        extra_info = {
            "mixture": mixture,
            "n_duplicates_window": d100["n_duplicates"],
            "n_skipped_window": d100["n_skipped"],
            "unit_label": "Resistance (kOhm)" if unit == "resistance_kohm" else "Conductance (S_i)",
            "fault_warning": "PERINGATAN: ch2 pada ethylene_CO adalah kanal rusak (<=0 pada 19,8% & spike 2.8e4)!" if ("co" in mixture.lower() and channel == 1) else "",
        }
    else:  # uci322_1hz
        c1 = _get_uci322_1hz(mixture)
        fs = 1.0
        t_full = c1["time"]
        t_start = max(float(t_full[0]), float(params.get("t_start", "14000")))
        t_end = min(float(t_full[-1]), float(params.get("t_end", "15600")))
        if t_end <= t_start + 20.0:
            t_start = 1200.0
            t_end = 2400.0
        mask = (t_full >= t_start) & (t_full <= t_end)
        t = t_full[mask]
        x_raw = c1["conductance"][mask, channel]
        sp_ref_val = c1["setpoint"][mask, 0]
        sp_label = "CO Set Point (ppm)" if "co" in mixture.lower() else "CH4 Set Point (ppm)"
        if unit == "resistance_kohm":
            x_raw = 40000.0 / np.where(np.abs(x_raw) > 1e-3, x_raw, 1e-3)
        extra_info = {
            "mixture": mixture,
            "n_duplicates_full": int(c1["n_duplicates"]),
            "n_skipped_full": int(c1["n_skipped"]),
            "unit_label": "Resistance (kOhm)" if unit == "resistance_kohm" else "Conductance (S_i)",
            "fault_warning": "PERINGATAN: ch2 pada ethylene_CO adalah kanal rusak (wajib dieksklusi pada pemodelan P1/P2)!" if ("co" in mixture.lower() and channel == 1) else "",
        }

    # Ensure window fits signal
    n = x_raw.size
    win_eff = min(win_sz, n if n % 2 == 1 else max(3, n - 1))
    poly_eff = min(poly, win_eff - 1)
    nyq = 0.5 * fs
    fc_l = max(1e-4, min(nyq * 0.95, fc_low))
    fc_h = max(fc_l + 1e-3, min(nyq * 0.96, fc_high))

    b_coeff = np.array([1.0], dtype=np.float64)
    a_coeff = np.array([1.0], dtype=np.float64)
    scipy_err: float | None = None
    delay_est = 0.0

    if engine == "none":
        y_filt = x_raw.copy()
        scipy_err = 0.0
    elif engine == "ma":
        h = dsp.moving_average_kernel(win_eff)
        b_coeff = h
        if zero_phase:
            pad = (win_eff - 1) // 2
            y_filt = dsp.convolve(np.pad(x_raw, pad, mode="edge"), h, mode="valid")
            y_sp = sp_signal.convolve(np.pad(x_raw, pad, mode="edge"), h, mode="valid")
        else:
            y_filt = dsp.lfilter(h, [1.0], x_raw)
            y_sp = sp_signal.lfilter(h, [1.0], x_raw)
            delay_est = 0.5 * (win_eff - 1) / fs
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "gaussian":
        sigma = max(0.5, win_eff / 5.0)
        h = dsp.gaussian_kernel(sigma, m_win=win_eff)
        b_coeff = h
        pad = (win_eff - 1) // 2
        if zero_phase:
            y_filt = dsp.convolve(np.pad(x_raw, pad, mode="edge"), h, mode="valid")
            y_sp = sp_signal.convolve(np.pad(x_raw, pad, mode="edge"), h, mode="valid")
        else:
            y_filt = dsp.lfilter(h, [1.0], x_raw)
            y_sp = sp_signal.lfilter(h, [1.0], x_raw)
            delay_est = pad / fs
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "savgol":
        d_eff = min(deriv, poly_eff)
        y_filt = dsp.savgol_filter(x_raw, win_eff, poly_eff, deriv=d_eff, delta=1.0 / fs, mode="interp")
        y_sp = sp_signal.savgol_filter(x_raw, win_eff, poly_eff, deriv=d_eff, delta=1.0 / fs, mode="interp")
        b_coeff = dsp.savgol_coeffs(win_eff, poly_eff, deriv=d_eff, delta=1.0 / fs)
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "fir":
        taps = max(11, win_eff)
        cutoff_arg: Any = (fc_l, fc_h) if filter_kind in ("bandpass", "bandstop") else fc_l
        h = dsp.fir_design(taps, cutoff=cutoff_arg, fs=fs, kind=filter_kind, win=spec_win if spec_win != "rect" else "hamming")
        b_coeff = h
        if zero_phase and n > 3 * taps:
            y_filt = dsp.filtfilt(h, [1.0], x_raw)
            y_sp = sp_signal.filtfilt(sp_signal.firwin(taps, cutoff_arg, fs=fs, window=spec_win if spec_win != "rect" else "hamming", pass_zero=filter_kind), [1.0], x_raw)
        else:
            zi = dsp.lfilter_zi(h, [1.0]) * x_raw[0]
            y_filt, _ = dsp.lfilter(h, [1.0], x_raw, zi=zi)
            b_sp = sp_signal.firwin(taps, cutoff_arg, fs=fs, window=spec_win if spec_win != "rect" else "hamming", pass_zero=filter_kind)
            y_sp, _ = sp_signal.lfilter(b_sp, [1.0], x_raw, zi=sp_signal.lfilter_zi(b_sp, [1.0]) * x_raw[0])
            delay_est = 0.5 * (taps - 1) / fs
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "butter":
        kind_b = "highpass" if filter_kind == "highpass" else "lowpass"
        b_coeff, a_coeff = dsp.butter(order, fc_l, fs=fs, kind=kind_b)
        b_sp, a_sp = sp_signal.butter(order, fc_l, btype=kind_b, fs=fs)
        if zero_phase and n > 3 * (order + 1) + 2:
            y_filt = dsp.filtfilt(b_coeff, a_coeff, x_raw)
            y_sp = sp_signal.filtfilt(b_sp, a_sp, x_raw)
        else:
            zi = dsp.lfilter_zi(b_coeff, a_coeff) * x_raw[0]
            y_filt, _ = dsp.lfilter(b_coeff, a_coeff, x_raw, zi=zi)
            y_sp, _ = sp_signal.lfilter(b_sp, a_sp, x_raw, zi=sp_signal.lfilter_zi(b_sp, a_sp) * x_raw[0])
            delay_est = float(order) / (2.0 * math.pi * fc_l)
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "median":
        y_filt = dsp.median_filter(x_raw, k=win_eff)
        y_sp = sp_signal.medfilt(x_raw, kernel_size=win_eff)
        half = win_eff // 2
        scipy_err = float(np.max(np.abs(y_filt[half:-half] - y_sp[half:-half]))) if n > win_eff else 0.0
    elif engine == "hampel":
        y_filt = dsp.hampel(x_raw, k=max(3, win_eff), nsigma=3.0)
        scipy_err = None
    else:
        y_filt = x_raw.copy()

    # Derivative comparison (Bagian 1.4): Savitzky-Golay vs Finite Difference
    sg_w = min(15 if fs <= 5.0 else 51, n if n % 2 == 1 else max(5, n - 1))
    dy_sg = dsp.savgol_filter(x_raw, sg_w, min(2, sg_w - 1), deriv=1, delta=1.0 / fs)
    dy_fd = np.diff(x_raw, prepend=x_raw[0]) * fs
    deriv_rough_ratio = float(np.std(np.diff(dy_sg)) / max(np.std(np.diff(dy_fd)), 1e-15))

    # Frequency Response via dsp.freqz
    f_hz_resp, H_resp = dsp.freqz(b_coeff, a_coeff, worN=200, fs=fs)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H_resp), 1e-6))

    # Welch PSD (Bagian 1.2 & 1.6) via dsp.welch
    nperseg = min(1024 if fs >= 25.0 else 256, max(32, n // 3))
    f_psd, pxx_raw = dsp.welch(x_raw, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, win=spec_win, detrend="constant")
    _, pxx_filt = dsp.welch(y_filt, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, win=spec_win, detrend="constant")

    cum_raw = np.cumsum(pxx_raw) / max(float(np.sum(pxx_raw)), 1e-18)
    cum_filt = np.cumsum(pxx_filt) / max(float(np.sum(pxx_filt)), 1e-18)
    bw99_raw = float(f_psd[int(np.searchsorted(cum_raw, 0.99))])
    bw99_filt = float(f_psd[int(np.searchsorted(cum_filt, 0.99))])
    peak_freq = float(f_psd[1 + int(np.argmax(pxx_raw[1:]))]) if f_psd.size > 2 else 0.0

    # Roughness & Lag vs reference
    r_raw = float(np.std(np.diff(x_raw))) if n > 2 else 0.0
    r_filt = float(np.std(np.diff(y_filt))) if n > 2 else 0.0
    roughness_ratio = r_filt / max(r_raw, 1e-15)
    rms_diff = float(np.sqrt(np.mean((y_filt - x_raw) ** 2)))

    lag_s = 0.0
    peak_xcorr = 0.0
    if sp_ref_val is not None and n > 20 and np.std(sp_ref_val) > 1e-9 and np.std(y_filt) > 1e-9:
        max_lag_s = min(120.0, 0.25 * (t[-1] - t[0]))
        lag_s, peak_xcorr, _, _ = dsp.estimate_lag(y_filt, sp_ref_val, fs=fs, max_lag_s=max_lag_s, nonnegative_only=True)

    # Anti-aliasing decimation comparison when inspecting 100 Hz UCI 322
    antialias_demo = None
    if dataset == "uci322_100hz" and n >= 2000:
        y1_direct = x_raw[::100]
        y10, _ = dsp.decimate_fir(x_raw, q=10, numtaps=61, win="hamming", cutoff_ratio=0.8)
        y1_aa, _ = dsp.decimate_fir(y10, q=10, numtaps=61, win="hamming", cutoff_ratio=0.8)
        nseg_1 = min(128, max(16, y1_direct.size // 2))
        f_1, p_direct = dsp.welch(y1_direct, fs=1.0, nperseg=nseg_1, win="hann")
        _, p_aa = dsp.welch(y1_aa, fs=1.0, nperseg=nseg_1, win="hann")
        antialias_demo = {
            "f_1hz": [round(float(v), 5) for v in f_1],
            "psd_direct_no_aa": [float(v) for v in p_direct],
            "psd_2stage_fir_aa": [float(v) for v in p_aa],
        }

    t_ds, raw_ds = _downsample_xy(t, x_raw, max_pts=900)
    _, filt_ds = _downsample_xy(t, y_filt, max_pts=900)
    _, dsg_ds = _downsample_xy(t, dy_sg, max_pts=900)
    _, dfd_ds = _downsample_xy(t, dy_fd, max_pts=900)
    sp_ds = _downsample_xy(t, sp_ref_val, max_pts=900)[1] if sp_ref_val is not None else None

    return {
        "meta": {
            "dataset": dataset,
            "fs_hz": fs,
            "n_samples": int(n),
            "t_start": round(float(t[0]), 2),
            "t_end": round(float(t[-1]), 2),
            "channel": f"ch{channel + 1}",
            "engine": engine,
            "sp_label": sp_label,
            **extra_info,
        },
        "metrics": {
            "roughness_ratio": round(roughness_ratio, 5),
            "rms_change": round(rms_diff, 5),
            "delay_est_s": round(delay_est, 3),
            "xcorr_lag_s": round(lag_s, 3),
            "xcorr_peak": round(peak_xcorr, 4),
            "bw99_raw_hz": round(bw99_raw, 5),
            "bw99_filt_hz": round(bw99_filt, 5),
            "peak_freq_hz": round(peak_freq, 5),
            "deriv_sg_vs_fd_rough_ratio": round(deriv_rough_ratio, 5),
            "scipy_max_abs_err": scipy_err,
        },
        "time_series": {
            "t": [round(float(v), 3) for v in t_ds],
            "raw": [round(float(v), 6) for v in raw_ds],
            "filtered": [round(float(v), 6) for v in filt_ds],
            "dy_sg": [round(float(v), 6) for v in dsg_ds],
            "dy_fd": [round(float(v), 6) for v in dfd_ds],
            "ref": [round(float(v), 4) for v in sp_ds] if sp_ds is not None else None,
        },
        "spectrum": {
            "f_hz": [round(float(v), 5) for v in f_psd[:260]],
            "psd_raw": [float(v) for v in pxx_raw[:260]],
            "psd_filt": [float(v) for v in pxx_filt[:260]],
        },
        "freqz": {
            "f_hz": [round(float(v), 5) for v in f_hz_resp],
            "mag_db": [round(float(v), 2) for v in mag_db],
        },
        "antialias_demo": antialias_demo,
    }


# =============================================================================
# P1 INTERACTIVE ODE SIMULATOR (BAGIAN 2 - UCI 322)
# =============================================================================

def _run_p1_simulation(params: Dict[str, str]) -> Dict[str, Any]:
    mixture = params.get("mixture", "ethylene_CO")
    ch_name = params.get("channel", "ch1")
    t_start = float(params.get("t_start", "24000"))
    duration = max(200.0, min(3000.0, float(params.get("duration", "1000"))))
    use_chamber = params.get("use_chamber", "1") == "1"
    tau_c = max(0.5, float(params.get("tau_c", "12.0")))
    td = max(0.0, float(params.get("td", "10.0")))

    frozen = _load_json_cached("results/part2_frozen_params.json")
    p2_metrics = _load_json_cached("results/part2_metrics.json")

    channels: List[str] = frozen["channels"]
    if ch_name not in channels:
        ch_name = channels[0]
    idx_frozen = channels.index(ch_name)
    raw_ch_idx = int(frozen["good_idx_0based"][idx_frozen])

    pp = frozen["physical_params"]
    g0 = float(pp["g0"][idx_frozen])
    beta = float(pp["beta"][idx_frozen])
    kX = float(pp["k_X"][idx_frozen])
    kE = float(pp["k_E"][idx_frozen])
    tau_up = float(params.get("tau_up", str(pp["tau_up"][idx_frozen])))
    tau_dn = float(params.get("tau_down", str(pp["tau_down"][idx_frozen])))
    asymmetric = params.get("asymmetric", "1") == "1"
    if not asymmetric:
        tau_dn = tau_up

    c1 = _get_uci322_1hz(mixture)
    t = c1["time"]
    mask = (t >= t_start) & (t < t_start + duration)
    if np.sum(mask) < 20:
        t_start = 24000.0
        mask = (t >= t_start) & (t < t_start + 1000.0)

    t_seg = t[mask]
    sp_seg = c1["setpoint"][mask]  # (T, 2): [c_X, c_E]
    y_true = np.log(np.maximum(c1["conductance"][mask, raw_ch_idx], 1e-6))

    # Exact Eq. (2) ZOH chamber filter in NumPy
    n_t = t_seg.size
    if use_chamber:
        nd = int(round(td))
        sp_del = np.vstack([np.repeat(sp_seg[:1], nd, axis=0), sp_seg[:-nd]]) if nd > 0 and nd < n_t else sp_seg.copy()
        a_c = math.exp(-1.0 / tau_c)
        c_ch = np.zeros_like(sp_del)
        c_ch[0] = sp_del[0]
        for k in range(1, n_t):
            c_ch[k] = a_c * c_ch[k - 1] + (1.0 - a_c) * sp_del[k]
    else:
        c_ch = sp_seg.copy()

    # Exact Eq. (3) explicit Euler integration
    y_eq = g0 + beta * np.log(np.maximum(1.0 + kX * np.maximum(c_ch[:, 0], 0.0) + kE * np.maximum(c_ch[:, 1], 0.0), 1e-6))
    y_sim = np.zeros_like(y_true)
    y_sim[0] = y_true[0]
    for k in range(n_t - 1):
        diff = y_eq[k] - y_sim[k]
        tau = tau_up if diff >= 0.0 else tau_dn
        step = min(1.0, 1.0 / max(tau, 0.5))
        y_sim[k + 1] = y_sim[k] + step * diff

    ss_res = float(np.sum((y_true - y_sim) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_slice = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse_slice = float(np.sqrt(np.mean((y_true - y_sim) ** 2)))

    return {
        "channel": ch_name,
        "params_used": {
            "g0": round(g0, 4),
            "beta": round(beta, 4),
            "k_X": round(kX, 6),
            "k_E": round(kE, 6),
            "tau_up": round(tau_up, 2),
            "tau_down": round(tau_dn, 2),
            "tau_c": round(tau_c, 2),
            "td": round(td, 2),
            "use_chamber": use_chamber,
            "asymmetric": asymmetric,
        },
        "slice_metrics": {
            "r2": round(r2_slice, 5),
            "rmse_lnG": round(rmse_slice, 5),
            "t_start": float(t_seg[0]),
            "t_end": float(t_seg[-1]),
        },
        "series": {
            "t": [round(float(v), 1) for v in t_seg],
            "y_true": [round(float(v), 5) for v in y_true],
            "y_sim": [round(float(v), 5) for v in y_sim],
            "y_eq": [round(float(v), 5) for v in y_eq],
            "c_in_X": [round(float(v), 2) for v in sp_seg[:, 0]],
            "c_ch_X": [round(float(v), 2) for v in c_ch[:, 0]],
            "c_ch_E": [round(float(v), 3) for v in c_ch[:, 1]],
        },
        "part2_metrics": p2_metrics,
        "low_r2_diagnosis": frozen.get("low_r2_diagnosis", {}),
    }


# =============================================================================
# HTTP SERVER HANDLER
# =============================================================================

class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console clean

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: pathlib.Path, content_type: str) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "File not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}

        try:
            if path == "/" or path == "/index.html":
                self._send_file(DASH_DIR / "index.html", "text/html; charset=utf-8")
                return

            if path.startswith("/figures/"):
                fname = pathlib.Path(path).name
                self._send_file(FIGURES_DIR / fname, "image/png")
                return

            if path == "/report/main.pdf":
                self._send_file(REPORT_DIR / "main.pdf", "application/pdf")
                return

            if path == "/api/overview":
                p1 = _load_json_cached("results/part1_metrics.json")
                p1_6 = _load_json_cached("results/part1_6_uci308_summary.json")
                p2 = _load_json_cached("results/part2_metrics.json")
                p2f = _load_json_cached("results/part2_frozen_params.json")
                p3 = _load_json_cached("results/part3_results.json")
                p3a = _load_json_cached("results/part3_analysis.json")
                p4 = _load_json_cached("results/part4_results.json")
                p4a = _load_json_cached("results/part4_analysis.json")
                bonus = _load_json_cached("results/bonus_uci270_summary.json")
                figs = sorted([f.name for f in FIGURES_DIR.glob("*.png")]) if FIGURES_DIR.exists() else []

                self._send_json({
                    "uptime_s": round(time.time() - BOOT_TS, 1),
                    "data_root": str(get_data_root()),
                    "team": [
                        {"name": "Muhammad Iqbal Lazuardi", "nrp": "2042251073", "github": "laazuardiy9-sudo", "dataset": "UCI 308 (Flow Modulation)", "parts": "DSP Inti, Bagian 1.6, Bagian 4 (P3)"},
                        {"name": "Oktorio Panca Darma", "nrp": "2042251094", "github": "okrioacee", "dataset": "UCI 270 (Drift 36 Bulan)", "parts": "Bagian Bonus B.1-B.3 + Kerangka IEEE"},
                        {"name": "Pandu Arviansyah", "nrp": "2042251002", "github": "panduardiansyah688-commits", "dataset": "UCI 322 (Dynamic Gas Mixtures)", "parts": "Bagian 1.1-1.5, Bagian 2 (P1), Bagian 3 (P2)"},
                    ],
                    "datasets": {
                        "uci322": {
                            "title": "UCI 322 — Dynamic Gas Mixtures",
                            "doi": "10.24432/C5WP4C",
                            "sampling_hz": 100,
                            "sensors": "16 MOX (TGS2602, 2600, 2610, 2620)",
                            "size_summary": "4.208.261 baris (CO) & 4.178.504 baris (CH4), 11,7 jam",
                            "quality_flags": [
                                "Kanal 2 ethylene_CO rusak (<=0 pada 19,83%, spike 28.116,5)",
                                "Pemanasan awal t < 1200 s dibuang dari pelatihan",
                                "Jitter cap waktu: 122.672 dt=0 & 122.684 dt=0,02 s",
                                "Garis interferensi 39,99 Hz -> wajib anti-aliasing sebelum 1 Hz",
                            ],
                        },
                        "uci308": {
                            "title": "UCI 308 — Flow Modulation",
                            "doi": "10.24432/C5BG7G",
                            "sampling_hz": 25,
                            "sensors": "16 MOX (5 model Figaro TGS, 10 profil pemanas)",
                            "size_summary": "58 pengukuran x 16 sensor x 7500 titik (300 s), 12 kelas",
                            "quality_flags": [
                                "Frekuensi napas ventilator fb = 0,07692 Hz (~0,075 Hz) + harmonik",
                                "Pemisahan LF (0,01 Hz LP) & HF (0,07 Hz HP) fasa nol setelah filter median",
                                "Ambiguitas skala K_i*u dan sensor tercepat tau >= tau_min ditangani",
                            ],
                        },
                        "uci270": {
                            "title": "UCI 270 — Drift 36 Bulan",
                            "doi": "10.24432/C5MK6M",
                            "sampling_hz": "Fitur ringkasan (128 fitur)",
                            "sensors": "16 MOX x 8 fitur (DeltaR, |DeltaR| norm, 6 EMA)",
                            "size_summary": "13.910 sampel x 128 fitur, 6 gas, 10 batch kronologis",
                            "quality_flags": [
                                "Pemetaan kelas 1-6 terverifikasi cocok dengan Vergara dkk.",
                                "7 sampel memiliki seluruh Delta R <= 0 (diimputasi aman)",
                                "Strict no-leakage: label hanya Batch 1-2; Batch 3-10 tanpa label",
                            ],
                        },
                    },
                    "kpis": {
                        "part1_uci322": {
                            "bw99_ch1_hz": p1.get("psd_99pct_bw", {}).get("ch1", {}).get("bw_99pct_hz"),
                            "interference_ch1_hz": p1.get("psd_99pct_bw", {}).get("ch1", {}).get("interference_peak_hz"),
                            "decimate_diff_vs_scipy": p1.get("decimate_max_diff_vs_scipy"),
                            "n_isolated_steps": p1.get("step_response_and_lag", {}).get("n_isolated_transitions_ge75s"),
                        },
                        "part1_uci308": {
                            "fb_est_hz": p1_6.get("fb_est_hz"),
                            "alf_corr": p1_6.get("cycle_reconstruction_mean_corr", {}).get("Alf_corr_16sensors"),
                            "ahf_corr": p1_6.get("cycle_reconstruction_mean_corr", {}).get("Ahf_corr_16sensors"),
                        },
                        "part2_p1": p2f.get("summary", {}),
                        "part3_p2": p3a.get("validation_selected_best", {}),
                        "part4_p3": {
                            "samples": list(p4.keys()),
                            "median_cv_tau": p4a.get("tau_stability_across_samples", {}).get("median_cv"),
                            "mean_r2_eth1": p4a.get("samples", {}).get("eth-1_exp102", {}).get("mean_r2"),
                        },
                        "bonus_uci270": bonus.get("b3_overall_batches_3_to_10", {}),
                    },
                    "figures": figs,
                    "report_exists": (REPORT_DIR / "main.pdf").exists(),
                })
                return

            if path == "/api/classify":
                dataset = qs.get("dataset", "uci308")
                if dataset == "uci308":
                    cache = _build_uci308_classifier_cache()
                    idx = max(0, min(57, int(qs.get("sample_idx", "2"))))
                    k_nn = max(1, min(9, int(qs.get("k", "3"))))
                    dvec = cache["dist_mat"][idx]
                    order = [j for j in np.argsort(dvec) if j != idx]
                    nbrs = order[:k_nn]
                    votes: Dict[str, float] = {}
                    for j in nbrs:
                        w = 1.0 / max(float(dvec[j]), 1e-6)
                        lb = cache["labels"][j]
                        votes[lb] = votes.get(lb, 0.0) + w
                    total_w = sum(votes.values()) or 1.0
                    probs = sorted(
                        [{"label": lb, "prob_pct": round(100.0 * w / total_w, 1)} for lb, w in votes.items()],
                        key=lambda r: r["prob_pct"],
                        reverse=True,
                    )
                    points = [
                        {
                            "idx": i,
                            "pc1": round(float(cache["coords"][i, 0]), 3),
                            "pc2": round(float(cache["coords"][i, 1]), 3),
                            "label": cache["labels"][i],
                            "pred_k3": cache["preds_k3"][i],
                            "exp": cache["meta"][i]["exp"],
                            "gas": cache["meta"][i]["gas"],
                        }
                        for i in range(len(cache["labels"]))
                    ]
                    self._send_json({
                        "dataset": "uci308",
                        "var_pct": cache["var_pct"],
                        "loo_acc": cache["loo_acc"],
                        "class_counts": cache["class_counts"],
                        "points": points,
                        "selected": {
                            "idx": idx,
                            "true_label": cache["labels"][idx],
                            "pred_label": probs[0]["label"] if probs else cache["labels"][idx],
                            "meta": cache["meta"][idx],
                            "probs": probs,
                            "smax_16": [round(float(v), 4) for v in cache["smax_mat"][idx]],
                            "nearest": [
                                {
                                    "idx": int(j),
                                    "label": cache["labels"][j],
                                    "exp": cache["meta"][j]["exp"],
                                    "dist": round(float(dvec[j]), 3),
                                }
                                for j in order[:5]
                            ],
                        },
                    })
                    return

                if dataset == "uci270":
                    cache = _build_uci270_classifier_cache()
                    b_sel = max(1, min(10, int(qs.get("batch", "1"))))
                    ds270 = _get_uci270()
                    mb = ds270["batch"] == b_sel
                    cls_b = ds270["class_id"][mb]
                    pred_b = cache["preds_b1"][mb]
                    names = ds270["class_names"]
                    per_gas_acc = []
                    for c in range(1, 7):
                        mc = cls_b == c
                        cnt = int(np.sum(mc))
                        acc = round(float(100.0 * np.mean(pred_b[mc] == c)), 1) if cnt > 0 else None
                        per_gas_acc.append({"gas": names[c], "count": cnt, "acc_b1_model_pct": acc})
                    self._send_json({
                        "dataset": "uci270",
                        "var_pct": cache["var_pct"],
                        "centroids": cache["centroids"],
                        "scatter": cache["scatter"],
                        "batch_acc": cache["batch_acc"],
                        "selected_batch": b_sel,
                        "per_gas_in_batch": per_gas_acc,
                    })
                    return

                # uci322 timeline & phase/channel classifier
                mixture = qs.get("mixture", "ethylene_CO")
                c1 = _get_uci322_1hz(mixture)
                p1 = _load_json_cached("results/part1_metrics.json")
                audit = p1.get("data_quality", {}).get(mixture, {})
                t = c1["time"]
                sp = c1["setpoint"]
                cond = c1["conductance"]
                step = max(1, t.size // 600)
                ch_health = []
                for j in range(16):
                    col = cond[t >= 1200.0, j]
                    pct_bad = float(100.0 * np.mean(col <= 0.0))
                    is_fault = ("co" in mixture.lower() and j == 1)
                    ch_health.append({
                        "channel": f"ch{j+1}",
                        "status": "RUSAK (Excluded)" if is_fault else "VALID",
                        "pct_le_zero_post_warmup": round(pct_bad, 3),
                        "min": round(float(np.min(col)), 2),
                        "max": round(float(np.max(col)), 2),
                        "median": round(float(np.median(col)), 2),
                    })
                self._send_json({
                    "dataset": "uci322",
                    "mixture": mixture,
                    "audit": audit,
                    "phases": [
                        {"name": "Warm-up (Dibuang)", "range_s": [0, 1200], "n_1hz": int(np.sum(t < 1200.0)), "role": "Transien pemanasan & nilai jenuh/negatif"},
                        {"name": "Train 80%", "range_s": [1200, 19440], "n_1hz": int(np.sum((t >= 1200.0) & (t < 19440.0))), "role": "Latih P1 & blok 200 s P2"},
                        {"name": "Validation 20%", "range_s": [19440, 24000], "n_1hz": int(np.sum((t >= 19440.0) & (t < 24000.0))), "role": "Early stopping & seleksi lambda P2"},
                        {"name": "Test (Terkunci)", "range_s": [24000, float(t[-1])], "n_1hz": int(np.sum(t >= 24000.0)), "role": "Evaluasi akhir bebas kebocoran label"},
                    ],
                    "channel_health": ch_health,
                    "timeline": {
                        "t": [round(float(v), 1) for v in t[::step]],
                        "gas1_sp": [round(float(v), 2) for v in sp[::step, 0]],
                        "c2h4_sp": [round(float(v), 2) for v in sp[::step, 1]],
                        "ch1": [round(float(v), 2) for v in cond[::step, 0]],
                        "ch2": [round(float(v), 2) for v in cond[::step, 1]],
                        "ch5": [round(float(v), 2) for v in cond[::step, 4]],
                    },
                })
                return

            if path == "/api/signal":
                self._send_json(_run_signal_pipeline(qs))
                return

            if path == "/api/p1_simulate":
                self._send_json(_run_p1_simulation(qs))
                return

            if path == "/api/pinn_explorer":
                self._send_json({
                    "part3_results": _load_json_cached("results/part3_results.json"),
                    "part3_analysis": _load_json_cached("results/part3_analysis.json"),
                    "part4_results": _load_json_cached("results/part4_results.json"),
                    "part4_analysis": _load_json_cached("results/part4_analysis.json"),
                    "bonus_uci270": _load_json_cached("results/bonus_uci270_summary.json"),
                    "ema_taus": {str(a): round(float(ema_tau_from_alpha(a, ts=1.0)), 3) for a in (0.001, 0.01, 0.1)},
                })
                return

            if path == "/api/export_csv":
                res = _run_signal_pipeline(qs)
                ts = res["time_series"]
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(["time_s", "raw", "filtered", "dy_savgol", "dy_finite_diff"])
                for i in range(len(ts["t"])):
                    writer.writerow([ts["t"][i], ts["raw"][i], ts["filtered"][i], ts["dy_sg"][i], ts["dy_fd"][i]])
                raw_csv = buf.getvalue().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="eas_signal_{res["meta"]["dataset"]}_{res["meta"]["channel"]}.csv"')
                self.send_header("Content-Length", str(len(raw_csv)))
                self.end_headers()
                self.wfile.write(raw_csv)
                return

            self.send_error(404, f"Unknown endpoint: {path}")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def main() -> None:
    parser = argparse.ArgumentParser(description="EAS SPS PINN Interactive Engineer Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"EAS SPS PINN Engineer Dashboard running at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
        server.shutdown()


if __name__ == "__main__":
    main()
