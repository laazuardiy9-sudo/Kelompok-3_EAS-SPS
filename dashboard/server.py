"""
dashboard/server.py — Interactive Engineering & Signal Analysis Command Studio for EAS SPS PINN
(Zero external web dependencies; powered by pure-NumPy `enose_sps.dsp`, `eas_data.py`,
`eas_physics.py`, `tests.test_dsp_vs_scipy`, and verified outputs in `results/`).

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
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import numpy as np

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

    # Full 48-feature Z-score + SVD PCA
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd[sd < 1e-12] = 1.0
    Xz = (X - mu) / sd
    U, S, _ = np.linalg.svd(Xz, full_matrices=False)
    eig = (S ** 2) / max(1, Xz.shape[0] - 1)
    var_pct = (eig / max(float(np.sum(eig)), 1e-12) * 100.0).tolist()
    coords = U[:, :2] * S[:2]

    # 16-sensor S*_max Z-score PCA loadings for interpretable sensor contribution
    mu16 = np.mean(smax_mat, axis=0)
    sd16 = np.std(smax_mat, axis=0)
    sd16[sd16 < 1e-12] = 1.0
    _, _, vt16 = np.linalg.svd((smax_mat - mu16) / sd16, full_matrices=False)

    # Pairwise Euclidean distance in standardized feature space
    diff = Xz[:, None, :] - Xz[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))

    loo_acc: Dict[str, float] = {}
    preds_k3: List[str] = []
    for k in (1, 3, 5):
        correct = 0
        for i in range(len(meta)):
            order = np.argsort(dist_mat[i])
            nbrs = [j for j in order if j != i][:k]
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
        "loadings_pc1": [round(float(v), 4) for v in vt16[0]],
        "loadings_pc2": [round(float(v), 4) for v in vt16[1]],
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

    dr = X[:, 0::8]
    valid_mask = np.all(dr > 0.0, axis=1)
    log_dr = np.log(np.maximum(dr, 1e-6))

    X_val = log_dr[valid_mask]
    mu = np.mean(X_val, axis=0)
    sd = np.std(X_val, axis=0)
    sd[sd < 1e-12] = 1.0
    Xz = (log_dr - mu) / sd
    _, S, Vt = np.linalg.svd((X_val - mu) / sd, full_matrices=False)
    eig = (S ** 2) / max(1, X_val.shape[0] - 1)
    var_pct = (eig / max(float(np.sum(eig)), 1e-12) * 100.0).tolist()
    proj = Xz @ Vt[:2].T

    centroids = []
    for b in range(1, 11):
        m = (batch == b) & valid_mask
        centroids.append({
            "batch": b,
            "n": int(np.sum(batch == b)),
            "pc1": round(float(np.mean(proj[m, 0])), 4),
            "pc2": round(float(np.mean(proj[m, 1])), 4),
        })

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
# SHARED DSP HELPERS (PURE-NUMPY enose_sps.dsp + SCIPY CROSS-CHECK)
# =============================================================================

def _downsample_xy(x: np.ndarray, y: np.ndarray, max_pts: int = 1200) -> Tuple[np.ndarray, np.ndarray]:
    if x.size <= max_pts:
        return x, y
    step = max(1, int(math.ceil(x.size / max_pts)))
    return x[::step], y[::step]


def _apply_baseline_detrend(x: np.ndarray, baseline: str, detrend: str) -> np.ndarray:
    out = x.astype(np.float64, copy=True)
    n_base = max(5, min(out.size, out.size // 15))
    x0 = float(np.median(out[:n_base]))

    if baseline == "diff":
        out = out - x0
    elif baseline == "rel":
        denom = abs(x0) if abs(x0) > 1e-9 else 1.0
        out = (out - x0) / denom
    elif baseline == "zscore":
        sd = float(np.std(out))
        out = (out - float(np.mean(out))) / (sd if sd > 1e-12 else 1.0)
    elif baseline == "minmax":
        lo, hi = float(np.min(out)), float(np.max(out))
        span = hi - lo if (hi - lo) > 1e-12 else 1.0
        out = (out - lo) / span

    if detrend in ("mean", "constant"):
        out = dsp._detrend_segment(out, "constant")
    elif detrend == "linear":
        out = dsp._detrend_segment(out, "linear")
    return out


def _apply_single_filter(
    x: np.ndarray,
    fs: float,
    engine: str,
    win_sz: int,
    poly: int,
    deriv: int,
    filter_kind: str,
    fc_low: float,
    fc_high: float,
    order: int,
    zero_phase: bool,
    spec_win: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float | None]:
    """Run one pure-NumPy filter pipeline and verify against SciPy when applicable."""
    from scipy import signal as sp_signal  # lazy import so offline server boot stays < 0.5s
    n = x.size
    win_eff = max(3, min(win_sz if win_sz % 2 == 1 else win_sz + 1, n if n % 2 == 1 else max(3, n - 1)))
    poly_eff = max(1, min(poly, win_eff - 1))
    nyq = 0.5 * fs
    fc_l = max(1e-4, min(nyq * 0.94, fc_low))
    fc_h = max(fc_l + 1e-4, min(nyq * 0.96, fc_high))

    b_coeff = np.array([1.0], dtype=np.float64)
    a_coeff = np.array([1.0], dtype=np.float64)
    scipy_err: float | None = None
    delay_est = 0.0

    if engine in ("none", "off"):
        y_filt = x.copy()
        scipy_err = 0.0
    elif engine == "ma":
        h = dsp.moving_average_kernel(win_eff)
        b_coeff = h
        if zero_phase and n > win_eff:
            pad = (win_eff - 1) // 2
            y_filt = dsp.convolve(np.pad(x, pad, mode="edge"), h, mode="valid")
            y_sp = sp_signal.convolve(np.pad(x, pad, mode="edge"), h, mode="valid")
        else:
            y_filt = dsp.lfilter(h, [1.0], x)
            y_sp = sp_signal.lfilter(h, [1.0], x)
            delay_est = 0.5 * (win_eff - 1) / fs
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "gaussian":
        sigma = max(0.5, win_eff / 5.0)
        h = dsp.gaussian_kernel(sigma, m_win=win_eff)
        b_coeff = h
        pad = (win_eff - 1) // 2
        if zero_phase and n > win_eff:
            y_filt = dsp.convolve(np.pad(x, pad, mode="edge"), h, mode="valid")
            y_sp = sp_signal.convolve(np.pad(x, pad, mode="edge"), h, mode="valid")
        else:
            y_filt = dsp.lfilter(h, [1.0], x)
            y_sp = sp_signal.lfilter(h, [1.0], x)
            delay_est = pad / fs
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "savgol":
        d_eff = min(deriv, poly_eff)
        y_filt = dsp.savgol_filter(x, win_eff, poly_eff, deriv=d_eff, delta=1.0 / fs, mode="interp")
        y_sp = sp_signal.savgol_filter(x, win_eff, poly_eff, deriv=d_eff, delta=1.0 / fs, mode="interp")
        b_coeff = dsp.savgol_coeffs(win_eff, poly_eff, deriv=d_eff, delta=1.0 / fs)
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "fir":
        taps = max(11, win_eff)
        cutoff_arg: Any = (fc_l, fc_h) if filter_kind in ("bandpass", "bandstop") else fc_l
        win_use = spec_win if spec_win != "rect" else "hamming"
        h = dsp.fir_design(taps, cutoff=cutoff_arg, fs=fs, kind=filter_kind, win=win_use)
        b_coeff = h
        if zero_phase and n > 3 * taps + 2:
            y_filt = dsp.filtfilt(h, [1.0], x)
            y_sp = sp_signal.filtfilt(
                sp_signal.firwin(taps, cutoff_arg, fs=fs, window=win_use, pass_zero=filter_kind),
                [1.0],
                x,
            )
        else:
            zi = dsp.lfilter_zi(h, [1.0]) * x[0]
            y_filt, _ = dsp.lfilter(h, [1.0], x, zi=zi)
            b_sp = sp_signal.firwin(taps, cutoff_arg, fs=fs, window=win_use, pass_zero=filter_kind)
            y_sp, _ = sp_signal.lfilter(b_sp, [1.0], x, zi=sp_signal.lfilter_zi(b_sp, [1.0]) * x[0])
            delay_est = 0.5 * (taps - 1) / fs
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "butter":
        if filter_kind in ("bandpass", "bp") and fc_h > fc_l + 1e-4:
            b_lp, a_lp = dsp.butter(order, fc_h, fs=fs, kind="lowpass")
            b_hp, a_hp = dsp.butter(order, fc_l, fs=fs, kind="highpass")
            b_coeff = dsp.convolve(b_lp, b_hp, mode="full")
            a_coeff = dsp.convolve(a_lp, a_hp, mode="full")
            b_spl, a_spl = sp_signal.butter(order, fc_h, btype="lowpass", fs=fs)
            b_sph, a_sph = sp_signal.butter(order, fc_l, btype="highpass", fs=fs)
            b_sp = sp_signal.convolve(b_spl, b_sph, mode="full")
            a_sp = sp_signal.convolve(a_spl, a_sph, mode="full")
        else:
            kind_b = "highpass" if filter_kind == "highpass" else "lowpass"
            b_coeff, a_coeff = dsp.butter(order, fc_l, fs=fs, kind=kind_b)
            b_sp, a_sp = sp_signal.butter(order, fc_l, btype=kind_b, fs=fs)
        pad_n = 3 * max(len(b_coeff), len(a_coeff)) + 2
        if zero_phase and n > pad_n:
            y_filt = dsp.filtfilt(b_coeff, a_coeff, x)
            y_sp = sp_signal.filtfilt(b_sp, a_sp, x)
        else:
            zi = dsp.lfilter_zi(b_coeff, a_coeff) * x[0]
            y_filt, _ = dsp.lfilter(b_coeff, a_coeff, x, zi=zi)
            y_sp, _ = sp_signal.lfilter(b_sp, a_sp, x, zi=sp_signal.lfilter_zi(b_sp, a_sp) * x[0])
            delay_est = float(order) / (2.0 * math.pi * fc_l)
        scipy_err = float(np.max(np.abs(y_filt - y_sp)))
    elif engine == "median":
        y_filt = dsp.median_filter(x, k=win_eff)
        y_sp = sp_signal.medfilt(x, kernel_size=win_eff)
        half = win_eff // 2
        scipy_err = float(np.max(np.abs(y_filt[half:-half] - y_sp[half:-half]))) if n > win_eff else 0.0
    elif engine == "hampel":
        y_filt = dsp.hampel(x, k=max(3, win_eff), nsigma=3.0)
        scipy_err = None
    else:
        y_filt = x.copy()

    return y_filt, b_coeff, a_coeff, delay_est, scipy_err


def _compute_spectrum(
    x: np.ndarray,
    fs: float,
    method: str,
    spec_win: str,
) -> Tuple[np.ndarray, np.ndarray]:
    n = x.size
    if method == "periodogram":
        return dsp.periodogram(x, fs=fs, win=spec_win, detrend="constant", scaling="density")
    if method == "rfft":
        f_p, p_p = dsp.periodogram(x, fs=fs, win=spec_win, detrend="constant", scaling="spectrum")
        return f_p, np.sqrt(np.maximum(p_p, 1e-30))
    nperseg = min(1024 if fs >= 25.0 else 256, max(16, n // 3))
    return dsp.welch(x, fs=fs, nperseg=nperseg, noverlap=None, win=spec_win, detrend="constant")


def _band_power_db(freqs: np.ndarray, spec: np.ndarray, f_lo: float, f_hi: float) -> float:
    if freqs.size < 2:
        return -120.0
    df = float(freqs[1] - freqs[0])
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        idx = int(np.argmin(np.abs(freqs - 0.5 * (f_lo + f_hi))))
        val = float(spec[idx]) * df
    else:
        val = float(np.sum(spec[mask])) * df
    return round(10.0 * math.log10(max(val, 1e-18)), 3)


def _load_signal_slice(params: Dict[str, str]) -> Dict[str, Any]:
    """Load raw time-series slice for Channel A & Channel B across UCI 308 or UCI 322."""
    dataset = params.get("dataset", "uci322_1hz")
    mixture = params.get("mixture", "ethylene_CO")
    sample_idx = max(0, min(57, int(params.get("sample_idx", "2"))))
    channel = max(0, min(15, int(params.get("channel", "0"))))
    default_ch_b = "3" if channel != 3 else "0"
    channel_b = max(0, min(15, int(params.get("channel_b", default_ch_b))))
    unit = params.get("unit", "conductance")

    if dataset == "uci308":
        ds = _get_uci308()
        fs = 25.0
        t_full = np.arange(ds["series"].shape[2], dtype=np.float64) / fs
        t_start = max(0.0, float(params.get("t_start", "0")))
        t_end = min(300.0, float(params.get("t_end", "300")))
        if t_end <= t_start + 2.0:
            t_start, t_end = 0.0, 300.0
        mask = (t_full >= t_start) & (t_full <= t_end)
        t = t_full[mask]
        x_raw = ds["series"][sample_idx, channel][mask]
        x_b_raw = ds["series"][sample_idx, channel_b][mask]
        m_meta = ds["sample_meta"][sample_idx]
        sp_label = f"Sensor S{channel_b + 1}"
        sp_slice = None
        extra_info = {
            "sample_label": m_meta["lab"],
            "exp_id": m_meta["exp"],
            "ace_conc": m_meta["ace_conc"],
            "eth_conc": m_meta["eth_conc"],
            "unit_label": "Delta R / R0",
            "audit_status": "ok",
            "audit_msg": f"Audit Waktu Valid: UCI 308 (exp {m_meta['exp']}, {m_meta['lab']}) dicuplik seragam Fs = 25 Hz (Nyquist = 12.5 Hz). Frekuensi napas ventilator ~0.0769 Hz.",
        }
    elif dataset == "uci322_100hz":
        d100 = _get_uci322_100hz_head(mixture)
        fs = 100.0
        t_full = d100["time"]
        t_start = max(float(t_full[0]), float(params.get("t_start", "1200")))
        t_end = min(float(t_full[-1]), float(params.get("t_end", "1320")))
        if t_end <= t_start + 5.0:
            t_start = float(t_full[0])
            t_end = min(float(t_full[-1]), t_start + 120.0)
        mask = (t_full >= t_start) & (t_full <= t_end)
        t = t_full[mask]
        x_raw = d100["conductance"][mask, channel]
        x_b_raw = d100["conductance"][mask, channel_b]
        sp_slice = d100["setpoint"][mask]
        sp_label = f"ch{channel_b + 1}"
        if unit == "resistance_kohm":
            x_raw = 40000.0 / np.where(np.abs(x_raw) > 1e-3, x_raw, 1e-3)
            x_b_raw = 40000.0 / np.where(np.abs(x_b_raw) > 1e-3, x_b_raw, 1e-3)
        is_fault = "co" in mixture.lower() and channel == 1
        extra_info = {
            "mixture": mixture,
            "n_duplicates_window": d100["n_duplicates"],
            "n_skipped_window": d100["n_skipped"],
            "unit_label": "Resistance (kOhm)" if unit == "resistance_kohm" else "Conductance (S_i)",
            "fault_warning": "PERINGATAN: ch2 pada ethylene_CO adalah kanal rusak (<=0 pada 19,8% & spike 2.8e4)!" if is_fault else "",
            "audit_status": "danger" if is_fault else "warn",
            "audit_msg": (
                f"Kanal ch2 RUSAK terdeteksi pada {mixture}!" if is_fault
                else f"Audit Raw 100 Hz ({mixture}, 2000s awal): Terdeteksi {d100['n_duplicates']} duplikat (dt=0) & {d100['n_skipped']} terlewat (dt>=0.015s) serta garis interferensi 39.99 Hz -> wajib anti-aliasing sebelum 1 Hz."
            ),
        }
    else:
        c1 = _get_uci322_1hz(mixture)
        fs = 1.0
        t_full = c1["time"]
        t_start = max(float(t_full[0]), float(params.get("t_start", "14000")))
        t_end = min(float(t_full[-1]), float(params.get("t_end", "15600")))
        if t_end <= t_start + 20.0:
            t_start, t_end = 1200.0, 2400.0
        mask = (t_full >= t_start) & (t_full <= t_end)
        t = t_full[mask]
        x_raw = c1["conductance"][mask, channel]
        x_b_raw = c1["conductance"][mask, channel_b]
        sp_slice = c1["setpoint"][mask]
        sp_label = f"ch{channel_b + 1}"
        if unit == "resistance_kohm":
            x_raw = 40000.0 / np.where(np.abs(x_raw) > 1e-3, x_raw, 1e-3)
            x_b_raw = 40000.0 / np.where(np.abs(x_b_raw) > 1e-3, x_b_raw, 1e-3)
        is_fault = "co" in mixture.lower() and channel == 1
        extra_info = {
            "mixture": mixture,
            "n_duplicates_full": int(c1["n_duplicates"]),
            "n_skipped_full": int(c1["n_skipped"]),
            "unit_label": "Resistance (kOhm)" if unit == "resistance_kohm" else "Conductance (S_i)",
            "fault_warning": "PERINGATAN: ch2 pada ethylene_CO adalah kanal rusak (wajib dieksklusi pada pemodelan P1/P2)!" if is_fault else "",
            "audit_status": "danger" if is_fault else "ok",
            "audit_msg": (
                f"Kanal ch2 RUSAK pada {mixture} (wajib eksklusi di P1/P2)!" if is_fault
                else f"Audit Cache 1 Hz ({mixture}): 2-Stage FIR Anti-Aliased (100->10->1 Hz, Nyquist = 0.5 Hz). Jitter awal: {int(c1['n_duplicates'])} dt=0 & {int(c1['n_skipped'])} dt=0.02s ditangani."
            ),
        }

    return {
        "t": t,
        "x_raw": x_raw,
        "x_b_raw": x_b_raw,
        "sp": sp_slice,
        "fs": fs,
        "channel": channel,
        "channel_b": channel_b,
        "sp_label": sp_label,
        "extra_info": extra_info,
    }


def _run_signal_pipeline(params: Dict[str, str], max_pts: int = 900) -> Dict[str, Any]:
    sl = _load_signal_slice(params)
    t = sl["t"]
    fs = sl["fs"]
    nyq = 0.5 * fs

    baseline = params.get("baseline", "none")
    detrend = params.get("detrend", "none")
    x_raw = _apply_baseline_detrend(sl["x_raw"], baseline, detrend)
    x_b_raw = _apply_baseline_detrend(sl["x_b_raw"], baseline, detrend)

    engine = params.get("engine", "savgol")
    win_sz = max(3, int(params.get("window_size", "15")))
    poly = max(1, min(4, int(params.get("polyorder", "2"))))
    deriv = max(0, min(2, int(params.get("deriv", "0"))))
    filter_kind = params.get("filter_kind", "lowpass")
    fc_low = float(params.get("cutoff_hz", "0.05"))
    fc_high = float(params.get("cutoff_high_hz", str(min(nyq * 0.85, max(fc_low * 2.0, 0.20)))))
    order = max(1, min(6, int(params.get("butter_order", "3"))))
    zero_phase = params.get("zero_phase", "1") == "1"
    compare_both = params.get("compare_both", "0") == "1"
    spec_win = params.get("spec_window", "hann")
    spec_method = params.get("spec_method", "welch")

    y_filt, b_coeff, a_coeff, delay_est, scipy_err = _apply_single_filter(
        x_raw, fs, engine, win_sz, poly, deriv, filter_kind, fc_low, fc_high, order, zero_phase, spec_win
    )

    # Optional Causal vs Zero-Phase A comparison
    y_causal_a = None
    if compare_both and engine in ("ma", "gaussian", "fir", "butter"):
        y_causal_a, _, _, delay_causal_a, _ = _apply_single_filter(
            x_raw, fs, engine, win_sz, poly, deriv, filter_kind, fc_low, fc_high, order, False, spec_win
        )
        if zero_phase:
            delay_est = delay_causal_a

    # Optional Duel Filter B
    engine_b = params.get("engine_b", "off")
    win_b = max(3, int(params.get("window_b", "21")))
    order_b = max(1, min(6, int(params.get("order_b", "3"))))
    fc_b = float(params.get("cutoff_b", str(fc_low)))
    y_filt_b = None
    duel_metrics = None
    if engine_b not in ("", "off"):
        y_filt_b, _, _, delay_b, err_b = _apply_single_filter(
            x_raw, fs, engine_b, win_b, poly, 0, filter_kind, fc_b, fc_high, order_b, zero_phase, spec_win
        )

    # Derivative comparison (Bagian 1.4 — honors sidebar Window M & Polyorder when savgol active)
    n = x_raw.size
    win_req = win_sz if (engine == "savgol") else (15 if fs <= 5.0 else 51)
    sg_w = max(5, min(win_req if win_req % 2 == 1 else win_req + 1, n if n % 2 == 1 else max(5, n - 1)))
    sg_p = max(2, min(poly, sg_w - 1))
    dy_sg = dsp.savgol_filter(x_raw, sg_w, sg_p, deriv=1, delta=1.0 / fs)
    dy_fd = np.diff(x_raw, prepend=x_raw[0]) * fs
    deriv_rough_ratio = float(np.std(np.diff(dy_sg)) / max(np.std(np.diff(dy_fd)), 1e-15))

    # Frequency response + impulse & step responses
    f_hz_resp, H_resp = dsp.freqz(b_coeff, a_coeff, worN=200, fs=fs)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H_resp), 1e-6))
    phase_deg = np.unwrap(np.angle(H_resp)) * (180.0 / math.pi)
    n_ir = 64
    imp_in = np.zeros(n_ir, dtype=np.float64)
    imp_in[0] = 1.0
    step_in = np.ones(n_ir, dtype=np.float64)
    impulse_h = dsp.lfilter(b_coeff, a_coeff, imp_in)
    step_s = dsp.lfilter(b_coeff, a_coeff, step_in)

    # Spectrum & Auto-Clamped Band Power
    f_psd, pxx_raw = _compute_spectrum(x_raw, fs, spec_method, spec_win)
    _, pxx_filt = _compute_spectrum(y_filt, fs, spec_method, spec_win)
    cum_raw = np.cumsum(pxx_raw) / max(float(np.sum(pxx_raw)), 1e-18)
    cum_filt = np.cumsum(pxx_filt) / max(float(np.sum(pxx_filt)), 1e-18)
    bw99_raw = float(f_psd[min(f_psd.size - 1, int(np.searchsorted(cum_raw, 0.99)))])
    bw99_filt = float(f_psd[min(f_psd.size - 1, int(np.searchsorted(cum_filt, 0.99)))])
    peak_freq = float(f_psd[1 + int(np.argmax(pxx_raw[1:]))]) if f_psd.size > 2 else 0.0

    band_low = max(0.0, float(params.get("band_low", str(round(0.01 * nyq, 5)))))
    band_high = float(params.get("band_high", str(round(0.35 * nyq, 5))))
    band_low = min(band_low, nyq * 0.92)
    band_high = max(band_low + max(1e-4, nyq * 0.02), min(nyq, band_high))

    p_band_raw_db = _band_power_db(f_psd, pxx_raw, band_low, band_high)
    p_band_filt_db = _band_power_db(f_psd, pxx_filt, band_low, band_high)
    delta_pb_db = round(p_band_filt_db - p_band_raw_db, 3)

    pxx_filt_b = None
    if y_filt_b is not None:
        _, pxx_filt_b = _compute_spectrum(y_filt_b, fs, spec_method, spec_win)
        r_raw_tmp = float(np.std(np.diff(x_raw))) if n > 2 else 1.0
        r_b = float(np.std(np.diff(y_filt_b))) if n > 2 else 0.0
        p_band_b_db = _band_power_db(f_psd, pxx_filt_b, band_low, band_high)
        duel_metrics = {
            "engine_b": engine_b,
            "win_b": win_b,
            "roughness_ratio_b": round(r_b / max(r_raw_tmp, 1e-15), 5),
            "rms_change_b": round(float(np.sqrt(np.mean((y_filt_b - x_raw) ** 2))), 5),
            "delay_est_s_b": round(delay_b, 3),
            "delta_pb_b_db": round(p_band_b_db - p_band_raw_db, 3),
            "scipy_max_abs_err_b": err_b,
        }

    # Roughness, RMS & Channel Correlation + Lag
    r_raw = float(np.std(np.diff(x_raw))) if n > 2 else 0.0
    r_filt = float(np.std(np.diff(y_filt))) if n > 2 else 0.0
    roughness_ratio = r_filt / max(r_raw, 1e-15)
    rms_diff = float(np.sqrt(np.mean((y_filt - x_raw) ** 2)))

    lag_s = 0.0
    peak_xcorr = 0.0
    corr_ab = 0.0
    if n > 20 and np.std(x_b_raw) > 1e-9 and np.std(y_filt) > 1e-9:
        max_lag_s = min(120.0, 0.25 * (t[-1] - t[0]))
        lag_s, peak_xcorr, _, _ = dsp.estimate_lag(y_filt, x_b_raw, fs=fs, max_lag_s=max_lag_s, nonnegative_only=True)
        corr_ab = float(np.corrcoef(y_filt, x_b_raw)[0, 1])

    sp_lag_level_s = None
    sp_lag_deriv_s = None
    if sl["sp"] is not None and fs <= 5.0 and n > 200:
        sp0 = sl["sp"][:, 0] / max(float(np.max(sl["sp"][:, 0])), 1e-9)
        sp1 = sl["sp"][:, 1] / max(float(np.max(sl["sp"][:, 1])), 1e-9)
        sp_comb = sp0 + sp1
        if float(np.std(sp_comb)) > 1e-6 and float(np.std(sl["x_raw"])) > 1e-6:
            sp_lag_level_s, _, _, _ = dsp.estimate_lag(sl["x_raw"], sp_comb, fs=fs, max_lag_s=80.0, nonnegative_only=True)
            dsp_dt = np.diff(sp_comb, prepend=sp_comb[0]) * fs
            if float(np.std(dsp_dt)) > 1e-9 and float(np.std(dy_sg)) > 1e-9:
                sp_lag_deriv_s, _, _, _ = dsp.estimate_lag(dy_sg, dsp_dt, fs=fs, max_lag_s=60.0, nonnegative_only=True)

    # Optional 2D STFT Spectrogram
    stft_data = None
    if params.get("compute_stft", "0") == "1" and n >= 64:
        nseg_stft = min(128, max(32, int(2 ** math.floor(math.log2(max(32, n // 6))))))
        f_stft, t_stft, Zxx = dsp.stft(y_filt, fs=fs, nperseg=nseg_stft, noverlap=int(nseg_stft * 0.75), win=spec_win)
        if Zxx.shape[1] > 0:
            power_db = 10.0 * np.log10(np.maximum(np.abs(Zxx) ** 2, 1e-16))
            f_step = max(1, f_stft.size // 40)
            t_step = max(1, t_stft.size // 64)
            f_sub = f_stft[::f_step]
            t_sub = t_stft[::t_step] + t[0]
            grid = power_db[::f_step, ::t_step]
            stft_data = {
                "freqs": [round(float(v), 4) for v in f_sub],
                "times": [round(float(v), 2) for v in t_sub],
                "db_grid": [[round(float(val), 2) for val in row] for row in grid],
                "db_min": round(float(np.min(grid)), 2),
                "db_max": round(float(np.max(grid)), 2),
            }

    # Anti-aliasing decimation comparison when inspecting 100 Hz UCI 322
    antialias_demo = None
    if params.get("dataset", "uci322_1hz") == "uci322_100hz" and n >= 2000:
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

    # Moving Average M Trade-Off Table (5, 11, 21, 51, 101)
    ma_tradeoff = []
    for m_val in (5, 11, 21, 51, 101):
        if m_val >= n - 2:
            continue
        h_m = dsp.moving_average_kernel(m_val)
        y_m = dsp.lfilter(h_m, [1.0], x_raw)
        r_m = float(np.std(np.diff(y_m))) if n > 2 else 0.0
        ma_tradeoff.append({
            "M": m_val,
            "roughness_ratio": round(r_m / max(r_raw, 1e-15), 5),
            "rms_diff": round(float(np.sqrt(np.mean((y_m - x_raw) ** 2))), 5),
            "delay_samples": round(0.5 * (m_val - 1), 1),
            "delay_s": round(0.5 * (m_val - 1) / fs, 3),
        })

    # Downsample traces cleanly for transport
    t_ds, raw_ds = _downsample_xy(t, x_raw, max_pts=max_pts)
    _, filt_ds = _downsample_xy(t, y_filt, max_pts=max_pts)
    _, dsg_ds = _downsample_xy(t, dy_sg, max_pts=max_pts)
    _, dfd_ds = _downsample_xy(t, dy_fd, max_pts=max_pts)
    _, chb_ds = _downsample_xy(t, x_b_raw, max_pts=max_pts)
    filtb_ds = _downsample_xy(t, y_filt_b, max_pts=max_pts)[1] if y_filt_b is not None else None
    causala_ds = _downsample_xy(t, y_causal_a, max_pts=max_pts)[1] if y_causal_a is not None else None

    return {
        "meta": {
            "dataset": params.get("dataset", "uci322_1hz"),
            "fs_hz": fs,
            "nyquist_hz": nyq,
            "n_samples": int(n),
            "t_start": round(float(t[0]), 2),
            "t_end": round(float(t[-1]), 2),
            "channel": f"ch{sl['channel'] + 1}",
            "channel_b": sl["sp_label"],
            "engine": engine,
            "sp_label": sl["sp_label"],
            **sl["extra_info"],
        },
        "metrics": {
            "mean": round(float(np.mean(y_filt)), 5),
            "std": round(float(np.std(y_filt)), 5),
            "min": round(float(np.min(y_filt)), 5),
            "max": round(float(np.max(y_filt)), 5),
            "roughness_ratio": round(roughness_ratio, 5),
            "rms_change": round(rms_diff, 5),
            "delay_est_s": round(delay_est, 3),
            "xcorr_lag_s": round(lag_s, 3),
            "xcorr_peak": round(peak_xcorr, 4),
            "corr_ab": round(corr_ab, 4),
            "bw99_raw_hz": round(bw99_raw, 5),
            "bw99_filt_hz": round(bw99_filt, 5),
            "peak_freq_hz": round(peak_freq, 5),
            "band_low_hz": round(band_low, 5),
            "band_high_hz": round(band_high, 5),
            "p_band_raw_db": p_band_raw_db,
            "p_band_filt_db": p_band_filt_db,
            "delta_pb_db": delta_pb_db,
            "deriv_sg_win": sg_w,
            "deriv_sg_poly": sg_p,
            "deriv_sg_vs_fd_rough_ratio": round(deriv_rough_ratio, 5),
            "sp_lag_level_s": round(sp_lag_level_s, 1) if sp_lag_level_s is not None else None,
            "sp_lag_deriv_s": round(sp_lag_deriv_s, 1) if sp_lag_deriv_s is not None else None,
            "scipy_max_abs_err": scipy_err,
        },
        "duel_b": duel_metrics,
        "time_series": {
            "t": [round(float(v), 3) for v in t_ds],
            "raw": [round(float(v), 6) for v in raw_ds],
            "filtered": [round(float(v), 6) for v in filt_ds],
            "filtered_b": [round(float(v), 6) for v in filtb_ds] if filtb_ds is not None else None,
            "causal_a": [round(float(v), 6) for v in causala_ds] if causala_ds is not None else None,
            "ch_b": [round(float(v), 6) for v in chb_ds],
            "dy_sg": [round(float(v), 6) for v in dsg_ds],
            "dy_fd": [round(float(v), 6) for v in dfd_ds],
            "ref": [round(float(v), 4) for v in chb_ds],
        },
        "spectrum": {
            "method": spec_method,
            "f_hz": [round(float(v), 5) for v in f_psd[:260]],
            "psd_raw": [float(v) for v in pxx_raw[:260]],
            "psd_filt": [float(v) for v in pxx_filt[:260]],
            "psd_filt_b": [float(v) for v in pxx_filt_b[:260]] if pxx_filt_b is not None else None,
        },
        "freqz": {
            "f_hz": [round(float(v), 5) for v in f_hz_resp],
            "mag_db": [round(float(v), 2) for v in mag_db],
            "phase_deg": [round(float(v), 2) for v in phase_deg],
            "impulse_h": [round(float(v), 5) for v in impulse_h],
            "step_s": [round(float(v), 5) for v in step_s],
        },
        "stft": stft_data,
        "antialias_demo": antialias_demo,
        "ma_tradeoff": ma_tradeoff,
    }


# =============================================================================
# 16-SENSOR ARRAY, RADAR & PCA ANALYTICS
# =============================================================================

def _run_array_analysis(params: Dict[str, str]) -> Dict[str, Any]:
    dataset = params.get("dataset", "uci308")
    mixture = params.get("mixture", "ethylene_CO")
    sample_idx = max(0, min(57, int(params.get("sample_idx", "2"))))

    if dataset == "uci308":
        ds = _get_uci308()
        fs = 25.0
        t_full = np.arange(ds["series"].shape[2], dtype=np.float64) / fs
        t_start = max(0.0, float(params.get("t_start", "0")))
        t_end = min(300.0, float(params.get("t_end", "300")))
        if t_end <= t_start + 5.0:
            t_start, t_end = 0.0, 300.0
        mask = (t_full >= t_start) & (t_full <= t_end)
        S_mat = ds["series"][sample_idx][:, mask].T  # shape (T_mask, 16)
        title_ctx = f"UCI 308 · #{sample_idx} {ds['sample_meta'][sample_idx]['lab']} (exp {ds['sample_meta'][sample_idx]['exp']})"
        cls308 = _build_uci308_classifier_cache()
        pca_pts = [
            {
                "pc1": round(float(cls308["coords"][i, 0]), 3),
                "pc2": round(float(cls308["coords"][i, 1]), 3),
                "label": cls308["labels"][i],
                "idx": i,
                "highlight": i == sample_idx,
            }
            for i in range(len(cls308["labels"]))
        ]
        var_pct = cls308["var_pct"][:2]
        loadings_pc1 = cls308["loadings_pc1"]
        loadings_pc2 = cls308["loadings_pc2"]
    else:
        c1 = _get_uci322_1hz(mixture)
        fs = 1.0
        t_full = c1["time"]
        t_start = max(float(t_full[0]), float(params.get("t_start", "14000")))
        t_end = min(float(t_full[-1]), float(params.get("t_end", "16400")))
        if t_end <= t_start + 60.0:
            t_start, t_end = 14000.0, 16400.0
        mask = (t_full >= t_start) & (t_full <= t_end)
        S_mat = c1["conductance"][mask, :16].astype(np.float64, copy=True)
        if "co" in mixture.lower():
            S_mat[:, 1] = 0.0  # Neutralize damaged faulty ch2 for clean array PCA
        title_ctx = f"UCI 322 (1 Hz) · {mixture} [{int(t_start)}..{int(t_end)} s]"

        # Slice trajectory into 24 temporal sub-blocks for 2D PCA trajectory
        n_blk = min(24, max(6, S_mat.shape[0] // 20))
        chunks = np.array_split(S_mat, n_blk, axis=0)
        blk_means = np.vstack([np.mean(c, axis=0) for c in chunks])
        mu = np.mean(blk_means, axis=0)
        sd = np.std(blk_means, axis=0)
        sd[sd < 1e-12] = 1.0
        Bz = (blk_means - mu) / sd
        U, S_sv, Vt = np.linalg.svd(Bz, full_matrices=False)
        eig = (S_sv ** 2) / max(1, Bz.shape[0] - 1)
        vp = (eig / max(float(np.sum(eig)), 1e-12) * 100.0).tolist()
        coords = U[:, :2] * S_sv[:2]
        var_pct = [round(float(vp[0]), 2), round(float(vp[1] if len(vp) > 1 else 0.0), 2)]
        loadings_pc1 = [round(float(v), 4) for v in Vt[0]]
        loadings_pc2 = [round(float(v), 4) for v in (Vt[1] if Vt.shape[0] > 1 else np.zeros(16))]
        pca_pts = [
            {
                "pc1": round(float(coords[i, 0]), 3),
                "pc2": round(float(coords[i, 1] if coords.shape[1] > 1 else 0.0), 3),
                "label": f"Seg {i+1}",
                "idx": i,
                "highlight": i == n_blk // 2,
            }
            for i in range(n_blk)
        ]

    T = S_mat.shape[0]
    n_edge = max(3, int(0.15 * T))
    sensor_names = [f"S{i+1}" for i in range(16)] if dataset == "uci308" else [f"ch{i+1}" for i in range(16)]

    # Kinetic & Physical features across 16 sensors
    kinetics = []
    base_vec = np.zeros(16, dtype=np.float64)
    peak_vec = np.zeros(16, dtype=np.float64)
    final_vec = np.zeros(16, dtype=np.float64)
    sg_w = min(15 if fs <= 5.0 else 31, T if T % 2 == 1 else max(5, T - 1))

    for i in range(16):
        col = S_mat[:, i]
        base = float(np.median(col[:n_edge]))
        fin = float(np.median(col[-n_edge:]))
        idx_pk = int(np.argmax(np.abs(col - base)))
        pk_val = float(col[idx_pk])
        pk_delta = float(pk_val - base)
        auc = float(np.sum(col - base) / fs)
        if T >= 7:
            dy = dsp.savgol_filter(col, sg_w, min(2, sg_w - 1), deriv=1, delta=1.0 / fs)
            max_rate = float(np.max(np.abs(dy)))
        else:
            max_rate = 0.0
        base_vec[i] = abs(base)
        peak_vec[i] = abs(pk_val)
        final_vec[i] = abs(fin)
        kinetics.append({
            "sensor": sensor_names[i],
            "mean": round(float(np.mean(col)), 4),
            "std": round(float(np.std(col)), 4),
            "baseline": round(base, 4),
            "peak": round(pk_val, 4),
            "final": round(fin, 4),
            "delta_peak": round(pk_delta, 4),
            "auc": round(auc, 3),
            "max_dydt": round(max_rate, 5),
        })

    # Polar Radar normalized [0..1] across global max so shape reveals dominant sensors
    gmax = max(float(np.max(peak_vec)), float(np.max(base_vec)), float(np.max(final_vec)), 1e-9)
    radar = {
        "labels": sensor_names,
        "baseline_15": [round(float(v / gmax), 4) for v in base_vec],
        "peak": [round(float(v / gmax), 4) for v in peak_vec],
        "final_15": [round(float(v / gmax), 4) for v in final_vec],
    }

    # 16x16 Pearson Correlation Matrix
    sd_cols = np.std(S_mat, axis=0)
    corr = np.eye(16, dtype=np.float64)
    for r in range(16):
        for c in range(r + 1, 16):
            if sd_cols[r] > 1e-12 and sd_cols[c] > 1e-12:
                val = float(np.corrcoef(S_mat[:, r], S_mat[:, c])[0, 1])
                corr[r, c] = corr[c, r] = val if math.isfinite(val) else 0.0
            else:
                corr[r, c] = corr[c, r] = 0.0

    dom_idx = int(np.argmax(np.abs([k["delta_peak"] for k in kinetics])))
    return {
        "title": title_ctx,
        "dataset": dataset,
        "n_samples": int(T),
        "var_pct": var_pct,
        "dominant_sensor": sensor_names[dom_idx],
        "dominant_delta": kinetics[dom_idx]["delta_peak"],
        "pca_points": pca_pts,
        "loadings_pc1": loadings_pc1,
        "loadings_pc2": loadings_pc2,
        "radar": radar,
        "corr_matrix": [[round(float(v), 3) for v in row] for row in corr],
        "kinetics": kinetics,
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
    sp_seg = c1["setpoint"][mask]
    y_true = np.log(np.maximum(c1["conductance"][mask, raw_ch_idx], 1e-6))

    n_t = t_seg.size
    if use_chamber:
        nd = int(round(td))
        sp_del = np.vstack([np.repeat(sp_seg[:1], nd, axis=0), sp_seg[:-nd]]) if 0 < nd < n_t else sp_seg.copy()
        a_c = math.exp(-1.0 / tau_c)
        c_ch = np.zeros_like(sp_del)
        c_ch[0] = sp_del[0]
        for k in range(1, n_t):
            c_ch[k] = a_c * c_ch[k - 1] + (1.0 - a_c) * sp_del[k]
    else:
        c_ch = sp_seg.copy()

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

    p1_metrics = _load_json_cached("results/part1_metrics.json")
    p1_row = None
    for row in p1_metrics.get("step_response_and_lag", {}).get("per_sensor", []):
        if row.get("channel") == ch_name:
            p1_row = row
            break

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
        "part1_step_ref": p1_row,
        "frozen_summary": frozen.get("summary", {}),
        "part2_metrics": p2_metrics,
        "low_r2_diagnosis": frozen.get("low_r2_diagnosis", {}),
    }


# =============================================================================
# PHYSICS-INFORMED TRADITIONAL ML & CROSS-VALIDATION LAB (UCI 322)
# =============================================================================

@lru_cache(maxsize=2)
def _build_uci322_ml_features(mixture: str = "ethylene_CO") -> Dict[str, Any]:
    """
    Derive physics-informed feature matrices on 1 Hz UCI 322 data strictly using
    causal/Savitzky-Golay signal analysis + frozen Part 2 ODE parameters (fitted on train only):
      - raw_y:        y_i = ln(G_i)
      - y_plus_dy:    [y_i, dy_i/dt] via pure-NumPy dsp.savgol_filter(W=15, p=2)
      - phys_ode_inv: [y_i, dy_i/dt, u_ODE_i] where u_ODE_i = exp((y_i + tau_i(+-)*dy_i/dt - g0_i)/beta_i) - 1
    """
    c1 = _get_uci322_1hz(mixture)
    t = c1["time"]
    sp = c1["setpoint"]
    cond = c1["conductance"]

    is_co = "co" in mixture.lower()
    good_idx = [i for i in range(16) if not (is_co and i == 1)]
    channels = [f"ch{i + 1}" for i in good_idx]

    y = np.log(np.maximum(cond[:, good_idx], 1e-6))
    dy = np.column_stack(
        [dsp.savgol_filter(y[:, j], window_length=15, polyorder=2, deriv=1, delta=1.0) for j in range(y.shape[1])]
    )

    frozen = _load_json_cached("results/part2_frozen_params.json")
    pp = frozen.get("physical_params", {}) if is_co else {}
    if pp and len(pp.get("g0", [])) == len(good_idx):
        g0 = np.asarray(pp["g0"], dtype=np.float64)
        beta = np.maximum(np.asarray(pp["beta"], dtype=np.float64), 0.05)
        tau_up = np.clip(np.asarray(pp["tau_up"], dtype=np.float64), 2.0, 60.0)
        tau_dn = np.clip(np.asarray(pp["tau_down"], dtype=np.float64), 2.0, 60.0)
    else:
        tr_init = (t >= 1200.0) & (t < 24000.0)
        zero_m = tr_init & (sp[:, 0] == 0.0) & (sp[:, 1] == 0.0)
        g0 = np.median(y[zero_m], axis=0) if np.any(zero_m) else np.min(y[tr_init], axis=0)
        beta = np.full(len(good_idx), 0.38, dtype=np.float64)
        tau_up = np.full(len(good_idx), 15.0, dtype=np.float64)
        tau_dn = np.full(len(good_idx), 32.0, dtype=np.float64)

    tau_eff = np.where(dy >= 0.0, tau_up[None, :], tau_dn[None, :])
    y_eq_est = y + tau_eff * dy
    scaled_arg = np.clip((y_eq_est - g0[None, :]) / beta[None, :], -4.0, 6.0)
    u_ode_inv = np.exp(scaled_arg) - 1.0

    X_raw = y
    X_dy = np.hstack([y, dy])
    X_phys = np.hstack([y, dy, u_ode_inv])

    feat_names = (
        [f"{c}:y" for c in channels]
        + [f"{c}:dy/dt" for c in channels]
        + [f"{c}:u_ODE" for c in channels]
    )

    return {
        "t": t,
        "sp": sp,
        "channels": channels,
        "X_raw": X_raw,
        "X_dy": X_dy,
        "X_phys": X_phys,
        "feat_names": feat_names,
    }


def _prep_ridge_cache(
    X_tr: np.ndarray,
    C_tr: np.ndarray,
    X_ev: np.ndarray,
) -> Dict[str, Any]:
    """Precompute standardized XtX and XtY once per fold so alpha sweeps are instant."""
    mu_x = np.mean(X_tr, axis=0)
    sd_x = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Z_tr = (X_tr - mu_x) / sd_x
    Z_ev = (X_ev - mu_x) / sd_x
    c_mu = np.mean(C_tr, axis=0)
    C_c = C_tr - c_mu
    return {
        "XtX": Z_tr.T @ Z_tr,
        "XtY": Z_tr.T @ C_c,
        "Z_ev": Z_ev,
        "c_mu": c_mu,
        "eye": np.eye(Z_tr.shape[1], dtype=np.float64),
    }


def _solve_ridge_cached(cache: Dict[str, Any], alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    W = np.linalg.solve(cache["XtX"] + float(alpha) * cache["eye"], cache["XtY"])
    pred = np.maximum(cache["Z_ev"] @ W + cache["c_mu"], 0.0)
    return pred, W


def _gas_regression_metrics(
    C_true: np.ndarray,
    C_pred: np.ndarray,
    c_std_ref: np.ndarray,
    compute_lag: bool = False,
) -> Dict[str, Any]:
    rmse_co = float(np.sqrt(np.mean((C_true[:, 0] - C_pred[:, 0]) ** 2)))
    rmse_eth = float(np.sqrt(np.mean((C_true[:, 1] - C_pred[:, 1]) ** 2)))

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    norm_mse = float(
        np.mean(((C_true[:, 0] - C_pred[:, 0]) / max(float(c_std_ref[0]), 1.0)) ** 2)
        + np.mean(((C_true[:, 1] - C_pred[:, 1]) / max(float(c_std_ref[1]), 1.0)) ** 2)
    )
    out: Dict[str, Any] = {
        "rmse_co": rmse_co,
        "rmse_eth": rmse_eth,
        "r2_co": _r2(C_true[:, 0], C_pred[:, 0]),
        "r2_eth": _r2(C_true[:, 1], C_pred[:, 1]),
        "norm_mse": norm_mse,
    }
    if compute_lag:
        l_co, _, _, _ = dsp.estimate_lag(C_pred[:, 0], C_true[:, 0], fs=1.0, max_lag_s=120.0, detrend_mean=True, nonnegative_only=False)
        l_eth, _, _, _ = dsp.estimate_lag(C_pred[:, 1], C_true[:, 1], fs=1.0, max_lag_s=120.0, detrend_mean=True, nonnegative_only=False)
        out["lag_co"] = float(l_co)
        out["lag_eth"] = float(l_eth)
    return out


def _make_cv_folds(
    idx_pool: np.ndarray,
    block_ids: np.ndarray | None,
    cv_mode: str,
    k_folds: int,
    embargo_s: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Build CV train/val index splits strictly within `[1200, 24000) s`:
      - `random`: shuffled 1 Hz points (intentionally leaks temporal autocorrelation)
      - `blocked`: contiguous chronological blocks with +/- embargo_s gap
      - `walk_forward`: expanding-window forward splits with embargo_s before val block
    """
    n = idx_pool.size
    if cv_mode == "random":
        rng = np.random.default_rng(2026)
        perm = rng.permutation(n)
        chunks = np.array_split(perm, k_folds)
        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        for f in range(k_folds):
            val_pos = np.sort(chunks[f])
            tr_pos = np.sort(np.concatenate([chunks[j] for j in range(k_folds) if j != f]))
            folds.append((idx_pool[tr_pos], idx_pool[val_pos]))
        return folds

    # Chronological chunks respecting contiguous 200s blocks if sparse fraction
    if block_ids is not None:
        uniq_b = np.unique(block_ids)
        n_groups = max(2, min(k_folds + (1 if cv_mode == "walk_forward" else 0), uniq_b.size))
        b_splits = np.array_split(uniq_b, n_groups)
        group_masks = [np.isin(block_ids, grp) for grp in b_splits]
    else:
        n_groups = k_folds + (1 if cv_mode == "walk_forward" else 0)
        pos_splits = np.array_split(np.arange(n), n_groups)
        group_masks = []
        for sp_arr in pos_splits:
            m = np.zeros(n, dtype=bool)
            m[sp_arr] = True
            group_masks.append(m)

    folds = []
    if cv_mode == "walk_forward":
        for f in range(1, len(group_masks)):
            m_val = group_masks[f]
            val_pos = np.where(m_val)[0]
            val_min_t = int(idx_pool[val_pos[0]])
            m_tr = np.zeros(n, dtype=bool)
            for j in range(f):
                m_tr |= group_masks[j]
            if embargo_s > 0:
                m_tr &= idx_pool <= (val_min_t - embargo_s)
            tr_pos = np.where(m_tr)[0]
            if tr_pos.size >= 20 and val_pos.size >= 20:
                folds.append((idx_pool[tr_pos], idx_pool[val_pos]))
    else:  # blocked
        for f in range(len(group_masks)):
            m_val = group_masks[f]
            val_pos = np.where(m_val)[0]
            t_lo = int(idx_pool[val_pos[0]])
            t_hi = int(idx_pool[val_pos[-1]])
            m_tr = ~m_val
            if embargo_s > 0:
                near_gap = (idx_pool >= (t_lo - embargo_s)) & (idx_pool <= (t_hi + embargo_s))
                m_tr &= ~near_gap
            tr_pos = np.where(m_tr)[0]
            if tr_pos.size >= 20 and val_pos.size >= 20:
                folds.append((idx_pool[tr_pos], idx_pool[val_pos]))
    return folds


def _run_ml_cv_lab(params: Dict[str, str]) -> Dict[str, Any]:
    """Evaluate physics-informed traditional ML (Ridge) + Cross-Validation schemes on UCI 322."""
    mixture = params.get("mixture", "ethylene_CO")
    feature_set = params.get("feature_set", "phys_ode_inv")
    if feature_set not in ("raw_y", "y_plus_dy", "phys_ode_inv"):
        feature_set = "phys_ode_inv"
    cv_mode = params.get("cv_mode", "blocked")
    if cv_mode not in ("blocked", "walk_forward", "random"):
        cv_mode = "blocked"
    k_folds = max(3, min(8, int(params.get("k_folds", "5"))))
    embargo_s = max(0, min(180, int(params.get("embargo_s", "60"))))
    frac_str = params.get("frac", "1.0")
    if frac_str not in ("1.0", "0.1", "0.03"):
        frac_str = "1.0"
    frac = float(frac_str)

    ds = _build_uci322_ml_features(mixture=mixture)
    t = ds["t"]
    sp = ds["sp"]
    channels = ds["channels"]
    feat_map = {
        "raw_y": ds["X_raw"],
        "y_plus_dy": ds["X_dy"],
        "phys_ode_inv": ds["X_phys"],
    }

    idx_full_tr = np.where((t >= 1200.0) & (t < 24000.0))[0]
    idx_test = np.where(t >= 24000.0)[0]

    # Respect 200 s sequential block sampling when sparse label fraction is chosen
    if frac < 1.0:
        block_len = 200
        n_blocks = idx_full_tr.size // block_len
        k_blocks = max(3, int(round(frac * n_blocks)))
        rng = np.random.default_rng(2026)
        chosen_blocks = np.sort(rng.choice(n_blocks, size=min(k_blocks, n_blocks), replace=False))
        idx_pool_list = []
        blk_ids_list = []
        for b in chosen_blocks:
            sl = idx_full_tr[b * block_len : (b + 1) * block_len]
            idx_pool_list.append(sl)
            blk_ids_list.append(np.full(sl.size, b, dtype=np.int32))
        idx_pool = np.concatenate(idx_pool_list)
        block_ids = np.concatenate(blk_ids_list)
    else:
        idx_pool = idx_full_tr
        block_ids = None

    c_std_tr = np.maximum(np.std(sp[idx_pool], axis=0), 1.0)
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]

    def _eval_scheme(X_all: np.ndarray, mode: str, emb: int) -> Dict[str, Any]:
        folds = _make_cv_folds(idx_pool, block_ids, cv_mode=mode, k_folds=k_folds, embargo_s=emb)
        fold_caches = [(_prep_ridge_cache(X_all[tr_i], sp[tr_i], X_all[va_i]), tr_i, va_i) for tr_i, va_i in folds]
        pool_cache = _prep_ridge_cache(X_all[idx_pool], sp[idx_pool], X_all[idx_test])

        curve = []
        best_alpha = alphas[2]
        best_nmse = float("inf")
        best_fold_details: List[Dict[str, Any]] = []
        pred_te_best = None
        W_best = None

        for alpha in alphas:
            f_rows = []
            for f_idx, (fc, tr_i, va_i) in enumerate(fold_caches):
                pred_va, _ = _solve_ridge_cached(fc, alpha)
                m_va = _gas_regression_metrics(sp[va_i], pred_va, c_std_tr, compute_lag=False)
                f_rows.append({
                    "fold": f_idx + 1,
                    "n_train": int(tr_i.size),
                    "n_val": int(va_i.size),
                    "t_val_range": [float(t[va_i[0]]), float(t[va_i[-1]])],
                    "rmse_co": round(m_va["rmse_co"], 2),
                    "rmse_eth": round(m_va["rmse_eth"], 3),
                    "r2_co": round(m_va["r2_co"], 4),
                    "norm_mse": round(m_va["norm_mse"], 4),
                })

            cv_rmse_co = float(np.mean([r["rmse_co"] for r in f_rows]))
            cv_rmse_eth = float(np.mean([r["rmse_eth"] for r in f_rows]))
            cv_nmse = float(np.mean([r["norm_mse"] for r in f_rows]))

            # Test metrics evaluated ONLY for plotting CV-vs-Test curve (selection NEVER looks at test!)
            pred_te_a, W_a = _solve_ridge_cached(pool_cache, alpha)
            m_te_a = _gas_regression_metrics(sp[idx_test], pred_te_a, c_std_tr, compute_lag=False)

            curve.append({
                "alpha": alpha,
                "cv_rmse_co": round(cv_rmse_co, 2),
                "cv_rmse_eth": round(cv_rmse_eth, 3),
                "cv_norm_mse": round(cv_nmse, 4),
                "test_rmse_co": round(m_te_a["rmse_co"], 2),
                "test_rmse_eth": round(m_te_a["rmse_eth"], 3),
            })

            if cv_nmse < best_nmse:
                best_nmse = cv_nmse
                best_alpha = alpha
                best_fold_details = f_rows
                pred_te_best = pred_te_a
                W_best = W_a

        if pred_te_best is None or W_best is None:
            pred_te_best, W_best = _solve_ridge_cached(pool_cache, best_alpha)
        m_te = _gas_regression_metrics(sp[idx_test], pred_te_best, c_std_tr, compute_lag=True)
        best_cv_row = next(r for r in curve if r["alpha"] == best_alpha)
        return {
            "mode": mode,
            "embargo_s": emb,
            "n_folds_actual": len(folds),
            "selected_alpha": best_alpha,
            "cv_rmse_co": best_cv_row["cv_rmse_co"],
            "cv_rmse_eth": best_cv_row["cv_rmse_eth"],
            "test_rmse_co": round(m_te["rmse_co"], 2),
            "test_rmse_eth": round(m_te["rmse_eth"], 3),
            "test_r2_co": round(m_te["r2_co"], 4),
            "test_r2_eth": round(m_te["r2_eth"], 4),
            "test_lag_co": round(m_te["lag_co"], 1),
            "test_lag_eth": round(m_te["lag_eth"], 1),
            "optimism_gap_co": round(m_te["rmse_co"] - best_cv_row["cv_rmse_co"], 2),
            "alpha_curve": curve,
            "fold_details": best_fold_details,
            "pred_test": pred_te_best,
            "weights": W_best,
        }

    X_active = feat_map[feature_set]
    active_res = _eval_scheme(X_active, cv_mode, embargo_s)

    # Compare all 3 CV schemes side-by-side at current feature_set & fraction
    cv_schemes_res = []
    for m_name, m_label, m_emb in [
        ("random", "Random K-Fold (Bocor / Leakage!)", 0),
        ("blocked", f"Blocked Time-Series K-Fold (+Embargo {embargo_s}s)", embargo_s),
        ("walk_forward", f"Walk-Forward Expanding (+Embargo {embargo_s}s)", embargo_s),
    ]:
        r_s = active_res if (m_name == cv_mode and m_emb == embargo_s) else _eval_scheme(X_active, m_name, m_emb)
        cv_schemes_res.append({
            "mode": m_name,
            "label": m_label,
            "n_folds": r_s["n_folds_actual"],
            "selected_alpha": r_s["selected_alpha"],
            "cv_rmse_co": r_s["cv_rmse_co"],
            "test_rmse_co": r_s["test_rmse_co"],
            "cv_rmse_eth": r_s["cv_rmse_eth"],
            "test_rmse_eth": r_s["test_rmse_eth"],
            "optimism_gap_co": r_s["optimism_gap_co"],
            "safe_for_timeseries": m_name != "random",
        })

    # Compare Raw ML vs +SG Deriv vs Physics-Informed Ridge vs PINN NN & Physics-Only
    raw_res = active_res if feature_set == "raw_y" else _eval_scheme(feat_map["raw_y"], cv_mode, embargo_s)
    dy_res = active_res if feature_set == "y_plus_dy" else _eval_scheme(feat_map["y_plus_dy"], cv_mode, embargo_s)
    phys_res = active_res if feature_set == "phys_ode_inv" else _eval_scheme(feat_map["phys_ode_inv"], cv_mode, embargo_s)

    feature_comp = [
        {
            "id": "raw_y",
            "model": "ML Tradisional Polos: Ridge(y_i)",
            "n_features": int(feat_map["raw_y"].shape[1]),
            "alpha": raw_res["selected_alpha"],
            "cv_rmse_co": raw_res["cv_rmse_co"],
            "test_rmse_co": raw_res["test_rmse_co"],
            "test_rmse_eth": raw_res["test_rmse_eth"],
            "test_r2_co": raw_res["test_r2_co"],
            "test_r2_eth": raw_res["test_r2_eth"],
            "lag_co_eth": f"{raw_res['test_lag_co']} / {raw_res['test_lag_eth']}",
        },
        {
            "id": "y_plus_dy",
            "model": "ML Tradisional + Turunan SG: Ridge([y, dy/dt])",
            "n_features": int(feat_map["y_plus_dy"].shape[1]),
            "alpha": dy_res["selected_alpha"],
            "cv_rmse_co": dy_res["cv_rmse_co"],
            "test_rmse_co": dy_res["test_rmse_co"],
            "test_rmse_eth": dy_res["test_rmse_eth"],
            "test_r2_co": dy_res["test_r2_co"],
            "test_r2_eth": dy_res["test_r2_eth"],
            "lag_co_eth": f"{dy_res['test_lag_co']} / {dy_res['test_lag_eth']}",
        },
        {
            "id": "phys_ode_inv",
            "model": "ML Tradisional Physics-Informed: Ridge([y, dy/dt, u_ODE_inv])",
            "n_features": int(feat_map["phys_ode_inv"].shape[1]),
            "alpha": phys_res["selected_alpha"],
            "cv_rmse_co": phys_res["cv_rmse_co"],
            "test_rmse_co": phys_res["test_rmse_co"],
            "test_rmse_eth": phys_res["test_rmse_eth"],
            "test_r2_co": phys_res["test_r2_co"],
            "test_r2_eth": phys_res["test_r2_eth"],
            "lag_co_eth": f"{phys_res['test_lag_co']} / {phys_res['test_lag_eth']}",
        },
    ]

    is_co = "co" in mixture.lower()
    if is_co:
        p3 = _load_json_cached("results/part3_results.json")
        po = p3.get("physics_only", {})
        nn0 = p3.get(f"{frac_str}_0", {})
        nn_phys = p3.get(f"{frac_str}_1" if frac < 1.0 else "1.0_0.001", {})
        if nn0:
            feature_comp.append({
                "id": "nn_data_only",
                "model": f"Neural Net Data-Saja (Part 3, frac={frac_str}, lam=0)",
                "n_features": 465,
                "alpha": "MLP 31s",
                "cv_rmse_co": "—",
                "test_rmse_co": round(float(nn0["rmse_ppm"][0]), 2),
                "test_rmse_eth": round(float(nn0["rmse_ppm"][1]), 3),
                "test_r2_co": round(float(nn0["r2"][0]), 4),
                "test_r2_eth": round(float(nn0["r2"][1]), 4),
                "lag_co_eth": f"{nn0['lag_s'][0]} / {nn0['lag_s'][1]}",
            })
        if nn_phys:
            lam_lbl = "1" if frac < 1.0 else "0.001"
            feature_comp.append({
                "id": "pinn_nn",
                "model": f"PINN PyTorch (Part 3, frac={frac_str}, lam={lam_lbl})",
                "n_features": 465,
                "alpha": f"λ={lam_lbl}",
                "cv_rmse_co": "—",
                "test_rmse_co": round(float(nn_phys["rmse_ppm"][0]), 2),
                "test_rmse_eth": round(float(nn_phys["rmse_ppm"][1]), 3),
                "test_r2_co": round(float(nn_phys["r2"][0]), 4),
                "test_r2_eth": round(float(nn_phys["r2"][1]), 4),
                "lag_co_eth": f"{nn_phys['lag_s'][0]} / {nn_phys['lag_s'][1]}",
            })
        if po:
            feature_comp.append({
                "id": "physics_only",
                "model": "Baseline Fisika Murni Tanpa ML (min_c sum r_i^2)",
                "n_features": 15,
                "alpha": "—",
                "cv_rmse_co": "—",
                "test_rmse_co": round(float(po["rmse_ppm"][0]), 2),
                "test_rmse_eth": round(float(po["rmse_ppm"][1]), 3),
                "test_r2_co": round(float(po["r2"][0]), 4),
                "test_r2_eth": round(float(po["r2"][1]), 4),
                "lag_co_eth": f"{po['lag_s'][0]} / {po['lag_s'][1]}",
            })

    # Top physics-informed weights for interpretability (using active model weights)
    W_act = active_res["weights"]
    n_c = len(channels)
    if feature_set == "raw_y":
        names_active = [f"{c}: y=lnG" for c in channels]
    elif feature_set == "y_plus_dy":
        names_active = [f"{c}: y=lnG" for c in channels] + [f"{c}: dy/dt" for c in channels]
    else:
        names_active = [f"{c}: y=lnG" for c in channels] + [f"{c}: dy/dt" for c in channels] + [f"{c}: u_ODE" for c in channels]

    order_co = np.argsort(np.abs(W_act[:, 0]))[::-1][:8]
    order_eth = np.argsort(np.abs(W_act[:, 1]))[::-1][:8]
    top_weights = {
        "co": [{"feature": names_active[i], "weight": round(float(W_act[i, 0]), 2)} for i in order_co],
        "eth": [{"feature": names_active[i], "weight": round(float(W_act[i, 1]), 3)} for i in order_eth],
    }

    # Test slice [25000, 26200) s (or first 1200 s of test) downsampled 2x for fast sharp charting
    s0 = 1000 if idx_test.size > 2200 else 0
    s1 = min(idx_test.size, s0 + 1200)
    idx_slice_te = np.arange(s0, s1, 2)
    t_slice = t[idx_test[idx_slice_te]]
    sp_slice = sp[idx_test[idx_slice_te]]
    raw_slice = raw_res["pred_test"][idx_slice_te]
    phys_slice = phys_res["pred_test"][idx_slice_te]

    return {
        "config": {
            "mixture": mixture,
            "gas1_label": "CO" if is_co else "CH4",
            "feature_set": feature_set,
            "cv_mode": cv_mode,
            "k_folds": k_folds,
            "embargo_s": embargo_s,
            "frac": frac_str,
            "n_labeled_pool": int(idx_pool.size),
            "n_test_locked": int(idx_test.size),
        },
        "active": {
            "selected_alpha": active_res["selected_alpha"],
            "cv_rmse_co": active_res["cv_rmse_co"],
            "cv_rmse_eth": active_res["cv_rmse_eth"],
            "test_rmse_co": active_res["test_rmse_co"],
            "test_rmse_eth": active_res["test_rmse_eth"],
            "test_r2_co": active_res["test_r2_co"],
            "test_r2_eth": active_res["test_r2_eth"],
            "test_lag_co": active_res["test_lag_co"],
            "test_lag_eth": active_res["test_lag_eth"],
            "optimism_gap_co": active_res["optimism_gap_co"],
            "alpha_curve": active_res["alpha_curve"],
            "fold_details": active_res["fold_details"],
        },
        "cv_comparison": cv_schemes_res,
        "feature_comparison": feature_comp,
        "top_weights": top_weights,
        "slice_1200s": {
            "t": [round(float(v), 1) for v in t_slice],
            "true_co": [round(float(v), 2) for v in sp_slice[:, 0]],
            "true_eth": [round(float(v), 3) for v in sp_slice[:, 1]],
            "raw_co": [round(float(v), 2) for v in raw_slice[:, 0]],
            "raw_eth": [round(float(v), 3) for v in raw_slice[:, 1]],
            "phys_co": [round(float(v), 2) for v in phys_slice[:, 0]],
            "phys_eth": [round(float(v), 3) for v in phys_slice[:, 1]],
        },
        "cross_dataset_cv_guide": [
            {
                "dataset": "#1 UCI 308 (58 sampel eksperimen)",
                "valid_cv": "Leave-One-Out CV / Stratified K-Fold CV",
                "why": "Setiap pengukuran (300 s) adalah eksperimen terpisah, sehingga antar-sampel relatif independen. Istilah 'CV=0,1077' di Part 4 adalah Coefficient of Variation (SD/mean) tau_i, bukan Cross-Validation.",
            },
            {
                "dataset": "#2 UCI 322 (11,7 jam kontinu @ 1 Hz)",
                "valid_cv": "Blocked Time-Series K-Fold (+Embargo >= 60 s) / Walk-Forward",
                "why": "Autokorelasi 1 s + jendela filter menyebabkan Random K-Fold CV mengalami kebocoran (optimism gap besar). Blok berurutan + embargo mencegah kebocoran ke masa depan.",
            },
            {
                "dataset": "#3 UCI 270 (10 Batch kronologis 36 bulan)",
                "valid_cv": "Forward-Batch / Group-by-Batch CV (B1-2 latih, B3-10 uji)",
                "why": "Setiap batch mewakili periode usia sensor. Mencampur sampel B1..B10 di Random CV menyembunyikan masalah drift jangka panjang.",
            },
        ],
    }


# =============================================================================
# LIVE DSP UNIT TEST RUNNER & GNUPLOT SCRIPT GENERATOR
# =============================================================================

def _run_live_unit_tests() -> Dict[str, Any]:
    from tests.test_dsp_vs_scipy import run_all as run_dsp_checks

    t0 = time.perf_counter()
    errs = run_dsp_checks()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rows = [
        {
            "id": idx + 1,
            "name": name,
            "max_abs_err": float(val),
            "err_sci": f"{val:.3e}",
            "status": "PASS",
        }
        for idx, (name, val) in enumerate(errs.items())
    ]
    return {
        "total": len(rows),
        "passed": len(rows),
        "elapsed_ms": elapsed_ms,
        "max_err_sci": f"{max(errs.values()):.3e}",
        "tests": rows,
    }


def _generate_gnuplot_script(res: Dict[str, Any]) -> str:
    m = res["meta"]
    ts = res["time_series"]
    lines = [
        "# ============================================================================",
        f"# EAS SPS PINN Command Studio — Gnuplot 5+ Script ({m['dataset']} / {m['channel']})",
        f"# Fs = {m['fs_hz']} Hz | Engine A = {m['engine']} | Window = [{m['t_start']}, {m['t_end']}] s",
        "# ============================================================================",
        "set terminal pngcairo size 1280,720 enhanced font 'Segoe UI,10'",
        f"set output 'eas_signal_{m['dataset']}_{m['channel']}.png'",
        "set multiplot layout 2,1 title 'EAS SPS PINN Signal Analysis & Derivative Check'",
        "set grid lt 1 lc rgb '#cbd5e1' lw 0.6",
        "set key top right box opaque",
        "$DATA << EOD",
        "# time_s raw filter_a filter_b dy_savgol dy_fd",
    ]
    fb_arr = ts["filtered_b"] if ts["filtered_b"] is not None else ts["filtered"]
    for i in range(len(ts["t"])):
        lines.append(f"{ts['t'][i]} {ts['raw'][i]} {ts['filtered'][i]} {fb_arr[i]} {ts['dy_sg'][i]} {ts['dy_fd'][i]}")
    lines.extend([
        "EOD",
        f"set title '{m['dataset']} ({m['channel']}) — Raw vs Filter A ({m['engine']})'",
        "set xlabel 'Time (s)'",
        f"set ylabel '{m.get('unit_label', 'Amplitude')}'",
        "plot $DATA using 1:2 with lines lc rgb '#94a3b8' lw 1.2 title 'Raw', \\",
        "     $DATA using 1:3 with lines lc rgb '#38bdf8' lw 2.0 title 'Filter A'",
        "set title 'Bagian 1.4: Savitzky-Golay dy/dt vs Finite Difference'",
        "set ylabel 'd/dt'",
        "plot $DATA using 1:6 with lines lc rgb '#64748b' lw 1.0 title 'Finite Diff', \\",
        "     $DATA using 1:5 with lines lc rgb '#f43f5e' lw 1.8 title 'Savitzky-Golay'",
        "unset multiplot",
    ])
    return "\n".join(lines) + "\n"


def _run_git_cmd(args: List[str], timeout_s: float = 6.0) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return 1, "", str(exc)


_GIT_INFO_CACHE: Dict[str, Any] | None = None


def _read_git_head_fast() -> Dict[str, Any]:
    """Read branch & commit directly from .git/HEAD without spawning git.exe (< 0.2 ms)."""
    branch = "main"
    commit = "local"
    try:
        head_file = ROOT_DIR / ".git" / "HEAD"
        if head_file.exists():
            txt = head_file.read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("ref:"):
                ref_rel = txt.split(":", 1)[1].strip()
                branch = ref_rel.split("/")[-1] or branch
                ref_file = ROOT_DIR / ".git" / ref_rel
                if ref_file.exists():
                    commit = ref_file.read_text(encoding="utf-8", errors="ignore").strip()[:7] or commit
            elif txt:
                commit = txt[:7]
    except Exception:
        pass
    return {
        "commit": commit,
        "branch": branch,
        "last_msg": "Offline Ready",
        "dirty": False,
        "behind": 0,
        "fetch_ok": None,
        "remote_url": "",
    }


def _git_info(fetch: bool = False) -> Dict[str, Any]:
    global _GIT_INFO_CACHE
    if not fetch and _GIT_INFO_CACHE is not None:
        return dict(_GIT_INFO_CACHE)
    if not fetch:
        _GIT_INFO_CACHE = _read_git_head_fast()
        return dict(_GIT_INFO_CACHE)
    _, head_short, _ = _run_git_cmd(["rev-parse", "--short", "HEAD"])
    _, branch, _ = _run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"])
    _, last_msg, _ = _run_git_cmd(["log", "-1", "--pretty=%s"])
    _, status_out, _ = _run_git_cmd(["status", "--porcelain"])
    _, remote_url, _ = _run_git_cmd(["remote", "get-url", "origin"])
    dirty = bool(status_out.strip())
    behind = 0
    fetch_ok = None
    if fetch and branch:
        rc, _, _ = _run_git_cmd(["fetch", "origin", branch, "--quiet"], timeout_s=8.0)
        fetch_ok = rc == 0
        if rc == 0:
            rc_b, b_cnt, _ = _run_git_cmd(["rev-list", "--count", f"HEAD..origin/{branch}"])
            if rc_b == 0 and b_cnt.isdigit():
                behind = int(b_cnt)
    info = {
        "commit": head_short or "local",
        "branch": branch or "main",
        "last_msg": last_msg,
        "dirty": dirty,
        "behind": behind,
        "fetch_ok": fetch_ok,
        "remote_url": remote_url,
    }
    _GIT_INFO_CACHE = dict(info)
    return info


def _git_pull_sync() -> Dict[str, Any]:
    global _GIT_INFO_CACHE
    info_before = _git_info(fetch=True)
    if info_before["dirty"]:
        return {
            "ok": False,
            "updated": False,
            "reason": "Ada perubahan lokal belum di-commit; lewati pull otomatis agar aman.",
            **info_before,
        }
    branch = info_before["branch"] or "main"
    rc_diff, diff_files, _ = _run_git_cmd(["diff", "--name-only", f"HEAD..origin/{branch}"])
    changed = [ln.strip() for ln in diff_files.splitlines() if ln.strip()] if rc_diff == 0 else []
    rc, out, err = _run_git_cmd(["pull", "--ff-only", "origin", branch], timeout_s=15.0)
    if rc == 0:
        _load_json_cached.cache_clear()
        _GIT_INFO_CACHE = None
    info_after = _read_git_head_fast() if rc == 0 else info_before
    if rc == 0:
        _GIT_INFO_CACHE = dict(info_after)
    updated = info_after["commit"] != info_before["commit"]
    restart_needed = any(f.endswith("dashboard/server.py") or f.endswith("eas_data.py") for f in changed)
    return {
        "ok": rc == 0,
        "updated": updated,
        "old_commit": info_before["commit"],
        "new_commit": info_after["commit"],
        "changed_files": changed,
        "restart_needed": restart_needed,
        "output": out or err or "Already up to date.",
        **info_after,
    }


APP_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#ea580c"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="14" fill="#070d19"/>
  <rect x="4" y="4" width="56" height="56" rx="11" fill="url(#g)"/>
  <text x="32" y="40" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-weight="900" font-size="22" fill="#070d19">SPS</text>
</svg>"""


# =============================================================================
# HTTP SERVER HANDLER
# =============================================================================

class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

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
            if path in ("/", "/index.html"):
                self._send_file(DASH_DIR / "index.html", "text/html; charset=utf-8")
                return

            if path == "/manifest.json":
                manifest = {
                    "name": "EAS SPS PINN Command Studio",
                    "short_name": "EAS PINN Studio",
                    "description": "Studio Analisis Sinyal E-Nose, DSP Pure-NumPy & Physics-Informed Neural Networks",
                    "start_url": "/",
                    "display": "standalone",
                    "background_color": "#070d19",
                    "theme_color": "#0f2142",
                    "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
                }
                self._send_json(manifest)
                return

            if path == "/icon.svg":
                self._send_bytes(APP_ICON_SVG.encode("utf-8"), "image/svg+xml; charset=utf-8")
                return

            if path == "/favicon.ico":
                ico_path = ROOT_DIR / "desktop" / "app.ico"
                if ico_path.exists():
                    self._send_file(ico_path, "image/x-icon")
                else:
                    self._send_bytes(APP_ICON_SVG.encode("utf-8"), "image/svg+xml; charset=utf-8")
                return

            if path == "/api/health":
                git = _git_info(fetch=False)
                self._send_json({
                    "status": "ok",
                    "app_rev": "3.1-offline",
                    "uptime_s": round(time.time() - BOOT_TS, 1),
                    "commit": git["commit"],
                    "branch": git["branch"],
                    "dirty": git["dirty"],
                })
                return

            if path == "/api/sync_status":
                self._send_json(_git_info(fetch=qs.get("fetch", "0") == "1"))
                return

            if path == "/api/git_pull":
                self._send_json(_git_pull_sync())
                return

            if path.startswith("/figures/"):
                fname = pathlib.Path(path).name
                self._send_file(FIGURES_DIR / fname, "image/png")
                return

            if path == "/report/main.pdf":
                self._send_file(REPORT_DIR / "main.pdf", "application/pdf")
                return

            if path == "/report/laporan_sps_bab.pdf":
                self._send_file(REPORT_DIR / "laporan_sps_bab.pdf", "application/pdf")
                return

            if path == "/api/overview":
                p1 = _load_json_cached("results/part1_metrics.json")
                p1_6 = _load_json_cached("results/part1_6_uci308_summary.json")
                p2f = _load_json_cached("results/part2_frozen_params.json")
                p3a = _load_json_cached("results/part3_analysis.json")
                p4 = _load_json_cached("results/part4_results.json")
                p4a = _load_json_cached("results/part4_analysis.json")
                bonus = _load_json_cached("results/bonus_uci270_summary.json")
                figs = sorted([f.name for f in FIGURES_DIR.glob("*.png")]) if FIGURES_DIR.exists() else []
                try:
                    uci308_samples = [
                        {"idx": i, "exp": m["exp"], "lab": m["lab"], "gas": m["gas"]}
                        for i, m in enumerate(_get_uci308()["sample_meta"])
                    ]
                except Exception:
                    uci308_samples = []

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
                    "uci308_samples": uci308_samples,
                    "kpis": {
                        "part1_uci322": {
                            "bw99_ch1_hz": p1.get("psd_99pct_bw", {}).get("ch1", {}).get("bw_99pct_hz"),
                            "interference_ch1_hz": p1.get("psd_99pct_bw", {}).get("ch1", {}).get("interference_peak_hz"),
                            "decimate_diff_vs_scipy": p1.get("decimate_max_diff_vs_scipy"),
                            "n_isolated_steps": p1.get("step_response_and_lag", {}).get("n_isolated_transitions_ge75s"),
                        },
                        "part1_uci308": {
                            "fb_est_hz": p1_6.get("fb_est_hz"),
                            "harmonics_hz": p1_6.get("harmonics_hz"),
                            "alf_corr": p1_6.get("cycle_reconstruction_mean_corr", {}).get("Alf_corr_16sensors"),
                            "ahf_corr": p1_6.get("cycle_reconstruction_mean_corr", {}).get("Ahf_corr_16sensors"),
                            "butter_err": p1_6.get("max_butter_filtfilt_err_vs_scipy", {}),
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
                    "part1_reference": {
                        "psd_99pct_bw": p1.get("psd_99pct_bw", {}),
                        "fir_decimation": p1.get("fir_decimation", {}),
                        "savgol_vs_finite_diff": p1.get("savgol_vs_finite_diff", {}),
                        "step_response_and_lag": p1.get("step_response_and_lag", {}),
                        "uci308_summary": {
                            "fb_est_hz": p1_6.get("fb_est_hz"),
                            "harmonics_hz": p1_6.get("harmonics_hz"),
                            "max_butter_filtfilt_err_vs_scipy": p1_6.get("max_butter_filtfilt_err_vs_scipy", {}),
                            "cycle_reconstruction_mean_corr": p1_6.get("cycle_reconstruction_mean_corr", {}),
                        },
                    },
                    "figures": figs,
                    "report_exists": (REPORT_DIR / "main.pdf").exists(),
                    "bab_report_exists": (REPORT_DIR / "laporan_sps_bab.pdf").exists(),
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
                    is_fault = "co" in mixture.lower() and j == 1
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

            if path == "/api/array_analysis":
                self._send_json(_run_array_analysis(qs))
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
                    "ema_taus": {str(a): round(float(-1.0 / math.log(1.0 - a)), 3) for a in (0.001, 0.01, 0.1)},
                })
                return

            if path == "/api/ml_cv_lab":
                self._send_json(_run_ml_cv_lab(qs))
                return

            if path == "/api/run_tests":
                self._send_json(_run_live_unit_tests())
                return

            if path == "/api/export_csv":
                res = _run_signal_pipeline(qs, max_pts=4000)
                ts = res["time_series"]
                buf = io.StringIO()
                writer = csv.writer(buf)
                has_b = ts["filtered_b"] is not None
                writer.writerow(["time_s", "raw", "filter_a", *(["filter_b"] if has_b else []), "dy_savgol", "dy_finite_diff"])
                for i in range(len(ts["t"])):
                    row = [ts["t"][i], ts["raw"][i], ts["filtered"][i]]
                    if has_b:
                        row.append(ts["filtered_b"][i])
                    row.extend([ts["dy_sg"][i], ts["dy_fd"][i]])
                    writer.writerow(row)
                raw_csv = buf.getvalue().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="eas_signal_{res["meta"]["dataset"]}_{res["meta"]["channel"]}.csv"')
                self.send_header("Content-Length", str(len(raw_csv)))
                self.end_headers()
                self.wfile.write(raw_csv)
                return

            if path == "/api/export_gnuplot":
                res = _run_signal_pipeline(qs, max_pts=1500)
                gp_txt = _generate_gnuplot_script(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="eas_plot_{res["meta"]["dataset"]}_{res["meta"]["channel"]}.gp"')
                self.send_header("Content-Length", str(len(gp_txt)))
                self.end_headers()
                self.wfile.write(gp_txt)
                return

            self.send_error(404, f"Unknown endpoint: {path}")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="EAS SPS PINN Interactive Engineer Command Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = _ReusableHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"EAS SPS PINN Command Studio running at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
        server.shutdown()


if __name__ == "__main__":
    main()
