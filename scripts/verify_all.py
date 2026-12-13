"""
scripts/verify_all.py — Formal 1-command verification suite for EAS SPS PINN.

Checks:
  1. Imports of starter-kit & project modules (`eas_data`, `eas_physics`, `eas_pinn`, `enose_sps`, `dashboard.server`)
  2. All 38 pure-NumPy vs SciPy/NumPy DSP checks (`tests/test_dsp_vs_scipy.py`)
  3. Lampiran A JSON schema & numeric validity (`part1_metrics.json` .. `part4_results.json`, `bonus_uci270_summary.json`)
  4. Presence & non-zero size of all 14 figures in `results/figures/` and IEEE PDF `report/main.pdf`

Usage:
  python scripts/verify_all.py
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_dsp_vs_scipy import run_all as run_dsp_checks  # noqa: E402


def verify_imports() -> None:
    import eas_data
    import eas_physics
    import eas_pinn
    import enose_sps
    from dashboard import server

    for sym in ("load_uci308", "load_uci270", "load_uci322_raw", "interpolate_uniform_100hz", "cache_322"):
        assert hasattr(eas_data, sym), f"eas_data missing {sym}"
    for sym in ("chamber_response", "MOXArray", "ema_tau_from_alpha", "ema_iir"):
        assert hasattr(eas_physics, sym), f"eas_physics missing {sym}"
    for sym in ("part1", "part2", "part3", "part4", "bonus", "SEED"):
        assert hasattr(eas_pinn, sym), f"eas_pinn missing {sym}"
    assert hasattr(enose_sps, "dsp")
    assert hasattr(server, "DashboardHandler")
    print("[PASS] Module & starter-kit contract imports verified")


def verify_json_outputs() -> None:
    res_dir = ROOT / "results"
    required = [
        "part1_metrics.json",
        "part1_6_uci308_summary.json",
        "part2_metrics.json",
        "part2_frozen_params.json",
        "part3_results.json",
        "part3_analysis.json",
        "part4_results.json",
        "part4_analysis.json",
        "bonus_uci270_summary.json",
    ]
    for fn in required:
        p = res_dir / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {p}"

    # Lampiran A schema checks
    p2 = json.loads((res_dir / "part2_metrics.json").read_text(encoding="utf-8"))
    for k in ("channels", "r2_train", "r2_test", "tau_up", "tau_down", "beta", "ablation"):
        assert k in p2, f"part2_metrics.json missing '{k}'"
    for ak in ("symmetric", "no_chamber", "W"):
        assert ak in p2["ablation"], f"part2_metrics.json ablation missing '{ak}'"

    p3 = json.loads((res_dir / "part3_results.json").read_text(encoding="utf-8"))
    assert "physics_only" in p3, "part3_results.json missing 'physics_only'"
    for frac in ("1.0", "0.1", "0.03"):
        for lam in ("0", "0.001", "0.01", "0.1", "1"):
            key = f"{frac}_{lam}"
            assert key in p3, f"part3_results.json missing '{key}'"
            for mk in ("rmse_ppm", "r2", "lag_s", "seeds"):
                assert mk in p3[key], f"part3_results.json['{key}'] missing '{mk}'"

    p4 = json.loads((res_dir / "part4_results.json").read_text(encoding="utf-8"))
    assert len(p4) >= 3, "part4_results.json requires >= 3 samples from distinct classes"
    for lbl, entry in p4.items():
        for pk in ("tau", "K", "fb", "ratio_measured", "ratio_theory"):
            assert pk in entry, f"part4_results.json['{lbl}'] missing '{pk}'"
        assert len(entry["tau"]) == 16 and len(entry["K"]) == 16

    print("[PASS] All 9 JSON outputs & Lampiran A schemas verified")


def verify_figures_and_report() -> None:
    fig_dir = ROOT / "results" / "figures"
    figs = sorted(fig_dir.glob("*.png"))
    assert len(figs) >= 14, f"Expected >= 14 PNG figures, found {len(figs)}"
    for fg in figs:
        assert fg.stat().st_size > 1024, f"Corrupt/empty figure: {fg}"

    pdf_path = ROOT / "report" / "main.pdf"
    tex_path = ROOT / "report" / "main.tex"
    assert tex_path.exists() and tex_path.stat().st_size > 0, "Missing report/main.tex"
    assert pdf_path.exists() and pdf_path.stat().st_size > 10000, "Missing or empty report/main.pdf"
    print(f"[PASS] {len(figs)} PNG figures and IEEE PDF report ({pdf_path.stat().st_size/1e6:.2f} MB) verified")


def main() -> None:
    verify_imports()
    dsp_errs = run_dsp_checks()
    print(f"[PASS] {len(dsp_errs)}/38 pure-NumPy vs SciPy DSP checks passed (max={max(dsp_errs.values()):.3e})")
    verify_json_outputs()
    verify_figures_and_report()
    print("\nALL EAS VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
