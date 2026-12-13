# Peta Kepatuhan Rubrik & CPMK EAS SPS (Ganjil 2026/2027)

Dokumen ini memetakan seluruh item penilaian pada `EAS_SPS_Ganjil_2026-2027_PINN.pdf` ke berkas kode, berkas JSON hasil, figur, dan seksi laporan di repositori ini.

## 1. Peta Capaian Pembelajaran Mata Kuliah (CPMK)

| Kode | Kemampuan yang Dinilai | Implementasi Kode | Bukti Luaran |
| :--- | :--- | :--- | :--- |
| **CPMK-1** | Operasi berbasis konvolusi: penghalusan, turunan Savitzky–Golay, korelasi silang untuk menaksir waktu tunda | `enose_sps/dsp.py` (`convolve`, `savgol_coeffs`, `savgol_filter`, `xcorr`, `estimate_lag`) | `tests/test_dsp_vs_scipy.py`, `fig1_2_uci322_savgol_vs_fd.png`, `fig1_3_uci322_step_response_and_lag.png` |
| **CPMK-2** | Menghitung & menafsirkan DFT/PSD, resolusi frekuensi, jendela, aliasing, dan harmonik | `enose_sps/dsp.py` (`dft`, `fft`, `window`, `periodogram`, `welch`), `src/uci322_dynamic/part1_preprocess.py`, `src/uci308_flow/part1_6_spectrum.py` | `fig1_1_uci322_psd_and_fir_decimation.png`, `fig1_6_uci308_spectrum_and_cycles.png` |
| **CPMK-3** | Merancang filter FIR (metode jendela) & IIR (Butterworth), desimasi anti-aliasing, filter fasa-nol (`filtfilt`) secara mandiri | `enose_sps/dsp.py` (`fir_design`, `butter`, `lfilter`, `lfilter_zi`, `filtfilt`, `freqz`, `decimate_fir`) | `tests/test_dsp_vs_scipy.py` (38 uji, galat $\le 1{,}90\times 10^{-4}$) |
| **CPMK-4** | Memodelkan sensor sebagai sistem dinamik & menghubungkan model fisika dengan pembelajaran mesin (PINN) | `eas_physics.py` (`chamber_response`, `MOXArray`), `src/uci322_dynamic/part2_sysid.py`, `part3_inverse.py`, `src/uci308_flow/part4_pinn_autograd.py`, `src/uci270_drift/bonus_drift.py` | `part2_metrics.json`, `part3_results.json`, `part4_results.json`, `bonus_uci270_summary.json` |
| **CPMK-5** | Evaluasi jujur: pemisahan data tanpa kebocoran uji, ablasi, ketidakpastian 3 seed, analisis kegagalan | Pembagian 80/20/test UCI 322 (`[1200, 19440) / [19440, 24000) / [24000, akhir]`), 3 seed `[2026, 2027, 2028]`, label UCI 270 batch 1–2 saja | `part2_frozen_params.json`, `part3_analysis.json`, `part4_analysis.json`, `report/main.pdf` |

---

## 2. Kelengkapan Komponen Wajib & Luaran

| Komponen PDF | Bobot | Berkas Kode | JSON & Figur Luaran | Lokasi di Laporan (`report/main.pdf`) |
| :--- | :---: | :--- | :--- | :--- |
| **Bagian 1 (1.1–1.5 UCI 322)** | 20% | `src/uci322_dynamic/part1_preprocess.py` | `results/part1_metrics.json`, `fig1_1..fig1_3.png` | Section II-B |
| **Bagian 1 (1.6 UCI 308)** | *(bagian dari 20%)* | `src/uci308_flow/part1_6_spectrum.py` | `results/part1_6_uci308_summary.json`, `fig1_6_uci308_spectrum_and_cycles.png` | Section II-C |
| **Bagian 2 — P1 (UCI 322)** | 25% | `src/uci322_dynamic/part2_sysid.py` | `results/part2_metrics.json`, `results/part2_frozen_params.json`, `fig2_1..fig2_2.png` | Section III |
| **Bagian 3 — P2 (UCI 322)** | 30% | `src/uci322_dynamic/part3_inverse.py` | `results/part3_results.json`, `results/part3_analysis.json`, `fig3_1..fig3_3.png` | Section IV-A |
| **Bagian 4 — P3 (UCI 308)** | 25% | `src/uci308_flow/part4_pinn_autograd.py` | `results/part4_results.json`, `results/part4_analysis.json`, `fig4_1..fig4_2.png` | Section IV-B |
| **Bagian Bonus (UCI 270)** | +10 | `src/uci270_drift/bonus_drift.py` | `results/bonus_uci270_summary.json`, `uci270_*.png` | Section V |
| **Laporan PDF IEEE & AI Decl.** | Wajib | `report/main.tex` | `report/main.pdf` (9 halaman $\le 12$ batas maks) | Seluruh dokumen + Deklarasi AI |
| **Dashboard Analitik Engineer** | Nilai Tambah | `dashboard/server.py`, `dashboard/index.html` | Studio interaktif 5 tab di `http://127.0.0.1:8050/` | — |
