# Panduan Penggabungan Laporan IEEE 2 Kolom (Maks. 12 Halaman)

Berkas templat utama sudah disiapkan di [`../report/main.tex`](../report/main.tex) menggunakan `\documentclass[conference]{IEEEtran}`. Bagian **UCI 270 (Section V)** beserta tabel, persamaan, 3 figur PNG, dan Deklarasi AI sudah terisi lengkap dengan angka terverifikasi dari `results/bonus_uci270_summary.json`.

## Alokasi Halaman (Target Total: 11–12 Halaman, di luar Lampiran)

| Seksi | Cakupan | Penanggung Jawab | Target Halaman |
| :--- | :--- | :--- | :---: |
| Judul, Abstrak, Pendahuluan (Sec. I) | Konteks e-nose MOX, ringkasan 3 dataset, aturan zero-leakage | Koordinator (`UCI 308`) + Semua | ~1.0 hal |
| DSP Mandiri & Pra-pemrosesan (Sec. II) | Verifikasi `enose_sps.dsp` vs SciPy, UCI 322 (1.1–1.5), UCI 308 (1.6) | `UCI 308` & `UCI 322` | ~2.25 hal |
| Identifikasi Sistem ODE (Sec. III) | Bagian 2 (P1): `chamber_response` + `MOXArray.simulate`, ablasi | `UCI 322` | ~2.0 hal |
| Masalah Invers & PINN Autograd (Sec. IV) | Bagian 3 (P2: grid fraksi × $\lambda$ × 3 seed) & Bagian 4 (P3: `FourierNet`) | `UCI 322` & `UCI 308` | ~3.5 hal |
| **Bagian Bonus: Drift 36 Bulan (Sec. V)** | **Metadata, B.1 EMA, B.2–B.3 Physics Decoder vs Baseline, Ambiguitas** | **Anggota `UCI 270` (Sudah Terisi)** | **~2.5 hal** |
| Kesimpulan, Deklarasi AI, Referensi | Sintesis hasil + 1 paragraf deklarasi AI (Bagian 10 PDF) | Semua Anggota | ~0.75 hal |
| **Total** | | | **~12.0 hal** |

## Checklist Penggabungan untuk Anggota UCI 308 & UCI 322

1. **Anggota UCI 308 (`src/uci308_flow/`)**:
   - Isi Sec. II-A dengan tabel galat maksimum `tests/test_dsp_vs_scipy.py`.
   - Isi Sec. II-C dengan spektrum Hann $f_b \approx 0{,}075\text{ Hz}$ dan perbandingan fitur `features.csv`.
   - Isi Sec. IV-B dengan hasil `results/part4_results.json` ($\tau_i$, $K_i$, validasi rasio frekuensi, CV antar $\ge 3$ kelas).
2. **Anggota UCI 322 (`src/uci322_dynamic/`)**:
   - Isi Sec. II-B dengan statistik interpolasi 100 Hz, PSD 40 Hz, desimasi 1 Hz, turunan SG, dan tabel step response 1.5.
   - Isi Sec. III dengan hasil `results/part2_metrics.json` ($R^2$ latih/uji free-run 1000 s + 3 ablasi).
   - Isi Sec. IV-A dengan tabel/plot `results/part3_results.json` (grid `label_fraction × lambda × 3 seeds` + 2 baseline).
3. **Kompilasi PDF**:
   - Simpan figur anggota lain ke `results/figures/` agar `\graphicspath{{../results/figures/}}` otomatis menemukannya.
   - Kompilasi dengan `pdflatex main.tex` (2 kali) dari folder `report/`; file `.aux`/`.log` sudah otomatis diabaikan oleh `.gitignore`.
