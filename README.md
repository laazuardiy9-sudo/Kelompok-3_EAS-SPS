# EAS Sistem Pengolahan Sinyal (Ganjil 2026/2027) — Physics-Informed Neural Network (PINN) untuk Larik Sensor Gas

Repositori proyek kelompok (3 anggota) untuk Tugas Evaluasi Akhir Semester (EAS) mata kuliah **Sistem Pengolahan Sinyal (SPS)**, Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS.

Patokan utama proyek mengacu pada spesifikasi **`EAS_SPS_Ganjil_2026-2027_PINN.pdf`** dengan tiga dataset publik UCI:
1. **UCI 308 — Flow Modulation:** https://archive.ics.uci.edu/dataset/308/gas+sensor+array+under+flow+modulation (`doi:10.24432/C5BG7G`)
2. **UCI 270 — Gas Sensor Array Drift (36 Bulan):** https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset (`doi:10.24432/C5MK6M`)
3. **UCI 322 — Dynamic Gas Mixtures:** https://archive.ics.uci.edu/dataset/322/gas (`doi:10.24432/C5WP4C`)

---

## Pembagian Tugas Kelompok

| Anggota / Akun GitHub | Dataset Utama | Folder Modul | Cakupan di PDF | Branch Disarankan |
| :--- | :--- | :--- | :--- | :--- |
| **`laazuardiy9-sudo`** *(Koordinator & Repo Lead)* | **#1 UCI 308** | `src/uci308_flow/` | Bagian 1.6, Bagian 4 (P3 PINN Autograd), DSP Inti (`enose_sps/`) | `feat/uci308-flow` |
| **`okrioacee`** / **`panduardiansyah688-commits`** | **#2 UCI 270** | `src/uci270_drift/` | Bagian Bonus (B.1–B.3 Drift 36 Bulan) + Verifikasi/Laporan | `feat/uci270-drift` |
| **`okrioacee`** / **`panduardiansyah688-commits`** | **#3 UCI 322** | `src/uci322_dynamic/` | Bagian 1.1–1.5, Bagian 2 (P1), Bagian 3 (P2) | `feat/uci322-dynamic` |

> **Catatan Penting Presentasi:** Sesuai ketentuan PDF Bagian 7, **setiap anggota wajib memahami seluruh bagian (Bagian 1–4 & Bonus)** dan dapat menjelaskan bagian mana pun saat sesi tanya jawab presentasi. Karena bobot UCI 322 (~70–75% nilai inti) jauh lebih besar daripada UCI 270 (Bagian Bonus), pastikan koordinasi di branch/PR saling membantu untuk Bagian 3, figur, dan laporan akhir IEEE 12 halaman.

---

## Struktur Repositori

```text
eas-sps-pinn-enose/
├── README.md
├── CONTRIBUTING.md                 # Panduan workflow Git branch & PR kelompok
├── requirements.txt                # numpy, scipy, torch>=2.2, matplotlib, pandas, scikit-learn, pytest
├── .gitignore                      # Mengabaikan data/ (~600 MB UCI 322 tidak di-push ke GitHub)
├── enose_sps/                      # Implementasi MANDIRI Materi 1–3 (tanpa SciPy di kode inti)
│   ├── __init__.py
│   └── dsp.py                      # Konvolusi, SG, xcorr, DFT/FFT/Welch, FIR, Butterworth, filtfilt
├── tests/
│   └── test_dsp_vs_scipy.py        # Verifikasi galat maksimum enose_sps vs scipy.signal & numpy.fft
├── scripts/
│   └── download_datasets.py        # Unduh otomatis UCI 308, 270, 322 ke ./data/
├── eas_data.py                     # Loader 3 dataset, interpolasi grid 100 Hz, cache_322 (1 Hz)
├── eas_physics.py                  # chamber_response (Pers. 2), MOXArray (Pers. 3 & 5), EMA (4.4)
├── eas_pinn.py                     # Entry point terpadu (--part 1|2|3|4|bonus|all), SEED=2026
├── src/
│   ├── uci308_flow/                # Bagian 1.6 & Bagian 4 (UCI 308)
│   ├── uci270_drift/               # Bagian Bonus (UCI 270)
│   └── uci322_dynamic/             # Bagian 1.1–1.5, Bagian 2, Bagian 3 (UCI 322)
├── results/                        # Luaran JSON (part1_metrics.json .. part4_results.json) & figur/
└── report/                         # Laporan PDF format IEEE dua kolom (maks 12 halaman)
```

---

## Cara Setup di Laptop Masing-Masing Anggota

### 1. Clone Repositori & Pasang Dependensi
Disarankan menggunakan Python $\ge 3.10$ dan PyTorch $\ge 2.2$:

```powershell
git clone https://github.com/laazuardiy9-sudo/eas-sps-pinn-enose.git
cd eas-sps-pinn-enose
python -m venv .venv
.\.venv\Scripts\Activate.ps1       # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verifikasi Implementasi DSP Mandiri (`enose_sps` vs SciPy)
```powershell
python tests/test_dsp_vs_scipy.py
```

### 3. Unduh Dataset UCI (Jangan di-commit ke GitHub!)
Folder `data/` sudah masuk `.gitignore` karena berkas mentah UCI 322 berukuran $\pm 600\text{ MB}$ (melebihi batas 100 MB GitHub).

```powershell
# Unduh semua dataset (atau pilih salah satu: --only 308 / --only 270 / --only 322)
python scripts/download_datasets.py

# Opsional jika dataset diletakkan di folder lain:
$env:EAS_DATA = "$PWD\data"        # Linux/macOS: export EAS_DATA="$PWD/data"

# Verifikasi ukuran seluruh dataset
python eas_data.py
```

### 4. Jalankan Pipeline per Bagian
```powershell
python eas_pinn.py --part 1
python eas_pinn.py --part 2
python eas_pinn.py --part 3
python eas_pinn.py --part 4
python eas_pinn.py --part bonus
```

### 5. Buka Dashboard Interaktif Engineer (`dashboard/server.py`)
Menyediakan 5 studio analitik sesuai alur modul EAS: klasifikasi & audit 3 datasheet (UCI 308/270/322), Lab DSP mandiri (`enose_sps.dsp` + anti-aliasing + `xcorr` + verifikasi SciPy + ekspor CSV), simulator ODE P1 interaktif, studio P2/P3 PINN, serta analisis drift UCI 270 dan galeri 14 figur resmi.
```powershell
python dashboard/server.py --port 8050
# atau klik ganda BUKA_DASHBOARD.bat di Windows
```

---

## Luaran yang Harus Dihasilkan

1. **Berkas JSON di `results/`** sesuai skema Lampiran A PDF:
   - `results/part1_metrics.json`
   - `results/part2_metrics.json`
   - `results/part3_results.json`
   - `results/part4_results.json`
2. **Seluruh figur wajib & tabel wajib** (Bagian 7 PDF) di `results/figures/` dan disematkan di `report/`.
3. **Laporan PDF** maksimal **12 halaman** format IEEE dua kolom di luar lampiran (termasuk 1 paragraf deklarasi pemakaian alat bantu AI sesuai Bagian 10 PDF).
