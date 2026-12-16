# Physics-Informed Neural Network (PINN) untuk Sinyal Larik Sensor Gas dengan PyTorch

**Tugas Evaluasi Akhir Semester (EAS) — Sistem Pengolahan Sinyal (SPS)**  
Departemen Teknik Instrumentasi • Fakultas Vokasi • Institut Teknologi Sepuluh Nopember (ITS)  
Semester Ganjil 2026/2027 • Dosen Pengampu: **Ahmad Radhy, S.Si., M.Si.**

---

## Anggota Kelompok & Pembagian Tugas

| Nama Mahasiswa | NRP | GitHub | Dataset Utama | Cakupan Bagian EAS |
| :--- | :---: | :--- | :--- | :--- |
| **Muhammad Iqbal Lazuardi** *(Koordinator)* | `2042251073` | [`@laazuardiy9-sudo`](https://github.com/laazuardiy9-sudo) | **UCI 308** (Flow Modulation) | DSP Mandiri (`enose_sps`), Bagian 1.6, Bagian 4 (P3 Autograd), Dashboard |
| **Oktorio Panca Darma** | `2042251094` | [`@okrioacee`](https://github.com/okrioacee) | **UCI 270** (Drift 36 Bulan) | Bagian Bonus (B.1–B.3 Kompensasi Drift), Kerangka Laporan IEEE |
| **Pandu Arviansyah** | `2042251002` | [`@panduardiansyah688-commits`](https://github.com/panduardiansyah688-commits) | **UCI 322** (Dynamic Gas Mixtures) | Bagian 1.1–1.5, Bagian 2 (P1), Bagian 3 (P2), Kompilasi Laporan IEEE |

---

## Struktur Repositori

```text
eas-sps-pinn-enose/
├── README.md                       # Dokumentasi utama & panduan reproduksi 1-perintah
├── LICENSE                         # Lisensi MIT
├── CITATION.cff                    # Metadata sitasi GitHub
├── requirements.txt                # Dependensi Python >= 3.10 & PyTorch >= 2.2
├── .gitignore                      # Mengabaikan data/ (~600 MB raw UCI 322) & cache lokal
│
├── eas_data.py                     # [Kontrak Starter] Loader UCI 308/270/322, interpolasi 100 Hz, cache_322
├── eas_physics.py                  # [Kontrak Starter] chamber_response (Pers. 2), MOXArray (Pers. 3 & 5), EMA
├── eas_pinn.py                     # [Kontrak Starter] Runner CLI terpadu (--part 1|2|3|4|bonus|all), SEED=2026
├── EAS_PINN_Studio.exe             # Aplikasi Desktop Windows mandiri (Offline-Ready + App Mode)
├── Jalankan_GUI.bat                # Peluncur 1-klik Command Studio (langsung mode offline untuk dosen/penguji)
│
├── desktop/                        # Sumber & aset launcher aplikasi desktop Windows (.NET Framework)
│   ├── EAS_PINN_Studio.cs          # Kode sumber C# Control Center, auto git pull, & launcher --app
│   └── app.ico                     # Ikon multi-resolusi Command Studio
│
├── enose_sps/                      # Implementasi MANDIRI Materi 1–3 (pure-NumPy, tanpa SciPy di inti)
│   ├── __init__.py
│   └── dsp.py                      # Konvolusi, Savitzky-Golay, xcorr, DFT/FFT/Welch, FIR, Butterworth, filtfilt
│
├── src/                            # Implementasi modular per dataset
│   ├── uci322_dynamic/             # Bagian 1.1–1.5, Bagian 2 (P1), Bagian 3 (P2)
│   ├── uci308_flow/                # Bagian 1.6, Bagian 4 (P3 PINN Autograd)
│   └── uci270_drift/               # Bagian Bonus (B.1–B.3 Drift 36 Bulan)
│
├── dashboard/                      # Command Studio Interaktif Engineer (zero web framework dependencies)
│   ├── server.py                   # Backend REST API, GitHub sync endpoint, & PWA manifest
│   ├── index.html                  # Antarmuka Command Studio v3.1 (6 tab, duel filter, STFT, Radar, Ctrl+K)
│   └── launch_windows.bat          # Peluncur cepat Windows (git pull + EAS_PINN_Studio.exe)
│
├── scripts/
│   ├── build_desktop_app.ps1       # Kompilasi ulang EAS_PINN_Studio.exe via csc.exe bawaan Windows
│   ├── download_datasets.py        # Pengunduh otomatis UCI 308, 270, 322 ke ./data/
│   └── verify_all.py               # Skrip verifikasi terpadu (38 uji DSP + skema JSON + figur + PDF)
│
├── tests/
│   ├── __init__.py
│   └── test_dsp_vs_scipy.py        # 38 pengujian galat maksimum enose_sps.dsp vs scipy.signal & numpy.fft
│
├── docs/
│   ├── CONTRIBUTING.md             # Panduan kolaborasi branch & Pull Request
│   ├── EAS_RUBRIC_CHECKLIST.md     # Peta pemenuhan CPMK 1–5 & rubrik PDF
│   └── REPORT_OUTLINE.md           # Alokasi halaman laporan IEEE 2 kolom
│
├── results/                        # Luaran JSON terverifikasi (Lampiran A) & 14 figur PNG
│   ├── part1_metrics.json
│   ├── part2_metrics.json
│   ├── part3_results.json
│   ├── part4_results.json
│   ├── bonus_uci270_summary.json
│   └── figures/                    # 14 figur analisis beresolusi tinggi (.png)
│
└── report/
    ├── main.tex                    # Sumber LaTeX IEEEtran 2 kolom
    └── main.pdf                    # Laporan final PDF (10 halaman, batas maks 12 halaman)
```

---

## Ringkasan Hasil Terverifikasi

| Bagian / Modul | Temuan & Metrik Kunci | Berkas Luaran |
| :--- | :--- | :--- |
| **DSP Mandiri (`enose_sps.dsp`)** | **38/38 uji lulus** terhadap `scipy.signal` & `numpy.fft`: galat $\le 6{,}66 \times 10^{-16}$ (konvolusi, SG, Welch), $\le 1{,}24 \times 10^{-10}$ (Butterworth/`freqz`), $\le 6{,}33 \times 10^{-10}$ (`filtfilt`), $\le 1{,}90 \times 10^{-4}$ (desimasi 2 tahap). | [`tests/test_dsp_vs_scipy.py`](tests/test_dsp_vs_scipy.py) |
| **Bagian 1 — Pra-pemrosesan** | **UCI 322:** `4.208.261` baris (`ethylene_CO`), `122.672` duplikat `dt=0`, `ch2` rusak (`19,83%` $\le 0$, spike `28.116,5`), redaman interferensi `39,99 Hz` sebesar `123,29 dB` via desimasi FIR 2 tahap (`galat = 3,64e-12` vs SciPy). **UCI 308:** $f_b = 0{,}07692\text{ Hz}$, rekonstruksi 13 siklus $A_{\text{lf}}$ ($r = 0{,}9971$) & $A_{\text{hf}}$ ($r = 0{,}9288$). | [`results/part1_metrics.json`](results/part1_metrics.json), [`results/part1_6_uci308_summary.json`](results/part1_6_uci308_summary.json) |
| **Bagian 2 — P1 (UCI 322)** | Multiple shooting `[1200, 24000) s` di 15 kanal valid: rerata $R^2$ latih `0,8871`, uji *free-run* `1000 s` sebesar `0,7091` (`0,8828` pada 12 kanal non-drift, maks `0,9600` di `ch1`), lengkap dengan 3 studi ablasi (`symmetric`, `no_chamber`, `W`). | [`results/part2_metrics.json`](results/part2_metrics.json) |
| **Bagian 3 — P2 (UCI 322)** | Grid `3 fraksi × 5 λ × 3 seed` (`2026–2028`) anti-leakage (80/20 + test terkunci): pada fraksi label `3%`, regularisasi fisika ($\lambda = 1$) menekan RMSE uji CO dari `166,29 ± 23,39 ppm` ($\lambda = 0$) menjadi `141,07 ± 8,45 ppm` ($R^2$: `-0,116` $\to$ `+0,210`). | [`results/part3_results.json`](results/part3_results.json) |
| **Bagian 4 — P3 (UCI 308)** | `FourierNet` + `torch.autograd.grad` pada 3 kelas (`eth-1`, `ace-1`, `ace-0.1-eth-1`) mencapai $R^2 \in [0{,}9960;\, 0{,}9974]$ dengan median stabilitas $\tau_i$ **`CV = 0,1077`** serta validasi domain frekuensi di $f_b = 0{,}0768\text{ Hz}$. | [`results/part4_results.json`](results/part4_results.json) |
| **Bagian Bonus — Drift (UCI 270)** | `τ(α=0,001) = 999,5` sampel berkorelasi tertinggi dengan $\Delta R$ ($|r|=0{,}933$). Decoder fisika berlabel batch 1–2 menurunkan *relative RMSE* agregat batch 3–10 dari `6,984` (Ridge) & `5,771` (MLP) menjadi **`0,783`**. | [`results/bonus_uci270_summary.json`](results/bonus_uci270_summary.json) |

---

## Panduan Menjalankan Ulang (Verifikasi Penilai / Engineer)

### 1. Instalasi Lingkungan
```powershell
git clone https://github.com/laazuardiy9-sudo/eas-sps-pinn-enose.git
cd eas-sps-pinn-enose
python -m venv .venv
.\.venv\Scripts\Activate.ps1              # Linux/macOS: source .venv/bin/activate
pip install --default-timeout=300 torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Verifikasi Cepat (Tanpa Perlu Unduh Dataset Besar)
```powershell
python scripts/verify_all.py
```
Memeriksa kontrak impor `eas_data`/`eas_physics`/`eas_pinn`, 38 uji `enose_sps.dsp` vs SciPy, seluruh skema JSON Lampiran A, 14 figur PNG, dan `report/main.pdf`.

### 3. Unduh Dataset UCI & Reproduksi Penuh per Bagian
Data mentah UCI 322 ($\pm 600\text{ MB}$) diunduh ke `./data/` (atau arahkan lewat `$env:EAS_DATA`):
```powershell
python scripts/download_datasets.py      # Unduh uci308, uci270, dan uci322
python eas_data.py                       # Cetak & verifikasi ukuran ketiga dataset
python eas_pinn.py --part 1              # Bagian 1.1-1.6 (pra-pemrosesan & spektrum)
python eas_pinn.py --part 2              # Bagian 2 (P1 identifikasi sistem ODE)
python eas_pinn.py --part 3              # Bagian 3 (P2 masalah invers & grid 3 seed)
python eas_pinn.py --part 4              # Bagian 4 (P3 PINN autograd UCI 308)
python eas_pinn.py --part bonus          # Bagian Bonus (UCI 270 drift 36 bulan)
```

### 4. Buka Aplikasi Desktop / Command Studio Interaktif Engineer
- **Cara 1-Klik Offline (Dosen / Penguji):** Klik ganda **`Jalankan_GUI.bat`** atau **`EAS_PINN_Studio.exe`** di folder utama proyek (atau [`dashboard/launch_windows.bat`](dashboard/launch_windows.bat)). Studio langsung berjalan **100% offline** tanpa koneksi internet, menyalakan server lokal, dan membuka jendela App desktop (`Edge/Chrome --app`). Opsional: jalankan `EAS_PINN_Studio.exe --sync` bila ingin menarik revisi terbaru dari GitHub saat online.
- **Cara Terminal:**
```powershell
python dashboard/server.py --port 8050
```
Command Studio (`v3.1`) menyediakan **6 tab analitik terintegrasi**: (1) Klasifikasi & Audit 3 Datasheet, (2) Signal Lab, Duel Filter A vs B & STFT 2D, (3) Array 16-Sensor Polar Radar & PCA, (4) Simulator ODE P1, (5) Studio PINN P2 & P3 `torch.autograd`, serta (6) Bonus Drift UCI 270, Galeri 14 Figur, dan Eksekutor Live 38 Uji Unit.

---

## Sitasi Sumber Data Resmi
- **UCI 322 (`doi:10.24432/C5WP4C`):** J. Fonollosa, S. Sheik, R. Huerta, and S. Marco, *"Reservoir computing compensates slow response of chemosensor arrays exposed to fast varying gas concentrations in continuous monitoring,"* *Sensors and Actuators B: Chemical*, vol. 215, pp. 618–629, 2015.
- **UCI 308 (`doi:10.24432/C5BG7G`):** A. Ziyatdinov, J. Fonollosa, L. Fernández, A. Gutiérrez-Gálvez, S. Marco, and A. Perera, *"Bioinspired early detection through gas flow modulation in chemo-sensory systems,"* *Sensors and Actuators B: Chemical*, vol. 206, pp. 538–547, 2015.
- **UCI 270 (`doi:10.24432/C5MK6M`):** A. Vergara, S. Vembu, T. Ayhan, M. A. Ryan, M. L. Homer, and R. Huerta, *"Chemical gas sensor drift compensation using classifier ensembles,"* *Sensors and Actuators B: Chemical*, vol. 166–167, pp. 320–329, 2012.
