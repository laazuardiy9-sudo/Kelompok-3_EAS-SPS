# Panduan Kolaborasi Git & Checklist Pekerjaan (3 Anggota)

## 1. Alur Kerja Git (Agar Tidak Bentrok saat Merge)

1. Pastikan selalu sinkron dengan `main` sebelum mulai mengerjakan:
   ```powershell
   git checkout main
   git pull origin main
   ```
2. Bekerja di **branch masing-masing** sesuai dataset:
   - Anggota 1 (UCI 308): `git checkout -b feat/uci308-flow`
   - Anggota 2 (UCI 270): `git checkout -b feat/uci270-drift`
   - Anggota 3 (UCI 322): `git checkout -b feat/uci322-dynamic`
3. Edit file di folder modul masing-masing (`src/uci308_flow/`, `src/uci270_drift/`, `src/uci322_dynamic/`) dan jangan push folder `data/` atau file mentah `*.txt`/`*.dat`/`*.csv.gz`.
4. Setelah selesai menguji:
   ```powershell
   git add -A
   git status                      # Pastikan TIDAK ada file >50 MB atau folder data/
   git commit -m "feat(uci308): implementasi bagian 1.6 dan PINN autograd bagian 4"
   git push -u origin feat/uci308-flow
   ```
5. Buat **Pull Request** di GitHub ke branch `main` agar anggota lain bisa mereview dan mengetes reproduksi di mesin mereka.

---

## 2. Aturan Wajib dari PDF (Jangan Sampai Kena Penalti!)

- **Implementasi Algoritma Materi 1–3 (`enose_sps/dsp.py`):** Dilarang memakai fungsi filter/spektrum/turunan/korelasi SciPy di dalam pipeline utama! SciPy **hanya** boleh dipakai untuk skrip verifikasi dan perbandingan galatnya wajib dilaporkan (`tests/test_dsp_vs_scipy.py`).
- **Kebocoran Data Uji:** Label data uji UCI 322 (`t >= 24000 s`) **HARUS TIDAK PERNAH** dipakai untuk pelatihan, pemilihan $\lambda$, maupun *early stopping*. Gunakan 20% terakhir rentang latih sebagai data validasi.
- **Seed:** Gunakan `SEED = 2026` dan laporkan `rerata ± simpangan baku` untuk 3 seed `[2026, 2027, 2028]` pada Bagian 3.
- **Tanda Tangan Kit Starter:** Jika dosen membagikan berkas kit starter resmi (`eas_data.py`, `eas_physics.py`, `eas_pinn.py`) di kemudian hari, pertahankan nama fungsi dan tanda tangan argumennya persis sama karena penilai akan mengimpornya langsung.
- **UCI 322 Temuan Kualitas Data:**
  1. Kanal 2 berkas `ethylene_CO` rusak ($\le 0$ pada 19,8% sampel, lonjakan $2{,}8 \times 10^4$) $\rightarrow$ keluarkan atau tangani eksplisit.
  2. Pemanasan awal $t < 1200\text{ s}$ tidak dipakai untuk pelatihan.
  3. Jitter cap waktu $\rightarrow$ interpolasi ke grid seragam 100 Hz terlebih dahulu sebelum filter/DFT.
  4. Desimasi ke 1 Hz **wajib** didahului filter anti-aliasing (ada garis interferensi $\sim 40\text{ Hz}$).
  5. Konduktansi ke resistansi (k$\Omega$) = $40000 / S_i$.
- **UCI 270 Metadata:** Laporkan verifikasi pemetaan kelas 1–6 (etanol, etilena, amonia, asetaldehida, aseton, toluena) beserta jumlah sampel dan rentang konsentrasi nyata dari berkas `.dat`.
