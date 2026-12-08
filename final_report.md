# Pseudo-Labeling for Fine-Grained Banking Intent

**Kategori proyek:** Semi-Supervised Learning  
**Dataset:** BANKING77 (77 intent layanan perbankan, Bahasa Inggris)  
**Model terpilih (Demo):** `minilm_ssl_budget_10` (dipilih berdasarkan macro-F1 validasi tertinggi di antara kandidat few-shot: `0.83808` pada `seed=123`; kandidat SSL aktif 3 putaran `minilm_ssl_budget_5` pada `seed=2026` serta referensi `minilm_sup_budget_10` dan `minilm_full` juga tersedia di [model_manifest.json](artifacts/models/model_manifest.json)).

---

## 1. Tujuan dan Ringkasan Eksekutif

Proyek ini menguji apakah **iterative pseudo-labeling** mampu meningkatkan akurasi *routing* pertanyaan nasabah berbahasa Inggris ke **77 intent** perbankan ketika data berlabel dibatasi hanya **5 contoh per intent** (385 baris) atau **10 contoh per intent** (770 baris). Kemiripan semantik yang tinggi antar-intent (misalnya `beneficiary_not_allowed` vs `failed_transfer`, `card_arrival` vs `card_delivery_estimate`, dan `why_verify_identity` vs `verify_my_identity`) menjadi uji nyata bagi kebingungan model (*confirmation bias*) saat memanfaatkan *unlabeled pool* (`U`).

### Temuan Utama (Berdasarkan Metrik Aktual Official Test, n = 3.080)

1. **Pada anggaran sangat langka (5-shot / 385 label), pseudo-labeling secara konsisten mengungguli baseline supervised:**
   - Rata-rata test macro-F1 meningkat dari `0.79169` (`minilm_sup`) menjadi **`0.79902`** (`minilm_ssl`), atau **+0.00733** pada rata-rata 3 seed (`+0.00263` pada seed 42, `+0.00782` pada seed 123, dan `+0.01156` pada seed 2026).
   - Keduanya jauh melampaui `tfidf_lr` (`0.54047`) dan `majority_baseline` (`0.00033`).
2. **Pada anggaran 10-shot (770 label), pseudo-labeling sedikit unggul di validasi namun kalah tipis di official test:**
   - Pada validasi (`n = 1.500`), `minilm_ssl` mencatat rata-rata macro-F1 **`0.83165`** vs `0.83023` pada `minilm_sup` (+0.00142), sehingga seleksi model berbasis validasi memilih `minilm_ssl_budget_10` (`seed=123`, `val_macro_f1 = 0.83808`, `test_macro_f1 = 0.85608`).
   - Pada official test (`n = 3.080`), rata-rata 3 seed `minilm_ssl` (`0.84767`, `acc = 84.87%`) sedikit di bawah `minilm_sup` (`0.84979`, `acc = 85.08%`, selisih `-0.00212`), karena pada `seed=2026` penambahan `1.768` pseudo-label menurunkan test macro-F1 sebesar `-0.00733` akibat *confirmation bias* antar-intent berdekatan, sedangkan pada `seed=42` dan `seed=123` *early stopping* mempertahankan putaran 0 (dengan `C=10.0`).
3. **Referensi Full-Label (`n = 8.496`):**
   - `minilm_full` mencapai `test_macro_f1 = 0.92679` (`accuracy = 92.70%`, `top-3 = 98.12%`), sedangkan `tfidf_full` mencapai `0.89149`. Ini menunjukkan bahwa **10-shot dengan encoder beku sudah meraih ~91.7% performa full-label**, dan mekanisme *abstain* (`threshold = 0.40`) mampu menaikkan akurasi selektif 10-shot dari `84.87%` menjadi `94.30%` pada coverage `73.93%`.

---

## 2. Sumber Data, Audit Kebocoran, dan Protokol Split

### 2.1 Sumber, Lisensi, dan Verifikasi SHA-256

Dataset berasal dari repositori PolyAI (`task-specific-datasets`, revisi `57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data`) berdasarkan publikasi Casanueva dkk. (2020) dan berlisensi **Creative Commons Attribution 4.0 International (CC BY 4.0)** pada [dataset/LICENSE.txt](dataset/LICENSE.txt).

| File Sumber | Isi Terverifikasi | SHA-256 Terhitung & Cocok |
|---|---|---|
| [dataset/categories.json](dataset/categories.json) | 77 kelas intent terurut (`0..76`) | `53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63` |
| [dataset/LICENSE.txt](dataset/LICENSE.txt) | Lisensi CC BY 4.0 | `7e7170e3cebf88a9f60c7b8421418323c09304da1af4d5e90f4da1dc1c8a2661` |
| [dataset/test.csv](dataset/test.csv) | 3.080 baris (40 baris/intent) | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` |
| [dataset/train.csv](dataset/train.csv) | 10.003 baris | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` |

### 2.2 Unit Observasi, Audit EDA, dan Aturan Pembersihan

- **Unit observasi:** satu *utterance* pertanyaan nasabah berbahasa Inggris (`text`) yang dipetakan ke tepat satu intent (`category`) dari 77 kelas pada `categories.json`.
- **Kelengkapan & nilai kosong:** `0` baris null/kosong pada `train.csv` maupun `test.csv`; himpunan kategori kedua file identik 100% dengan `categories.json`.
- **Distribusi panjang teks:**
  - `train_clean` (`n = 9.996`): panjang karakter min `13`, rata-rata `59.48`, median `47.0`, p95 `152.0`, maks `433`; panjang kata min `2`, rata-rata `11.95`, median `10.0`, p95 `29.25`, maks `79`.
  - `test_official` (`n = 3.080`): panjang karakter min `13`, rata-rata `54.23`, median `45.0`, p95 `124.0`, maks `368`; panjang kata min `2`, rata-rata `10.95`, median `9.0`, p95 `24.0`, maks `69`.
- **Duplikat internal & konflik label:** setelah normalisasi *casefold* dan kompresi spasi (`norm_text`), ditemukan **`4` duplikat ternormalisasi** di `train.csv` (seluruhnya hanya berbeda karakter newline `\n`) dan **`1` duplikat ternormalisasi** di `test.csv` (`row_id` `1441` dan `1461` pada `atm_support`), dengan **`0` konflik label** (`norm_text` berlabel ganda). Aturan konflik tetap didefinisikan: grup `norm_text` dengan >1 kategori akan dikeluarkan dari train pool.
- **Pencegahan kebocoran lintas split:** ditemukan **`7` teks unik ternormalisasi** (`7` baris di `train.csv`) yang identik dengan baris di `test.csv` (`pin_blocked`, `card_acceptance` ×2, `compromised_card`, `atm_support`, `change_pin`, `country_support`). Ketujuh baris tersebut dikeluarkan dari pool train (`10.003 → 9.996` baris, tersimpan di [removed_overlap_rows.csv](artifacts/processed/removed_overlap_rows.csv)), sementara `test.csv` (`3.080` baris) dipertahankan utuh sebagai **Official Test**.

### 2.3 Protokol Partisi dan Karantina Pool `U`

1. Dari `9.996` baris `train_clean`, dibentuk partisi **Validation (~15%)** menggunakan `StratifiedShuffleSplit(test_size=0.15, random_state=42)` pada grup `norm_text` unik sehingga duplikat internal tidak pernah terbelah antar-partisi: menghasilkan **`8.496` baris `train_pool`** (min `30`, max `159`, rata-rata `110.34`, median `108.0` per intent) dan **`1.500` baris `val`** (min `5`, max `28`, rata-rata `19.48` per intent).
2. Pada setiap seed (`42, 123, 2026`), dibentuk subset berlabel `L` secara bertingkat dari teks ternormalisasi unik di `train_pool`:
   - **5-shot:** `5 × 77 = 385` berlabel `L`, **`8.111` baris `U`** (pool tak berlabel).
   - **10-shot:** `10 × 77 = 770` berlabel `L`, **`7.725` baris `U`** (1 pasangan duplikat `\n` ikut dieksklusi dari `U` saat kembarannya terpilih ke `L` agar tidak terjadi kebocoran duplikat).
3. Label asli `U` disimpan terpisah dan **dikarantina penuh** dari training, tuning hyperparameter, dan seleksi pseudo-label. Seluruh artefak split tersimpan di [artifacts/processed/](artifacts/processed/dataset_audit.json).

---

## 3. Arsitektur Model, Konfigurasi Final, dan Protokol SSL

### 3.1 Lingkungan Pelatihan & Kapasitas Komputasi

- **Perangkat keras & OS:** Windows, CPU 16 *logical cores* (`CUDA: False` pada build PyTorch standar; seluruh pelatihan memakai profil CPU ringan).
- **Versi perangkat lunak:** Python `3.12.10`, `torch 2.15.0+cpu`, `sentence-transformers 6.3.0`, `transformers 5.26.0`, `scikit-learn 1.9.1`, `pandas 3.1.2`, `numpy 2.5.5`, `streamlit 1.68.0`, `matplotlib 3.11.2`.
- **Durasi eksekusi penuh (`src/train_eval.py`):** `224.57` detik (prekomputasi embedding beku `all-MiniLM-L6-v2` 384-d L2-ternormalisasi membutuhkan `44.04` detik untuk `13.076` kalimat).

### 3.2 Pembanding dan Model Terkunci ([frozen_config.json](artifacts/metrics/frozen_config.json))

- **Majority Baseline:** `DummyClassifier(strategy="most_frequent")`.
- **TF-IDF + Logistic Regression:** `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` di-*fit* hanya pada partisi berlabel yang diizinkan (`L` atau `train_pool`), diikuti `LogisticRegression(max_iter=1000)` dengan tuning `C ∈ {1, 5, 10, 20, 50}` pada `val` macro-F1 (`C=50.0` untuk 5-shot, `C=20.0` untuk 10-shot dan full).
- **MiniLM Supervised (`minilm_sup`):** Encoder beku `sentence-transformers/all-MiniLM-L6-v2` (384 dimensi) + `LogisticRegression(max_iter=1000)` (`C=50.0` untuk 5-shot, `C=10.0` untuk 10-shot, `C=20.0` untuk full).
- **MiniLM Iterative Pseudo-Labeling (`minilm_ssl`):**
  - Memakai encoder beku dan arsitektur `LogisticRegression` yang sama, anggaran `L` identik, dan **maksimal 3 putaran**.
  - **Aturan seleksi:** `top1_prob >= tau_conf` dan `(top1_prob - top2_prob) >= tau_margin`, dibatasi `max_per_intent = 10` per putaran (diurutkan berdasarkan `top1 + 0.1 * margin`), **pencegahan pemilihan ulang** (indeks terpilih dihapus permanen dari kandidat `U`), bobot sampel pseudo-label `w_pl = 0.25` (dibanding `1.0` untuk label emas), serta **early stopping** jika kandidat habis atau `val_macro_f1` turun `> 0.004` di bawah skor validasi terbaik (checkpoint dengan `val_macro_f1` tertinggi dipilih).
  - **Konfigurasi final hasil tuning validasi:**
    - **5-shot:** `C = 20.0`, `max_per_intent = 10`, `w_pl = 0.25`, `tau_conf = 0.35`, `tau_margin = 0.10` (`mean_val_macro_f1 = 0.77696`).
    - **10-shot:** `C = 10.0`, `max_per_intent = 10`, `w_pl = 0.25`, `tau_conf = 0.75`, `tau_margin = 0.35` (`mean_val_macro_f1 = 0.83164`).

---

## 4. Hasil Evaluasi dan Analisis

### 4.1 Ringkasan Metrik Eksperimen ([experiment_summary.csv](artifacts/metrics/experiment_summary.csv) & [experiment_results.csv](artifacts/metrics/experiment_results.csv))

Seluruh metrik test dihitung pada **Official Test (`n = 3.080`, 40/intent)**, disertai uji sensitivitas pada **Dedup Test (`n = 3.079`)** dan **No-Overlap Test (`n = 3.073`)**.

| Pendekatan | Anggaran | Runs | Val Macro-F1 (Mean ± Std) | Test Macro-F1 (Mean ± Std) | Test Acc | Top-3 Acc | Dedup Test F1 | No-Overlap Test F1 | Mean PL Terpilih |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_baseline` | 5 (385) | 3 | `0.00039 ± 0.00000` | `0.00033 ± 0.00000` | `1.30%` | `3.90%` | `0.00033` | `0.00033` | 0.0 |
| `tfidf_lr` | 5 (385) | 3 | `0.51470 ± 0.02227` | `0.54047 ± 0.01777` | `54.58%` | `75.23%` | `0.54051` | `0.53987` | 0.0 |
| `minilm_sup` | 5 (385) | 3 | `0.77058 ± 0.01105` | `0.79169 ± 0.00633` | `79.23%` | `92.36%` | `0.79173` | `0.79152` | 0.0 |
| **`minilm_ssl`** | **5 (385)** | **3** | **`0.77697 ± 0.01356`** | **`0.79902 ± 0.00989`** | **`79.92%`** | **`92.62%`** | **`0.79907`** | **`0.79891`** | **1.278.7** |
| `tfidf_lr` | 10 (770) | 3 | `0.64901 ± 0.01354` | `0.68178 ± 0.00761` | `68.25%` | `85.95%` | `0.68178` | `0.68133` | 0.0 |
| **`minilm_sup`** | **10 (770)** | **3** | `0.83023 ± 0.01030` | **`0.84979 ± 0.00905`** | **`85.08%`** | **`95.52%`** | **`0.84978`** | **`0.84966`** | **0.0** |
| `minilm_ssl` | 10 (770) | 3 | **`0.83165 ± 0.00898`** | `0.84767 ± 0.01303` | `84.87%` | `95.36%` | `0.84765` | `0.84752` | 589.3 |
| `tfidf_full` | Full (8.496) | 1 | `0.87057` | `0.89149` | `89.12%` | `96.75%` | `0.89147` | `0.89117` | 0.0 |
| `minilm_full` | Full (8.496) | 1 | `0.90001` | `0.92679` | `92.70%` | `98.12%` | `0.92679` | `0.92665` | 0.0 |

**Selisih SSL vs Supervised per Seed (`minilm_ssl - minilm_sup` pada Test Macro-F1):**
- **5-shot:** Seed `42`: `+0.00263` (`0.78763` vs `0.78500`); Seed `123`: `+0.00782` (`0.80540` vs `0.79758`, round 2 dengan `1.540` PL); Seed `2026`: **`+0.01156`** (`0.80404` vs `0.79248`, round 3 dengan `2.296` PL).
- **10-shot:** Seed `42`: `-0.00354` (`0.85428` vs `0.85782`); Seed `123`: `+0.00451` (`0.85608` vs `0.85157`); Seed `2026`: `-0.00733` (`0.83266` vs `0.83999`, round 3 dengan `1.768` PL).

### 4.2 Audit Pseudo-Label Pasca-Freeze & Ablasi Threshold ([ssl_round_diagnostics.csv](artifacts/metrics/ssl_round_diagnostics.csv), [ssl_threshold_ablation.csv](artifacts/metrics/ssl_threshold_ablation.csv))

- **Akurasi pseudo-label (diukur terhadap label tersembunyi `U` sesudah konfigurasi dibekukan):**
  - **5-shot:** Putaran 1 (`770` PL/seed): akurasi `97.1%–97.7%`; Putaran 2 (`1.538–1.540` kumulatif): `96.5%–97.4%`; Putaran 3 (`2.296–2.301` kumulatif): `95.4%–96.5%` — **0 intent hilang (`77/77` kelas terwakili)**.
  - **10-shot:** Karena ambang lebih ketat (`tau_conf=0.75, tau_margin=0.35`), akurasi kumulatif mencapai **`98.9%–99.5%`**, namun beberapa intent tidak lolos seleksi pada pool eksekusi ([ssl_missing_intents.csv](artifacts/metrics/ssl_missing_intents.csv)): `topping_up_by_card` absen di semua 3 seed (`6` intent hilang di seed 42 putaran 1, `2` di seed 123 putaran 2, dan `1` di seed 2026 putaran 3).
- **Sensitivitas threshold (`ssl_threshold_ablation.csv`):** Pada 5-shot, bobot `w_pl = 0.25` konsisten mengungguli `w_pl = 0.50` (`+0.0056` vs `+0.0025` pada `C=20, tau=0.35/0.10`), karena bobot terlalu besar membuat ratusan pseudo-label mendominasi 385 label emas.

### 4.3 Coverage vs Akurasi Selektif (Opsi Abstain) ([abstain_coverage.csv](artifacts/metrics/abstain_coverage.csv))

| Ambang Confidence | `minilm_ssl` 5-shot (Cov / Sel. Acc) | `minilm_sup` 5-shot (Cov / Sel. Acc) | `minilm_ssl` 10-shot (Cov / Sel. Acc) | `minilm_full` (Cov / Sel. Acc) |
|---:|---:|---:|---:|---:|
| `0.0` (tanpa abstain) | `100.0% / 79.92%` | `100.0% / 79.23%` | `100.0% / 84.87%` | `100.0% / 92.69%` |
| `0.3` | `83.66% / 87.16%` | `84.50% / 86.48%` | `84.59% / 91.66%` | `98.60% / 93.55%` |
| `0.4` | `72.73% / 90.87%` | `74.68% / 90.07%` | `73.93% / 94.30%` | `96.59% / 94.45%` |
| `0.6` | `51.46% / 95.84%` | `53.52% / 95.26%` | `50.49% / 97.64%` | `90.03% / 96.57%` |

### 4.4 Per-Intent, Pasangan Tertukar, Contoh Sukses & Gagal, serta Keterbatasan

- **Performa per-intent ([per_intent_metrics.csv](artifacts/metrics/per_intent_metrics.csv)):** Pada `minilm_ssl` 10-shot, intent terbaik meliputi `edit_personal_details` (`F1 = 1.000`), `verify_top_up` (`0.996`), dan `verify_source_of_funds` (`0.988`); intent terlemah adalah `topping_up_by_card` (`0.648`), `beneficiary_not_allowed` (`0.652`), dan `card_payment_not_recognised` (`0.693`).
- **Pasangan intent tertukar ([confused_pairs.csv](artifacts/metrics/confused_pairs.csv)):** Pada `minilm_ssl` 10-shot (3 seed, support `120`/intent), pasangan teratas adalah `beneficiary_not_allowed → failed_transfer` (`36` salah, `30.0%`), `card_arrival → card_delivery_estimate` (`24`, `20.0%`), `pending_transfer → transfer_timing` (`23`, `19.2%`), dan `declined_transfer → declined_card_payment` (`20`, `16.7%`).
- **Contoh sukses & gagal aktual (`minilm_ssl`, 10-shot, seed 42, [test_predictions.csv](artifacts/metrics/test_predictions.csv)):**
  - *Sukses:* `row_id=515` (`"How old do my children need to be to open an account?"` → `age_limit`, conf `0.9704`); `row_id=594` (`"How can I fix a problem where contactless isn't working?"` → `contactless_not_working`, conf `0.9690`).
  - *Gagal:* `row_id=2763` (`"Where do I find the exchange rate?"` — label asli `exchange_charge`, prediksi `exchange_rate`, conf `0.8405`); `row_id=2637` (`"how many transactions can i make with a disposable card"` — label asli `get_disposable_virtual_card`, prediksi `disposable_card_limits`, conf `0.8336`).
- **Keterbatasan dan asumsi:**
  1. Official test seimbang ketat (`40` contoh per intent) dan **tidak memiliki kelas out-of-scope (OOS)**, sehingga ambang *abstain* pada produksi nyata hanya menjadi penyaring kepercayaan internal, bukan detektor domain luar terkalibrasi OOS.
  2. Encoder `all-MiniLM-L6-v2` dibekukan (tanpa *fine-tuning* end-to-end) untuk menjaga efisiensi CPU; perbedaan nuansa halus seperti *charge* vs *rate* sering terpetakan berdekatan di ruang embedding statis.

---

## 5. Visualisasi Analitis dan Tangkapan Layar Aplikasi

### 5.1 Grafik Analitis Wajib (`figures/`)

- [dukungan-intent.png](figures/dukungan-intent.png) — Distribusi 77 intent pada train bersih (`2200 × 3700 px`, `200 dpi`).
- [f1-per-anggaran.png](figures/f1-per-anggaran.png) — Perbandingan macro-F1 baseline, SSL, dan full-label dengan variasi 3 seed (`2400 × 1240 px`, `200 dpi`).
- [pasangan-intent-tertukar.png](figures/pasangan-intent-tertukar.png) — Pasangan intent paling sering tertukar beserta support (`2400 × 1520 px`, `200 dpi`).
- [cakupan-pseudo-label.png](figures/cakupan-pseudo-label.png) — Volume, cakupan kelas, dan kemurnian pseudo-label per putaran (`2580 × 1141 px`, `200 dpi`).
- [abstain-coverage.png](figures/abstain-coverage.png) — Kurva *coverage* vs akurasi selektif untuk opsi *abstain* (`2200 × 1240 px`, `200 dpi`).

### 5.2 Tabel QA Tangkapan Layar Full-Page & 16:9 (`streamlit/screenshots/`, [screenshot_qa.json](artifacts/metrics/screenshot_qa.json))

| Rute | Halaman | Dimensi Full Page (px) | Dimensi 16:9 (px) | State Visual | Status QA | Tautan |
|---|---|---|---|---|---|---|
| `/ikhtisar` | Ikhtisar | `2880 × 6596` | `3840 × 2160` | Audit 77 intent, tabel kemiripan, grafik dukungan penuh | `PASS` (0 error, 0 overflow) | [Full Page](<streamlit/screenshots/full page/01-ikhtisar-full-page.png>) · [16:9](<streamlit/screenshots/16 9/01-ikhtisar-16-9.png>) |
| `/evaluasi` | Evaluasi | `2880 × 3348` | `3840 × 2160` | Filter semua anggaran/seed, tabel metrik, grafik F1 | `PASS` (0 error, 0 overflow) | [Full Page](<streamlit/screenshots/full page/02-evaluasi-full-page.png>) · [16:9](<streamlit/screenshots/16 9/02-evaluasi-16-9.png>) |
| `/demo` | Demo | `2880 × 2964` | `3840 × 2160` | Klik `Contoh 2` + `Prediksi Intent`, Top-3 & status *Perlu Tinjauan* | `PASS` (0 error, 0 overflow) | [Full Page](<streamlit/screenshots/full page/03-demo-full-page.png>) · [16:9](<streamlit/screenshots/16 9/03-demo-16-9.png>) |
| `/galeri-kesalahan` | Galeri Kesalahan | `2880 × 4540` | `3840 × 2160` | `minilm_ssl \| 10` seed 42, grafik, pasangan tertukar, paginasi error | `PASS` (0 error, 0 overflow) | [Full Page](<streamlit/screenshots/full page/04-galeri-kesalahan-full-page.png>) · [16:9](<streamlit/screenshots/16 9/04-galeri-kesalahan-16-9.png>) |

---

## 6. Reproduksi End-to-End dan Verifikasi

### 6.1 Jalur Checkpoint & Artefak Utama

- Checkpoint terpilih Demo: `artifacts/models/minilm_ssl_budget_10.pkl` (bersama `minilm_ssl_budget_5.pkl`, `minilm_sup_budget_5.pkl`, `minilm_sup_budget_10.pkl`, `minilm_full.pkl` di [artifacts/models/model_manifest.json](artifacts/models/model_manifest.json)).
- Prediksi evaluasi tersimpan: [artifacts/metrics/test_predictions.csv](artifacts/metrics/test_predictions.csv).

### 6.2 Urutan Perintah Teruji dari Root Proyek

```powershell
# 1. Setup virtual environment (Python 3.12) & dependensi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\playwright.exe install chromium

# 2. Smoke run terisolasi (opsional untuk uji cepat)
.\.venv\Scripts\python.exe -m src.prepare_data --smoke
.\.venv\Scripts\python.exe -m src.train_eval --smoke

# 3. Persiapan data, audit kebocoran, dan split deterministik
.\.venv\Scripts\python.exe -m src.prepare_data

# 4. Pelatihan, tuning validasi, dan evaluasi penuh
.\.venv\Scripts\python.exe -m src.train_eval

# 5. Ekspor 5 grafik analitis PNG
.\.venv\Scripts\python.exe -m scripts.export_charts

# 6. Jalankan aplikasi Streamlit (Demo interaktif)
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py

# 7. Tangkap layar full-page & verifikasi end-to-end
.\.venv\Scripts\python.exe -m scripts.capture_screenshots
.\.venv\Scripts\python.exe -m src.verify_pipeline
```

### 6.3 Hasil Verifikasi Akhir

Pengujian [src/verify_pipeline.py](src/verify_pipeline.py) lulus seluruhnya (`exit code 0`):
- Verifikasi SHA-256 dan skema 4 file sumber dataset: **PASS**.
- Determinisme pembuatan split pada eksekusi ulang (`smoke` run 1 vs run 2): **PASS**.
- Nol kebocoran lintas split (`train_pool`, `val`, `test_official`, serta `L` vs `U`) dan ketepatan anggaran `5`/`10` per intent pada semua seed: **PASS**.
- Konsistensi inferensi `src.inference.predict_intent` vs Demo UI untuk `"Why was I charged an extra fee when paying in foreign currency?"` (`transfer_fee_charged`, conf `0.1907`, `needs_review=True`, margin `0.0291`) serta penolakan input kosong/pendek/terlalu panjang: **PASS**.
- Validasi 5 grafik PNG (`width >= 2200 px`) dan 4 screenshot full-page (`2880 px` lebar, `0` error/overflow): **PASS**.
