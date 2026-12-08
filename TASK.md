# Pseudo-Labeling for Fine-Grained Banking Intent

**Kategori proyek** · Semi-Supervised Learning

Uji apakah pseudo-labeling meningkatkan routing pertanyaan nasabah ke 77 intent dengan hanya 5 atau 10 contoh berlabel per intent. Intent yang serupa memberi kasus nyata untuk menguji kebingungan model.

## 1. Ruang lingkup dan persiapan

Jalankan proyek ini sampai model terlatih, evaluasi terukur, aplikasi Streamlit berfungsi, seluruh PNG diverifikasi, dan `final_report.md` berisi hasil aktual. Kerjakan dari folder tempat `TASK.md` berada. Gunakan judul bahasa Inggris di atas untuk aplikasi dan laporan, serta Bahasa Indonesia untuk penjelasan pengguna.

- Periksa ruang disk, Python yang kompatibel dengan pustaka, RAM dan ketersediaan GPU. Buat virtual environment dan bekukan versi dependensi yang berhasil dipakai dalam `requirements.txt`. Simpan seed, parameter, perangkat dan versi paket. Pakai profil CPU ringan bila perlu dan laporkan kapasitas pelatihan yang benar-benar digunakan.
- Sediakan jalur Python yang bisa dijalankan ulang dari root untuk persiapan, training/evaluasi, ekspor grafik dan tangkapan layar. Buat smoke run dengan input kecil yang sengaja dipisahkan dari eksperimen penuh. Tangani encoding UTF-8, path Windows dan Linux, seed, kegagalan baca dan format yang tidak valid.
- Perlakukan file dalam `dataset/` sebagai sumber. Verifikasi SHA-256 dalam tabel lalu simpan data olahan, ID/split, catatan duplikat dan mapping label di `artifacts/`. Simpan jumlah data sebelum dan setelah setiap perubahan. Definisikan unit observasi, target atau sasaran generasi, batasan penggunaan serta metrik utama.
- Jalankan EDA sebelum training. Simpan ringkasan ukuran, isi kosong, duplikat, distribusi panjang dan label atau atribut, serta potensi kebocoran dan mismatch lintas split. Gunakan diagnosis test untuk pelaporan setelah protokol dibekukan. Fit preprocessing yang dipelajari hanya pada partisi train yang diizinkan.
- Setelah pelatihan, simpan checkpoint/model, tokenizer atau vectorizer, skema output, log training, tabel metrik dan prediksi evaluasi. Catat konfigurasi final serta cara pemilihan model. Masukkan model terpilih dan preprocessing yang sama ke aplikasi. Jika kandidat utama kalah dari baseline, laporkan hasil keduanya dan jelaskan model yang didemokan.

## 2. Dataset lokal dan sumber

**BANKING77** · Bahasa Inggris · 10.003 train dan 3.080 test untuk 77 intent

| File di `dataset/` | Isi terverifikasi | SHA-256 |
|---|---|---|
| [categories.json](dataset/categories.json) | Daftar kategori | `53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63` |
| [LICENSE.txt](dataset/LICENSE.txt) | Dokumentasi sumber | `7e7170e3cebf88a9f60c7b8421418323c09304da1af4d5e90f4da1dc1c8a2661` |
| [test.csv](dataset/test.csv) | 3.080 record | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` |
| [train.csv](dataset/train.csv) | 10.003 record | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` |

- [Repositori PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), revisi `57ec275d8078af65b7731c2a98be812d844a6d6b`. Gunakan atribusi Casanueva dkk. (2020) dan lisensi CC BY 4.0 dalam `dataset/LICENSE.txt`. [Paper BANKING77](https://aclanthology.org/2020.nlp4convai-1.5/).

## 3. Protokol proyek dan halaman aplikasi

### Data, fitur, dan eksperimen

1. Baca `text` sebagai input dan `category` sebagai target. Cocokkan himpunan kelas dengan `categories.json` dan simpan urutan kelas model. Profilkan distribusi 77 intent, panjang, teks kosong, kemiripan antarkelas, serta duplikat dan label konflik. Pemeriksaan awal dengan casefold dan normalisasi spasi menemukan tujuh teks unik yang sama di train dan test.
2. Pertahankan test resmi. Singkirkan padanan normalisasi test dari pool train sebelum membentuk validation internal yang stratified sekitar 15%, dengan grup teks ternormalisasi tetap satu partisi. Catat jumlah row yang dikeluarkan dan aturan konflik. Lakukan audit sensitivitas pada subset test dengan duplikat internal dikelompokkan bila relevan.
3. Gunakan seed 42, 123, 2026. Bentuk subset latih bertingkat 5 dan 10 contoh berlabel per intent setelah pembagian. Pastikan 77 kelas terwakili dan laporkan anggaran aktual. Simpan ID/seed dan sembunyikan label pool U dari seluruh proses training, tuning, dan pseudo-label selection. Jangan gunakan test untuk memilih checkpoint apa pun.
4. Buat majority/sanity check, TF-IDF + logistic regression, dan sentence encoder beku (misalnya MiniLM) + classifier linear supervised. Bandingkan dengan iterative pseudo-labeling memakai encoder dan classifier yang sama, anggaran label identik, serta maksimal tiga putaran. Gunakan threshold confidence dan margin top-1 vs top-2, batasi pseudo-label per intent, cegah pemilihan ulang, dan catat bobot pseudo-label serta aturan early stop. Tuning berdasarkan macro-F1 validation dan laporkan sensitivitas ke threshold. Latih juga model dengan semua label train sebagai pembanding.
5. Laporkan macro-F1 sebagai metrik utama, accuracy, top-3 accuracy, per-intent precision/recall/F1, dan selisih SSL terhadap supervised pada seed yang sama. Tambahkan coverage dan accuracy untuk opsi abstain. Ukur akurasi pseudo-label menggunakan label tersembunyi hanya sesudah seluruh konfigurasi dibekukan. Laporkan intent yang hilang dari pseudo-label pool, error antar intent berdekatan dan keterbatasan karena test terdiri dari 40 contoh per intent serta tidak menyediakan kelas out-of-scope.

### Grafik PNG wajib

- `dukungan-intent.png` untuk distribusi jumlah data latih per intent dengan label terbaca.
- `f1-per-anggaran.png` untuk macro-F1 baseline, SSL dan full-label dengan variasi seed.
- `pasangan-intent-tertukar.png` untuk pasangan intent yang paling sering keliru dengan support.
- `cakupan-pseudo-label.png` untuk sebaran pseudo-label per putaran.
- `abstain-coverage.png` untuk hubungan cakupan dan akurasi prediksi yang diterima.

### Konten tiap halaman Streamlit

- **Ikhtisar** menampilkan 77 intent, distribusi dan protokol 5/10 label.
- **Evaluasi** memiliki filter anggaran, pendekatan, seed dan intent. Tampilkan macro-F1, accuracy, top-3 dan coverage.
- **Demo** menerima pertanyaan sintetis berbahasa Inggris, menjalankan checkpoint lokal, menampilkan tiga intent dan confidence, serta status perlu tinjauan bila skor rendah. Sediakan contoh tanpa data rekening.
- **Galeri Kesalahan** menampilkan pasangan intent yang tertukar dan contoh terpilih, dengan filter kelas asli, kelas prediksi dan confidence.

## 4. Struktur hasil dan cara menjalankan

Gunakan struktur berikut dari root proyek. Tambahkan modul seperlunya dan dokumentasikan perintah yang benar-benar telah diuji di `final_report.md`.

```text
TASK.md
dataset/                           file sumber yang sudah tersedia
src/                               persiapan, training, evaluasi dan inferensi bersama
scripts/                           utilitas ekspor grafik dan tangkapan layar
artifacts/
  processed/                       data kerja dan manifest split
  models/                          checkpoint serta tokenizer atau pipeline
  metrics/                         tabel hasil, log eksperimen dan prediksi
visualizations/                    grafik analitis PNG
.streamlit/config.toml             konfigurasi tema
app.py                             entry point aplikasi multipage
screenshots/                       tangkapan layar aplikasi PNG
requirements.txt                   versi dependensi yang dapat dipasang ulang
final_report.md                    laporan hasil akhir proyek
```

- Sediakan urutan perintah instalasi, persiapan data, training, evaluasi, ekspor chart, jalankan aplikasi, dan tangkap layar. Jalankan aplikasi dari root dengan `python -m streamlit run app.py`. Beri pesan yang dapat ditindaklanjuti saat model atau tabel metrik hilang.
- Gunakan metrik yang sudah disimpan untuk halaman evaluasi dan muat checkpoint lokal untuk demo interaktif. Gunakan caching untuk model atau data besar. Validasi input kosong, terlalu panjang dan format salah. Tetapkan batas yang eksplisit, pertahankan status form secara wajar, dan tampilkan label serta satuan metrik. Uji bahwa filter dan unduhan menghasilkan data yang sesuai.
- Tetapkan `[theme]` dengan `base = "dark"` pada `.streamlit/config.toml`. Terapkan tema gelap pula pada chart, legenda, tabel dan input. Gunakan navigasi jelas, kontras teks yang terbaca, layout tanpa overflow horizontal, dan halaman demonstrasi yang langsung dapat digunakan. Uji seluruh rute dari sesi baru serta navigasi antarhalaman. Gunakan empat halaman yang ditetapkan pada bagian 3.

## 5. Ekspor PNG dan tangkapan layar full page

1. Ekspor **semua grafik wajib** ke `visualizations/` sebagai PNG asli dari skrip grafik, misalnya dengan Matplotlib atau Plotly + Kaleido. Simpan ukuran dan metode ekspor. Gunakan resolusi minimal 1.600 px lebar atau sekitar 200 dpi untuk grafik berukuran wajar. Periksa judul, label sumbu, tick, legenda, anotasi, margin dan kontras pada file akhir.
2. Jalankan Streamlit lokal, buka navigasi, dan inventarisasi semua rute yang bisa diakses. Gunakan Playwright Chromium atau alat browser yang mendukung full-page dengan viewport desktop awal **1.440 × 1.000 CSS px** dan scale **2×**. Gunakan keadaan visual yang bisa direproduksi. Buka panel yang mengandung konten utama. Untuk Demo, isi contoh aman, jalankan inferensi dan tunggu hasil muncul.
3. Untuk setiap rute, catat URL, judul, konten akhir halaman dan widget yang harus terlihat. Tunggu heading/rute, font, grafik dan data siap, lalu periksa spinner, error dan console. Scroll kontainer halaman sampai bawah bila diperlukan untuk memicu konten lazy-load, kemudian kembalikan posisi scroll ke atas sebelum menangkap.
4. Simpan satu full-page PNG per halaman, misalnya `screenshots/01-ikhtisar-full-page.png`, `02-evaluasi-full-page.png`, `03-demo-full-page.png`, dan `04-galeri-kesalahan-full-page.png`. Tangkap juga tiap rute tambahan bila dibuat. Gunakan `full_page=True` jika seluruh dokumen benar-benar bisa ditangkap. Periksa scroll container Streamlit dengan membandingkan `scrollHeight` dan `clientHeight`; bila konten berada pada scroller internal, sesuaikan tinggi viewport ke tinggi konten pada lebar tetap atau perluas scroller saat capture tanpa mengubah susunan UI. Untuk halaman yang melebihi batas browser, gunakan penjahitan tile yang tervalidasi sebagai PNG utuh, dengan top/bottom dan sidebar konsisten.
5. Verifikasi setiap gambar baik dalam tampilan keseluruhan maupun zoom 100%. Pastikan judul, navigasi, konten pertama dan terakhir, chart, legenda, serta bagian bawah halaman terlihat. Periksa tidak ada label, kartu, tabel atau panel yang terpotong, tile berulang, scroll horizontal, area kosong akibat salah ukuran, atau overlap. Gunakan wrapping/paginasi yang jelas untuk tabel dalam UI dan pastikan area preview utuh. Betulkan layout atau capture lalu tangkap ulang bila perlu. Catat dimensi piksel, rute, state, metode, dan status QA setiap PNG dalam laporan.

[Rujukan tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming) · [Rujukan screenshot Playwright](https://playwright.dev/docs/screenshots).

## 6. Laporan dan verifikasi akhir

Isi `final_report.md` dengan hasil yang dapat diperiksa:

1. Judul, tujuan, ringkasan hasil dan model terpilih berdasarkan metrik aktual.
2. Sumber dan lisensi, ukuran data asli dan hasil audit, skema, distribusi, aturan cleaning, protokol split dan pencegahan leakage.
3. Baseline, arsitektur, fitur/tokenizer, parameter, seed, perangkat, durasi, dan metode pemilihan. Untuk SSL, tambahkan anggaran label, aturan karantina label, penerimaan pseudo-label dan ablasinya.
4. Tabel metrik dengan split, support atau denominator, variasi yang relevan, serta interpretasi perbandingan. Tautkan prediksi tersimpan, contoh sukses dan gagal, keterbatasan dan anggapan. Gunakan angka yang bersumber dari file metrik.
5. Tautan relatif ke masing-masing grafik PNG dan semua screenshot halaman. Sertakan tabel QA tangkapan layar, langkah menjalankan demo, setup environment, perintah reproduksi end-to-end, dan jalur checkpoint.
6. Uji eksekusi dari environment bersih sejauh layak. Jalankan smoke test loader dan inferensi, pastikan pemisahan data bertahan saat diulang, cocokkan output demo dengan pipeline inferensi untuk contoh yang sama, lalu buka tiap rute dan PNG. Periksa tautan relatif dan isi laporan sebelum menandai selesai. Jika ada kegagalan, perbaiki dan ulangi pemeriksaannya. Catat batasan teknis yang masih tersisa dengan langkah yang sudah dicoba.
