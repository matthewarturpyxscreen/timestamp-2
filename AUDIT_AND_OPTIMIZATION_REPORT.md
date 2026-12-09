# AutoTimestamp — Audit & Safe UI Optimization

Tanggal pemeriksaan: 9 Desember 2026
Basis pemeriksaan: `autotimestamp-main.zip` yang diunggah.

## Ringkasan

- 17 file Python berhasil dikompilasi dengan `py_compile`.
- Seluruh 8 modul mesin/adapter berikut byte-identical terhadap file dalam ZIP sumber: `batch_manual.py`, `batch_npsn.py`, `jpg_converter.py`, `jpg_converter_cloud.py`, `ocr_fields.py`, `pyx_geotag_templates.py`, `pyx_ocr_layout_bridge.py`, dan `pyx_image_job_guard.py`.
- Seluruh definisi fungsi dalam `app.py` tetap identik secara AST dengan ZIP sumber. Perubahan `app.py` hanya pada lapisan presentasi dan escaping teks UI.
- Tidak ada pengujian pytest yang disertakan di ZIP ini. Karena itu, kompilasi berhasil bukan pengganti pengujian integrasi/fungsional atau verifikasi langsung di Streamlit Cloud.

## Temuan audit

### Prioritas tinggi
1. **HTML injection pada detail hasil timestamp (diperbaiki).**
   `app.py` menampilkan baris teks hasil OCR/user di dalam HTML dengan `unsafe_allow_html=True`. Sebelumnya teks tersebut dimasukkan tanpa HTML escaping. Sekarang teks di-escape sebelum dirender; isi timestamp yang terlihat tetap sama, tetapi markup HTML tidak dieksekusi.

### Prioritas sedang
2. **Dua definisi `ocr_extract_text_gemini` di `app.py`.**
   Definisi kedua menimpa definisi pertama pada saat modul dimuat. Ini tidak otomatis merusak alur yang berjalan, tetapi merupakan dead code yang membingungkan saat maintenance. Tidak dihapus pada paket ini agar perubahan tetap konservatif.
3. **Dependency belum dipatok ke versi yang telah diuji.**
   `requirements.txt` memakai beberapa dependency tanpa batas versi, termasuk Streamlit, OpenCV, NumPy, Pillow, Google GenAI, Pandas, dan OpenPyXL. Update dependency di masa depan berpotensi mengubah perilaku/build. Jangan melakukan pin versi secara spekulatif; buat lock/constraints setelah versi build produksi berhasil diverifikasi.
4. **Folder tests tidak ada di arsip ini.**
   File audit JSON yang ikut ZIP merujuk pada hasil pytest terdahulu, tetapi file test aktual tidak terdapat di arsip yang diperiksa. Klaim test terdahulu tidak dapat dijalankan ulang dari paket ini.
5. **Tidak ada `.streamlit/config.toml` di ZIP.**
   Ada manifest lama yang merujuk konfigurasi tersebut, tetapi file aktual tidak ikut terarsip. Jika konfigurasi tema/server diperlukan, tambahkan secara eksplisit setelah nilai produksi dikonfirmasi; paket ini tidak mengarang konfigurasi baru.

### Catatan performa dan operasional
6. `workspace_preview.py` sudah memakai preview berukuran terbatas, thumbnail cache per sesi, serta hanya menyimpan preview hasil aktif. Ini merupakan optimasi yang baik dan dipertahankan.
7. `jpg_converter_cloud.py` sudah menggunakan `SpooledTemporaryFile` dan ZIP disk-backed untuk menekan pemakaian RAM. Dipertahankan.
8. `pyx_maintenance.py` melakukan polling dengan cache proses 30 detik dan error backoff 45 detik. Mekanisme ini membantu menghindari request eksternal pada setiap rerun; dipertahankan.
9. `app.py` menjalankan fragment heartbeat dan maintenance watcher periodik. Ini berguna untuk monitoring, tetapi menambah aktivitas periodik. Jangan menghapusnya tanpa memastikan kebutuhan telemetry/maintenance; interval dapat dievaluasi berdasarkan kebutuhan operasional.

## Perubahan yang diterapkan pada paket ini

- Menambahkan gaya Glassmorphism pada kartu, input, metrik, tombol, dan latar aplikasi.
- Menambahkan penyesuaian mobile dan `prefers-reduced-motion`.
- Menambahkan HTML escaping untuk teks timestamp yang dirender ke HTML.
- Tidak mengganti Streamlit, tidak mengubah nama menu, tidak mengubah signature fungsi mesin, dan tidak mengubah modul mesin yang disebutkan pada ringkasan.

## Arsitektur hosting

Streamlit Community Cloud menjalankan aplikasi Streamlit. Mengganti keseluruhan runtime menjadi FastAPI/Flask/Next.js bukan opsi yang kompatibel sebagai aplikasi Streamlit Cloud biasa. Opsi aman adalah mempertahankan Streamlit sebagai runtime/backend dan menggunakan CSS/HTML atau komponen frontend untuk pengalaman visual yang lebih modern.

## Rekomendasi lanjutan (belum diterapkan)

1. Jalankan test fungsional untuk satu foto, Batch Manual, Batch NPSN, OCR Gemini, konverter JPG, unduh ZIP, dan maintenance.
2. Tambahkan regression tests yang memverifikasi output timestamp dan hasil ZIP sebelum/ sesudah perubahan UI.
3. Catat versi dependency yang benar-benar sukses pada deployment Cloud, lalu buat `constraints.txt` atau lock file.
4. Ukur RAM/CPU pada file foto besar dan batch maksimum di Streamlit Cloud; jangan mengubah batas upload atau concurrency tanpa data.
5. Jika diperlukan, pisahkan frontend custom ke layanan hosting terpisah dan biarkan Streamlit tetap menjadi API/processing app — tetapi ini bukan lagi satu deployment Streamlit Cloud biasa.

## Batas verifikasi

Pemeriksaan ini dilakukan secara statis dan kompilasi lokal. Koneksi Gemini, Upstash/telemetry, Streamlit Cloud build, dan perilaku browser belum diuji live karena memerlukan Secrets, layanan eksternal, dan deployment aktual.
