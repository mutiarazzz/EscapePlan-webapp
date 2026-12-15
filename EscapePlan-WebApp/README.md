# EscapePlan — Web App Rekomendasi Destinasi Wisata

Deploy model clustering (K-Means, k = 8) dari notebook Tahap 3 menjadi web app Streamlit.

## Struktur
```
app.py              # Streamlit: halaman utama (memuat web/index.html) + halaman /tentang-model (grafik segmen)
web/index.html      # Tampilan web: intro, formulir preferensi, hasil, detail destinasi, paket trip
recommender.py      # Logika model (memuat .joblib, prediksi klaster K-Means, ekspor hasil model ke web)
.streamlit/         # Tema warna (tosca nusantara)
train_model.py      # Membuat ulang artefak model dari dataset Kaggle (replika notebook)
artifacts/          # Model .joblib + CSV hasil clustering (dipakai app)
data/               # Dataset mentah dari Kaggle
requirements.txt
```

## Cara kerja singkat
Saat app dibuka, `recommender.py` menjalankan model K-Means untuk setiap kombinasi pilihan user
(gaya liburan × rentang harga × lokasi) dan mengirim hasilnya bersama data destinasi ke `web/index.html`.
Halaman web lalu menyaring, mengurutkan (60% rating + 40% kemiripan fitur), dan menyusun paket trip.
Foto destinasi diambil dari Wikimedia Commons; tempat tanpa foto sendiri diberi label "Foto ilustrasi".

## Menjalankan lokal
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt kagglehub
.venv/bin/python train_model.py      # opsional, artefak sudah tersedia
.venv/bin/streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (gratis)
1. Buat repository baru di GitHub, lalu push seluruh isi folder ini (termasuk folder `artifacts/`).
2. Buka https://share.streamlit.io, login dengan akun GitHub.
3. Klik **Create app** → pilih repository, branch `main`, file utama `app.py`.
4. Di **Advanced settings**, pilih Python 3.11, lalu klik **Deploy**.
5. Link publik (`https://<nama-app>.streamlit.app`) bisa dicantumkan di laporan.
