# Klasifikasi Kesegaran Ikan 🐟

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan tingkat kesegaran
ikan **nila**, **kembung**, dan **tuna** menjadi dua kategori — **Fresh (Segar)**
dan **Not Fresh (Tidak Segar)** — menggunakan arsitektur CNN **MobileNetV2**.

## 📁 Struktur Folder

```
klasifikasi-ikan-app/
├── app.py                  # Aplikasi utama Streamlit
├── requirements.txt        # Daftar dependensi Python
├── .gitignore
├── README.md
└── model/
    ├── README_MODEL.md
    └── klasifikasi_ikan_mobilenetv2.h5   # ⚠️ tambahkan sendiri, lihat di bawah
```

## ⚠️ Sebelum Deploy: Tambahkan File Model

File model (`.h5`) **tidak disertakan** karena ukurannya besar. Ekspor model
dari notebook training kamu, misalnya:

```python
model.save("model/klasifikasi_ikan_mobilenetv2.h5")
```

Lalu pastikan file tersebut berada di folder `model/` sebelum push ke GitHub.

> Jika file model kamu **lebih dari 100MB**, GitHub biasa akan menolaknya.
> Gunakan [Git LFS](https://git-lfs.github.com/) atau host model di layanan
> eksternal (Google Drive/Hugging Face Hub) lalu unduh otomatis di awal
> `app.py` menggunakan `gdown` atau `huggingface_hub`.

## 🚀 Cara Deploy ke Streamlit Community Cloud

1. **Buat repository GitHub baru**, lalu unggah seluruh isi folder ini
   (termasuk file model di dalam `model/`).

   ```bash
   git init
   git add .
   git commit -m "Initial commit - Klasifikasi Kesegaran Ikan"
   git branch -M main
   git remote add origin https://github.com/<username>/<nama-repo>.git
   git push -u origin main
   ```

2. Buka **[share.streamlit.io](https://share.streamlit.io)** dan login
   menggunakan akun GitHub kamu.

3. Klik **"New app"**, lalu pilih:
   - **Repository**: repo yang baru dibuat
   - **Branch**: `main`
   - **Main file path**: `app.py`

4. Klik **"Deploy"**. Streamlit akan otomatis menginstal dependensi dari
   `requirements.txt` dan menjalankan aplikasi.

5. Setelah selesai, aplikasi dapat diakses melalui URL seperti:

   ```
   https://<nama-app>.streamlit.app
   ```

## 🖥️ Menjalankan Secara Lokal

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka otomatis di `http://localhost:8501`.

## 🧠 Tentang Model

- **Arsitektur**: MobileNetV2 (transfer learning, fine-tuning dari layer index 130)
- **Kelas**: `Fresh` dan `Not Fresh`
- **Ukuran input**: 224 × 224 piksel
- **Preprocessing**: `tensorflow.keras.applications.mobilenet_v2.preprocess_input`

## ✏️ Kustomisasi Tampilan

Warna dan gaya tampilan diatur lewat blok CSS kustom di bagian atas `app.py`
(`st.markdown(..., unsafe_allow_html=True)`), meliputi:
- Header hijau (`.header-box`)
- Kartu informasi gelap (`.info-box`)
- Kotak tips biru (`.tips-box`)

Ubah kode warna hex di sana jika ingin menyesuaikan tema.

## 👩‍💻 Kredit

Sistem Klasifikasi Kesegaran Ikan MobileNetV2 — dibuat sebagai bagian dari
tugas akhir/skripsi.
