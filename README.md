# Inspeksi Mutu Otomatis Produk Cor Logam dengan Analitik Citra

Proyek UAS mata kuliah **Image Analytics**, Magister Manajemen Universitas Padjadjaran (Kelas Jakarta).

Proyek ini memakai foto tampak atas **impeller pompa celup** hasil pengecoran logam untuk memisahkan produk **baik** dan **cacat** secara otomatis. Impeller adalah komponen berputar di dalam pompa yang mendorong air. Karena dibuat dengan menuang logam cair ke cetakan, produk ini rawan cacat seperti lubang gas, retak, atau tepi yang tidak rata.

## Ringkasan hasil (data uji resmi, 715 citra)

| Model | Akurasi | Cacat lolos | Produk baik ditolak |
|---|---|---|---|
| SVM linear (HOG + LBP) | 98,5% | 7 | 4 |
| **Random Forest (HOG + LBP)** | **98,6%** | **1** | 9 |
| CNN | 98,6% | 3 | 7 |

- Model terbaik: **Random Forest**, karena paling sedikit meloloskan cacat dan ringan dijalankan.
- Skema kerja sama mesin dan inspektur (zona ragu 0,30 sampai 0,70): **89,2%** produk diputus otomatis tanpa kesalahan, **10,8%** diperiksa manual.
- Catatan: sebagian besar citra uji mirip dengan citra latih, dan model peka terhadap perubahan cahaya. Pembahasan lengkap ada di laporan.

## Isi repository

```
inspeksi-mutu-casting/
├── app/                 Website lokal (Streamlit) untuk memeriksa gambar baru
│   ├── app.py
│   └── requirements.txt
├── notebook/            Notebook analisis lengkap (.ipynb) dan versi HTML-nya
├── scripts/             Skrip inspeksi berkelanjutan (memantau folder gambar masuk)
├── docs/                Laporan (.docx), slide presentasi (.pptx), dan pengantar proyek
└── data/                Tempat dataset (tidak ikut diunggah, lihat data/README.md)
```

## Dataset

**Casting Product Image Data for Quality Inspection** (Kaggle, ravirajsinh45):
https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

Unduh, ekstrak, lalu taruh folder `casting_data` (berisi `train` dan `test`) di dalam folder `data/`. Detailnya ada di `data/README.md`.

## Cara menjalankan

Gunakan **Python 3.11 atau 3.12**. Versi yang lebih baru belum didukung beberapa paket.

### 1. Website inspeksi

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

Browser akan terbuka di `http://localhost:8501`.

1. Pertama kali: di panel kiri isi lokasi folder train (bawaan `data/casting_data/train`), lalu klik **Latih model** (sekitar 1 sampai 2 menit).
2. Upload satu atau banyak gambar impeller.
3. Setiap gambar diberi peluang cacat dan keputusan **LOLOS**, **PERIKSA MANUAL**, atau **TOLAK**. Hasilnya bisa diunduh sebagai CSV.

### 2. Notebook analisis

Buka `notebook/Proyek_Casting_Inspeksi_Mutu.ipynb` di Jupyter atau Google Colab.
- Di komputer sendiri: data dibaca dari `data/casting_data`.
- Di Google Colab: data latih dibaca dari Google Drive (`My Drive/casting_data`), data uji di-upload lewat tombol yang muncul.

Versi yang sudah dijalankan lengkap dengan hasil bisa dilihat di `notebook/Proyek_Casting_Inspeksi_Mutu_hasil.html`.

### 3. Inspeksi berkelanjutan (opsional)

Meniru lini produksi: gambar yang masuk ke sebuah folder langsung diperiksa dan dipindah ke folder lolos, tolak, atau periksa manual.

```bash
python scripts/inspeksi_berkelanjutan.py latih    --data data/casting_data
python scripts/inspeksi_berkelanjutan.py pantau
python scripts/inspeksi_berkelanjutan.py simulasi --sumber data/casting_data/test --jeda 1
```

Perintah `pantau` dan `simulasi` dijalankan di dua terminal terpisah.

## Metode singkat

1. Praproses: citra keabuan 128 x 128 piksel.
2. Fitur klasik: HOG, LBP dua skala, dan histogram intensitas (1.824 fitur), untuk SVM linear dan Random Forest.
3. CNN dari awal: 4 blok konvolusi, augmentasi rotasi dan cermin.
4. Evaluasi: data uji resmi, subset uji ketat, uji ketahanan (buram, gelap, derau).
5. Analisis keputusan: ambang berbasis biaya (cacat lolos 10 kali lebih mahal) dan zona ragu untuk inspektur.

## Penyusun

Aziz Rizky Dewanto (NPM 120820250532)
Dosen: Dr. Setiawan Hadi, M.Sc.CS.
