# Topic Discovery from PeduliLindungi Reviews

## Background

PeduliLindungi merupakan aplikasi yang digunakan oleh jutaan pengguna di Indonesia. Dengan banyaknya ulasan yang diberikan pengguna di Google Play Store, cukup sulit untuk mengetahui secara manual masalah atau topik apa saja yang paling sering dibahas.

Pada project ini, saya mencoba mengelompokkan review pengguna berdasarkan kemiripan makna menggunakan sentence embeddings dan clustering. Tujuannya adalah untuk menemukan topik-topik utama yang muncul dari ribuan review tanpa perlu melakukan pelabelan secara manual sejak awal.

---

## Dataset

- Sumber: Google Play Store — PeduliLindungi App Reviews  
- Metode pengumpulan: Scraping menggunakan library `google-play-scraper` (v1.0.2),  
  diadaptasi dari notebook:  
  https://www.kaggle.com/code/rayhanlahdji/fp-pt-iv-postmortem-visualization-addenda  
- Lisensi: Ulasan publik, dikumpulkan untuk keperluan riset  
- Jumlah data: ~100.000 review  
- Sample dataset: `sample_dataset.csv` disertakan di repo untuk verifikasi lokal

Untuk pengerjaan project ini, saya menggunakan sekitar 10.000 review sebagai sampel analisis.

---

## Pendekatan yang Digunakan

Alih-alih menggunakan metode topic modeling tradisional seperti LDA, project ini menggunakan pendekatan embedding-based clustering.

Setiap review diubah menjadi vektor numerik menggunakan model Sentence Transformer sehingga review yang memiliki makna serupa akan memiliki representasi yang berdekatan di ruang embedding.

Setelah itu dilakukan proses clustering untuk menemukan kelompok review yang membahas isu yang sama.

---

## Model dan Tools

### Embedding Model

Model yang digunakan:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Alasan memilih model ini:

* Mendukung bahasa Indonesia.
* Cukup ringan untuk dijalankan di perangkat lokal.
* Mampu menangkap makna kalimat lebih baik dibanding pendekatan berbasis frekuensi kata.

### Similarity Search

FAISS digunakan untuk menyimpan dan melakukan pencarian embedding secara efisien.

### Dimensionality Reduction

UMAP digunakan untuk mereduksi dimensi embedding sebelum proses clustering.

### Clustering

HDBSCAN digunakan karena tidak mengharuskan jumlah cluster ditentukan di awal dan mampu menangani data noise dengan baik.

---

## Workflow

```text
Dataset - Text Preprocessing - Sentence Embedding - FAISS Indexing - UMAP - Clustering - Topic Labelling - Visualization - Streamlit app
```

Flowchart versi visual dapat ditemukan pada file:

```text
flowchart.png
```

---

## Topic Labelling

HDBSCAN menghasilkan 24 cluster awal.

Setelah melihat keyword dan contoh review dari masing-masing cluster, ditemukan bahwa beberapa cluster sebenarnya membahas isu yang sama.

Karena itu dilakukan penggabungan cluster secara manual untuk menghasilkan topik yang lebih mudah dipahami.

Sebagai contoh, beberapa cluster yang membahas masalah login, akun, dan autentikasi digabung menjadi satu topik yang lebih umum yaitu **Login & Authentication Issues**.

Langkah ini dilakukan agar hasil akhir lebih relevan untuk kebutuhan analisis dan lebih mudah dipahami oleh stakeholder.

---

## Hasil

Model berhasil mengelompokkan review pengguna ke dalam beberapa topik utama berdasarkan kemiripan makna.

Beberapa topik yang muncul antara lain:

* Login dan autentikasi
* Verifikasi OTP
* Sertifikat vaksin
* Performa aplikasi
* Sinkronisasi data
* Akses akun
* Pengalaman pengguna

Topik-topik tersebut diperoleh dari hasil clustering dan proses interpretasi terhadap keyword serta review yang mewakili setiap cluster.

---

## Struktur Project

```text
.
├── data/
│   └── pedulilindungi_raw.csv
│
├── notebook/
│   └── nolimit_clustering_final.ipynb
│
├── output/
│   ├── clustering_result.csv
│   ├── cluster_keywords.csv
│   └── faiss_tweets.index
│
├── flowchart.png
├── requirements.txt
└── README.md
```

---

## Menjalankan Project

Clone repository:

```bash
git clone https://github.com/username/nolimit-ds-test-rifkialfarizi.git
```

Install dependency:

```bash
pip install -r requirements.txt
```

Jalankan notebook:

```bash
jupyter notebook nolimit_clustering_final.ipynb
```

Kemudian jalankan seluruh cell secara berurutan.

---

## Requirements

* pandas
* numpy
* sentence-transformers
* faiss-cpu
* umap-learn
* hdbscan
* scikit-learn
* matplotlib
* seaborn

---

## Catatan

Project ini dibuat untuk memenuhi technical test Data Scientist dari NoLimit Indonesia dengan fokus pada task clustering menggunakan Hugging Face model dan embedding-based topic discovery.
