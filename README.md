# Submission Proyek Klasifikasi Gambar Hewan

## Identitas

- **Nama**: Muhammad Rizal Nurfirdaus

## Deskripsi Proyek

Proyek ini membangun model klasifikasi gambar hewan menggunakan **Convolutional Neural Network (CNN)** dengan pendekatan **transfer learning** untuk mengklasifikasikan gambar ke dalam 3 kelas:

1. **cats**
2. **dogs**
3. **tigers**

Model dilatih menggunakan TensorFlow/Keras, dievaluasi pada data uji, divisualisasikan performanya (akurasi dan loss), lalu diekspor ke tiga format deployment.

## Dataset

- **Sumber**: [Dataset Klasifikasi Gambar Hewan (Kaggle)](https://www.kaggle.com/datasets/nicopalv/dataset-klasifikasi-gambar-hewan)
- **Total gambar**: **15.000**
- **Karakteristik**: resolusi gambar tidak seragam

Pembagian dataset dilakukan manual menjadi train, validation, dan test:

| Split      | Cats | Dogs | Tigers | Total |
|------------|------|------|--------|-------|
| Train      | 3200 | 3200 | 3200   | 9600  |
| Validation | 800  | 800  | 800    | 2400  |
| Test       | 1000 | 1000 | 1000   | 3000  |
| **Total**  |      |      |        | **15000** |

## Arsitektur Model

- **Model utama**: `Sequential`
- **Backbone**: `MobileNetV2` (pretrained ImageNet)
- **Custom head**:
  - `Conv2D(64)`
  - `MaxPooling2D`
  - `Conv2D(32)`
  - `MaxPooling2D`
  - `Flatten`
  - `Dropout(0.3)`
  - `Dense(128, relu)`
  - `Dense(3, softmax)`

## Strategi Training

Training dilakukan dalam dua tahap:

1. **Feature extraction** (layer backbone dibekukan)
2. **Fine-tuning** (sebagian layer akhir backbone dibuka)

Callbacks yang digunakan:

- `EarlyStopping`
- `ReduceLROnPlateau`
- `ModelCheckpoint`

## Evaluasi dan Visualisasi

Notebook memuat:

- evaluasi pada **test set** dan **train set**
- plot **training/validation accuracy**
- plot **training/validation loss**
- contoh **inferensi** menggunakan model **TF-Lite**

Hasil evaluasi utama (berdasarkan output notebook):

- **Test Accuracy**: **97.63%**
- **Train Accuracy**: **97.95%**

## Format Model Hasil Ekspor

Model diekspor ke tiga format:

1. **SavedModel**
2. **TF-Lite**
3. **TFJS**

## Pemenuhan Kriteria Wajib

1. **Dataset minimal 1000 gambar**: terpenuhi (15.000 gambar).
2. **Tidak menggunakan dataset terlarang (Rock Paper Scissors/X-Ray)**: terpenuhi.
3. **Dataset dibagi train/validation/test**: terpenuhi (manual split).
4. **Model menggunakan Sequential, Conv2D, Pooling**: terpenuhi.
5. **Akurasi train dan test minimal 85%**: terpenuhi.
6. **Plot akurasi dan loss**: terpenuhi.
7. **Menyimpan model ke SavedModel, TF-Lite, TFJS**: terpenuhi.

## Pemenuhan Saran Penilaian

1. **Mengimplementasikan callback**: terpenuhi (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`).
2. **Dataset resolusi tidak seragam**: terpenuhi.
3. **Dataset minimal 10.000 gambar**: terpenuhi (15.000 gambar).
4. **Akurasi train dan test minimal 95%**: terpenuhi (train 97.95%, test 97.63%).
5. **Memiliki minimal 3 kelas**: terpenuhi (cats, dogs, tigers).
6. **Melakukan inference dengan salah satu format model**: terpenuhi (inferensi menggunakan TF-Lite, dengan output visual di notebook).

## Struktur Folder Submission

```
submission/
├── tfjs_model/
│   ├── group1-shard1of3.bin
│   ├── group1-shard2of3.bin
│   ├── group1-shard3of3.bin
│   └── model.json
├── tflite/
│   ├── model.tflite
│   └── label.txt
├── saved_model/
│   ├── fingerprint.pb
│   ├── saved_model.pb
│   └── variables/
│       ├── variables.data-00000-of-00001
│       └── variables.index
├── notebook.ipynb
├── README.md
└── requirements.txt
```

## Cara Menjalankan

1. Install dependency:

```bash
pip install -r requirements.txt
```

2. Jalankan notebook:

```bash
jupyter notebook notebook.ipynb
```

## Kebutuhan Lingkungan

- Python 3.12+
- TensorFlow 2.19+
- TensorFlow.js 4.22+
- NumPy
- Matplotlib
- Pillow
- scikit-learn
- KaggleHub
