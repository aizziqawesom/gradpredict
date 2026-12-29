# GradPredict 3.0

Sistem sokongan keputusan bagi klasifikasi tahap daya saing pekerjaan graduan (Low, Medium, High) menggunakan Random Forest, dengan papan pemuka Streamlit.

Versi 3.0 menambah:
- profil graduan (carta radar) dengan perbandingan median set data;
- pelan penambahbaikan berasaskan peraturan mengikut tempoh;
- panduan penilaian kendiri dan penukar CGPA 4.00 ke skala 10;
- laporan keputusan dalam format PDF;
- tab Soal selidik (SUS 10 item) untuk responden.

Versi 2.0 menambah:
- model akhir Random Forest dengan enam ciri (hasil ujian ablasi ciri);
- penjelasan SHAP bagi setiap ramalan;
- simulasi what-if, termasuk carian perubahan terkecil untuk naik satu kelas;
- rekod ramalan bagi setiap sesi pelayar (tiada fail rekod dikongsi);
- penilaian sistem oleh pengguna, 1 hingga 5 bintang, dengan ringkasan dan muat turun CSV.

Versi 1 (11 ciri) masih disertakan sebagai `app_v1.py` dan `train.py`.

## Set data

College Graduates Employment Competitiveness (colabsss), Kaggle, lesen CC0.
https://www.kaggle.com/datasets/colabsss/college-graduates-employment-competitiveness

Fail `graduate_employment_dataset.csv` berada dalam folder `data/`.

## Pemasangan

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

## 1. Latih model

```bash
python train.py --data data/graduate_employment_dataset.csv --out outputs          # versi 1, 11 ciri
python experiments_v2.py data/graduate_employment_dataset.csv outputs              # ablasi 11 vs 6 ciri dan SHAP
python train_v2.py --data data/graduate_employment_dataset.csv --out outputs       # model akhir
```

`train_v2.py` menggunakan enam ciri yang membentuk skor daya saing (GPA, kemahiran pengaturcaraan, kemahiran komunikasi, kerja berpasukan, bilangan latihan industri dan pendedahan industri). Pembahagian 80:20 berstrata (`random_state=42`), GridSearchCV 5 lipatan dengan skor F1 makro, dan model dengan F1 makro pengesahan silang tertinggi disimpan sebagai `outputs/gradpredict_model_v2.joblib`.

Keputusan (set ujian 400 rekod):

| Model (6 ciri) | F1 makro CV | F1 makro ujian | Ketepatan ujian |
| --- | --- | --- | --- |
| Decision Tree | 0.738 ± 0.032 | 0.744 | 92.75% |
| Random Forest (dipilih) | 0.798 ± 0.036 | 0.753 | 93.00% |

Model fail sudah disertakan, jadi langkah ini hanya perlu jika mahu melatih semula (mengambil masa kira-kira 3–4 minit).

## 2. Jalankan papan pemuka

```bash
streamlit run app.py
```

Buka http://localhost:8501. Tab yang ada:
- **Ramalan**: isi enam medan dan klik *Jana ramalan*. Keputusan menunjukkan kelas, kebarangkalian setiap kelas dan carta SHAP sumbangan setiap ciri.
- **Simulasi What-if**: ubah nilai dengan peluncur dan lihat ramalan baharu berbanding input asal. Butang *Cari perubahan terkecil* mencari kenaikan pada satu hingga tiga ciri yang menaikkan ramalan satu kelas; butang *Cuba* memuatkan pilihan itu ke peluncur.
- **Maklumat model**: metrik model terpilih, perbandingan Decision Tree dan Random Forest, serta kepentingan ciri.
- **Rekod sesi**: ramalan dan simulasi yang disimpan dalam sesi ini, boleh dimuat turun sebagai CSV atau dipadam.
- **Profil graduan**: carta radar dan perbandingan dengan median set data.
- **Pelan penambahbaikan**: cadangan berasaskan peraturan, pelan tindakan dan laporan PDF.
- **Panduan penilaian kendiri** dan penukar CGPA 4.00 (anggaran berkadar).
- **Ramalan berkumpulan**: muat naik CSV (sehingga 2,000 baris) dan muat turun keputusan.
- **Panduan**: langkah penggunaan, maksud setiap medan dan kelas, serta batasan.
- **Penilaian**: pengguna memberi penilaian 1 hingga 5 bintang, peranan (pilihan) dan ulasan (pilihan). Tab ini menunjukkan purata, bilangan dan taburan penilaian, serta butang muat turun semua penilaian (CSV).

## 3. Deploy ke Streamlit Community Cloud

1. Muat naik fail berikut ke repositori GitHub: `app.py`, `penilaian.py`, `requirements.txt`, `results_train_v2.json`, `gradpredict_model_v2.joblib` (boleh diletak sebelah `app.py` atau dalam `outputs/`), serta `train.py`, `train_v2.py` dan set data jika mahu kod latihan turut ada.
2. Log masuk ke https://share.streamlit.io dengan akaun GitHub.
3. Pilih *Create app*, pilih repositori dan cabang `main`, dan tetapkan fail utama kepada `app.py`. Dalam *Advanced settings*, pilih Python 3.13.
4. Klik *Deploy*. Aplikasi akan mendapat URL awam.

`requirements.txt` menetapkan versi pakej yang telah diuji. Jangan naikkan versi scikit-learn tanpa melatih semula model, kerana model disimpan dengan scikit-learn 1.9.1.

## 4. Storan penilaian

Tanpa tetapan tambahan, penilaian disimpan dalam `data/penilaian.csv` di pelayan. Di Streamlit Community Cloud, fail ini hilang setiap kali aplikasi dimulakan semula atau bangun daripada tidur (selepas lebih kurang 12 jam tiada pelawat). Muat turun CSV dari tab Penilaian secara berkala.

Supaya penilaian kekal, simpan penilaian dalam cabang berasingan repositori GitHub yang sama:

1. Di GitHub: *Settings > Developer settings > Personal access tokens > Fine-grained tokens > Generate new token*. Pilih repositori aplikasi sahaja, dan beri kebenaran *Contents: Read and write*.
2. Di share.streamlit.io: buka aplikasi, *Settings > Secrets*, dan tampal:

```toml
[github]
token = "TOKEN_ANDA"
repo = "nama-pengguna/gradpredict"
branch = "penilaian"
path = "penilaian.csv"
```

Cabang `penilaian` dicipta secara automatik pada penilaian pertama. Cabang ini berasingan daripada `main`, jadi menyimpan penilaian tidak memulakan semula aplikasi. Fail `penilaian.csv` dalam cabang itu boleh dibuka terus di GitHub.

## Fail

| Fail | Kegunaan |
| --- | --- |
| `app.py` | Papan pemuka GradPredict 3.0 |
| `soal_selidik.py` | Soal selidik SUS dan pengiraan skor |
| `penilaian.py` | Simpanan dan ringkasan penilaian 1 hingga 5 |
| `app_v1.py` | Papan pemuka versi 1 (11 ciri) |
| `train_v2.py` | Latihan model akhir 6 ciri |
| `train.py` | Latihan versi 1, semakan data dan rajah EDA |
| `experiments_v2.py` | Ablasi ciri dan rajah SHAP |
| `outputs/` | Model, keputusan (`*.json`), rajah dan tangkapan skrin |

Jawapan soal selidik SUS disimpan dengan cara yang sama: `data/soal_selidik.csv` di pelayan, atau `soal_selidik.csv` dalam cabang `penilaian` apabila tetapan GitHub di atas diisi.
