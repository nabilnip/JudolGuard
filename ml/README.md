# JudolGuard — ML Pipeline

Training Python untuk deteksi teks promosi judi online berbahasa Indonesia.
Model dilatih sendiri (TF-IDF + 6 algoritma klasik), diekspor ke JSON, dan
dijalankan di browser. Tidak ada keyword matching, LLM, atau classifier
pretrained (lihat `docs/RULES.md` §1).

Dataset gabungan (D-011): caption asli Hugging Face + teks template
pengaburan upload, clean 9.628 baris. Hanya `text` yang jadi fitur;
`source/platform/teknik/template_id` metadata analisis.

## Rerun lokal

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn xgboost pandas numpy matplotlib
# urutan stage (tiap stage bisa resume: output yang sudah ada dilewati)
.venv/bin/python -m ml.pipeline.run --stage combined   # Phase 0 audit+clean+EDA
.venv/bin/python -m ml.pipeline.run --stage phase1     # split + baseline CV
.venv/bin/python -m ml.pipeline.run --stage exp23      # Exp2 TF-IDF + Exp3 preprocessing
.venv/bin/python -m ml.pipeline.run --stage tune       # Exp5 tuning + selection.json
.venv/bin/python -m ml.pipeline.run --stage final      # retrain + test SEKALI
.venv/bin/python -m ml.pipeline.run --stage exp4       # holdout generalisasi
# atau Phase 2 sekaligus:
.venv/bin/python -m ml.pipeline.run --stage all
```

Peringatan: stage `final` mengevaluasi test set satu kali. Jangan jalankan
ulang dengan `JUDOLGUARD_FORCE=1` kecuali mengulang eksperimen dari awal
secara sadar. Split tidak boleh diubah setelah test dievaluasi.

Unit test preprocessing: `.venv/bin/python -m unittest ml.tests.test_preprocess`

## Rerun di Colab

Buka `ml/notebooks/01_run_all.ipynb`, upload/clone repo, sesuaikan
`REPO_DIR`, jalankan sel dari atas. Notebook hanya memasang dependensi dan
memanggil stage pipeline di atas, lalu mengunduh artefak `outputs/`.

## Estimasi runtime (diukur lokal 4 core, 25 Des 2026)

| Tahap | Lokal | Colab free (perkiraan) |
|---|---:|---:|
| exp23 | ±2,5 menit | ±4 menit |
| tune | ±30 menit | ±45–60 menit |
| final | <1 menit | <1 menit |
| exp4 | <1 menit | <1 menit |

Tuning didominasi XGBoost (±18 menit) dan grid Decision Tree (±6 menit).
Detail: `outputs/phase2/runtime_notes.md`.

## Output

- `outputs/phase0/` audit, cleaning, EDA, `cleaned_dataset.csv`
- `outputs/phase1/` `split_indices.json`, `baseline_cv.json`
- `outputs/phase2/` `exp23.json`, `exp5.json`, `selection.json`,
  `metrics.json`, `error_analysis.json`, `exp4.json`, `PHASE2_REPORT.md`

Model terpilih Phase 2: Linear SVM (C=1, class_weight=balanced),
TF-IDF T2 + preprocessing P-full. Phase 3 mengekspornya ke JSON browser.

## Model v3 (29 Des 2026)

`.venv/bin/python -m ml.pipeline.train_v3` — pola prototipe
`judol-guard.zip` diubah jadi augmentasi training berlabel
(`ml/pipeline/augment_v3.py`, termasuk hard negative), lalu bobot v2
di-fine-tune (SGD hinge berjangkar, vocabulary/IDF tetap) pada caption
HF di repo + augmentasi v2 + augmentasi v3. Tidak ada keyword matching
atau threshold manual saat inference. Dataset upload mentah tidak ada di
repo, jadi ini bukan retrain dari nol; golden held-out dikeluarkan dari
training dan dipakai sebagai pembanding. Laporan:
`outputs/v3/train_v3_report.json`.

## Model v4 (29 Des 2026)

`.venv/bin/python -m ml.pipeline.train_v4` — hard negative slang
metaforis (`ml/pipeline/augment_v4.py`), vocabulary diperluas dengan
istilah konteks (bobot/IDF lama dipertahankan), fine-tune dari v3,
kalibrasi Platt pada OOF caption HF. Laporan:
`outputs/v4/train_v4_report.json`.

## Model v5 (29 Des 2026)

`.venv/bin/python -m ml.pipeline.train_v5` — augmentasi teks pendek
sehari-hari (`ml/pipeline/augment_v5.py`), fine-tune dari v4.

## Model v6 (29 Des 2026)

`.venv/bin/python -m ml.pipeline.train_v6` — augmentasi promosi
tersembunyi di caption (`ml/pipeline/augment_v6.py`) + fitur
`brandtoken`, fine-tune dari v5.

## Model v7 (29 Des 2026)

`.venv/bin/python -m ml.pipeline.train_v7` — augmentasi testimoni
promosi + pujian pendek ke brand (`ml/pipeline/augment_v7.py`),
fine-tune dari v6.
