# JudolGuard

JudolGuard adalah aplikasi web untuk proyek mata kuliah Data Mining yang
mengklasifikasikan teks berbahasa Indonesia sebagai **promosi judi online**
(label 1) atau **non-promosi** (label 0). Klasifikatornya **dilatih sendiri**
oleh tim: preprocessing P-full + TF-IDF (unigram+bigram) + enam algoritma
klasik yang dibandingkan (KNN, Decision Tree, Random Forest, XGBoost,
Multinomial Naive Bayes, Linear SVM). Model terdeploy adalah **Linear SVM**
(C=1, `class_weight=balanced`), diekspor ke JSON dan dijalankan sepenuhnya di
browser — teks yang dianalisis tidak dikirim ke server mana pun.

Tidak ada keyword/regex classifier, LLM/API, classifier pretrained, atau
fallback heuristik di proyek ini (lihat `docs/RULES.md` §1). Regex hanya
dipakai untuk preprocessing dan tokenisasi. Jika artefak model hilang atau
tidak valid, aplikasi menampilkan error dan menonaktifkan prediksi.

Hasil utama, **pada dataset dan protokol ini**: CV macro-F1 model terpilih
0,9813; evaluasi test satu kali (n=1.926) macro-F1 0,9864, CI95
[0,9811, 0,9919], dengan macro-F1 per sumber HF 0,9717 dan upload 1,0000.
Holdout generalisasi jauh lebih rendah pada pola yang belum pernah dilihat
(template baru 0,8254, platform TikTok 0,7285, transfer antar-sumber
0,6847–0,7425) — angka-angka itu ditampilkan apa adanya di aplikasi dan
laporan. Hasil ini bukan bukti hukum dan tidak tervalidasi untuk
WhatsApp/SMS.

## Menjalankan aplikasi

Butuh Node.js 24 (versi yang dipakai saat pengembangan; Node ≥20 umumnya
cukup untuk Vite 8).

```bash
npm ci
npm run dev        # pengembangan, http://localhost:5173
npm test           # unit test + parity Python↔TypeScript (golden tests)
npm run lint
npm run build      # typecheck + build produksi ke dist/
npm run preview    # sajikan hasil build
```

Halaman: Home (dashboard + mini-detector), Detect (single text + batch CSV
≤5 MB/5.000 baris via Web Worker), Preprocessing Lab, Dataset, Experiments,
Models, About. Semua angka di UI dibaca dari `public/artifacts/*.json` dan
divalidasi dengan zod saat dimuat.

## Melatih ulang model (training)

Pipeline Python ada di `ml/`; detail lengkap di `ml/README.md`.

Lokal:

```bash
python3 -m venv .venv
.venv/bin/pip install scikit-learn xgboost pandas numpy matplotlib
.venv/bin/python -m ml.pipeline.run --stage combined   # audit + cleaning + EDA
.venv/bin/python -m ml.pipeline.run --stage phase1     # split + baseline CV
.venv/bin/python -m ml.pipeline.run --stage exp23      # Exp 2 TF-IDF + Exp 3 preprocessing
.venv/bin/python -m ml.pipeline.run --stage tune       # Exp 5 tuning + pemilihan model
.venv/bin/python -m ml.pipeline.run --stage final      # retrain + evaluasi test SEKALI
.venv/bin/python -m ml.pipeline.run --stage exp4       # holdout generalisasi
.venv/bin/python -m ml.pipeline.run --stage export     # ekspor artefak JSON + golden tests
```

Peringatan: stage `final` mengevaluasi test set tepat satu kali per model
final. Jangan jalankan ulang dengan `JUDOLGUARD_FORCE=1` kecuali mengulang
eksperimen dari awal secara sadar; split (80/20 stratified label×source,
seed 42) tidak boleh diubah setelah test dievaluasi.

Presentasi: buka `ml/notebooks/02_presentasi.ipynb` (sudah tereksekusi,
angka dari artefak). Rerun training di Colab: buka
`ml/notebooks/01_run_all.ipynb`, upload/clone repo, sesuaikan
`REPO_DIR`, jalankan sel dari atas. Notebook hanya memasang dependensi dan
memanggil stage pipeline yang sama, lalu mengunduh artefak `outputs/`.

### Regenerasi golden tests (parity)

Golden tests dibangkitkan oleh stage export dari model final yang sama:

```bash
.venv/bin/python -m ml.pipeline.run --stage export
npm test   # tests/parity.test.ts memeriksa 100% label match, diff skor ≤ 1e-5
```

Jangan menyunting `golden_tests.json` dengan tangan. CI
(`.github/workflows/ci.yml`) menjalankan `npm ci`, `npm test` (termasuk
parity), lint, dan build pada setiap push/pull request.

## Alur artefak

```text
data mentah ──► ml/pipeline (audit, cleaning, split, Exp 1–5, final, Exp 4)
            ──► outputs/artifacts/*.json   (model, NB pembanding, metrik,
            │                               eksperimen, statistik dataset,
            │                               error analysis, golden, manifest)
            ──► public/artifacts/*.json    (salinan identik, hash di manifest)
            ──► aplikasi React (validasi zod, inferensi di browser)
```

Tabel laporan dapat dibangkitkan ulang langsung dari artefak agar laporan
dan aplikasi tidak pernah berbeda angka:

```bash
node scripts/report-tables.mjs --out outputs/phase7/REPORT_TABLES.md
```

## Dataset, sitasi, dan lisensi

Dataset gabungan 9.628 baris bersih dari dua sumber:

1. Caption asli Facebook/TikTok/X dari Hugging Face
   `0xRafie/indonesian-gambling-multimodal-dataset` (revisi
   `10483c397731af78bb4cb6ef4444bb3386c7e956`), atribusi Ekaputra (2026).
   Catatan lisensi apa adanya: metadata dataset card menyebut
   **cc-by-nc-4.0**, sedangkan teks README dataset menyebut **CC BY 4.0**;
   keduanya dicantumkan, penggunaan akademik, atribusi wajib.
2. Dataset upload `JudolGuardData`: 5.000 teks template sintetis dengan 7
   teknik pengaburan (polos, kapital, emoji, angka/leet, pemisah huruf,
   homoglyph, font unicode). Ini teks buatan template, bukan caption asli,
   dan klaim hasil selalu menyebutkannya.

Hanya kolom `text` yang menjadi fitur model. `source`, `platform`,
`teknik`, dan `template_id` adalah metadata analisis untuk stratifikasi dan
holdout, bukan fitur.

## Struktur repo

```text
docs/            PRD, RULES, DESIGN, TECHSTACK, plan, tasks per phase
ml/              pipeline training Python, config, notebook Colab, README ML
src/             aplikasi React + TypeScript (routes, components, lib/nlp,
                 lib/artifacts, workers)
tests/           unit test + parity golden tests (vitest)
public/artifacts artefak JSON yang dikonsumsi aplikasi (hasil ekspor)
outputs/         laporan dan keluaran tiap phase (phase0–phase7, artifacts)
scripts/         generator tabel laporan dari artefak
STATUS.md        status phase proyek
```

## Status

Phase 0–5 dan Phase 7 (QA, laporan, demo) selesai. Phase 6 (feedback
Supabase) bersifat opsional dan **dilewati atas pilihan tim**, bukan
kegagalan; stretch LIVE-01/LIVE-02 juga tidak dikerjakan. Laporan akhir:
`outputs/phase7/LAPORAN_AKHIR_JUDOLGUARD.md`; laporan QA:
`outputs/phase7/PHASE7_QA_REPORT.md`; naskah demo 5 menit:
`outputs/phase7/DEMO_SCRIPT_5_MENIT.md`.

## Model v2 (27 Desember 2026)

Detector kini menampilkan **probabilitas promosi terkalibrasi** dalam persen
(Platt scaling dari skor out-of-fold training), dengan margin SVM tetap
ditampilkan kecil. Persen ini bukan accuracy. Model v2 dilatih dengan
augmentasi teks pendek 6.000 baris di sisi training saja (ajakan
typo/leet + brand generik acak, diseimbangkan non-promosi aktivitas biasa).
Test asli macro-F1 0,9848 (v1 0,9864, pembanding), holdout sintetis teks
pendek 0,944 (v1 0,6173). Detail: `outputs/v2/LAPORAN_V2.md`.
Rerun: `.venv/bin/python -m ml.pipeline.run --stage v2`.

## Model v3 (29 Desember 2026) — pola zip dilatih, bukan rule-based

Prototipe standalone `judol-guard.zip` mendeteksi spam dengan bobot kata
kunci manual + threshold regex. Di v3 lapisan rule-based itu **tidak
dipakai sama sekali saat inference**: tidak ada daftar kata kunci, regex
classifier, bobot manual, atau threshold skor pola di aplikasi. Pola yang
diketahui prototipe itu (kosakata promosi dalam konteks, nama situs+angka,
nominal depo/WD, bonus %, font Unicode samaran termasuk huruf kotak/
lingkaran, leetspeak) diubah menjadi **data training berlabel**
(`ml/pipeline/augment_v3.py`, 8.000 baris augmentasi seimbang + 1.600
holdout keluarga frasa berbeda), diseimbangkan hard negative di mana kata
yang sama bermakna polos (slot parkir, peringatan anti-judi, deposit bank,
bonus karyawan, mitologi Zeus/Olympus). Model yang memutuskan tetap
TF-IDF + Linear SVM hasil training.

Protokol jujurnya: dataset upload mentah (JudolGuardData) tidak ada di
repo ini, dan retrain dari nol tanpa sumber itu menurunkan macro-F1
subset upload pada golden held-out ke ±0,74. Karena itu v3 adalah
**fine-tune bobot v2** (SGD hinge berjangkar, vocabulary/IDF v2 tetap)
pada korpus yang tersedia di repo: 4.606 caption HF bersih (teks golden
dikeluarkan) + 6.000 augmentasi v2 + 8.000 augmentasi v3 = 18.606 baris.
Hyperparameter dipilih dengan CV 5-fold di korpus training, kalibrasi
Platt dari skor out-of-fold. Golden held-out (362 teks, tidak masuk
training) dipakai sebagai pembanding: macro-F1 v2 0,9668 → v3 0,9696
(HF 0,9331 → 0,9387, upload tetap 1,0000); holdout sintetis v3
0,9543 → 0,9731; holdout sintetis v2 0,9440 → 0,9566. Angka CV korpus
training (0,9983) tidak dijadikan klaim utama karena keluarga template
augmentasi muncul di semua fold.

Rerun: `.venv/bin/python -m ml.pipeline.train_v3`
(butuh `scikit-learn pandas numpy`).

## Model v4 (29 Desember 2026) — slang metaforis bukan promosi

False positive yang dilaporkan pengguna: "ayo sholat, pahalanya gacor"
terdeteksi promosi 99,9% karena kata "gacor" mendominasi dan konteks
religiusnya tidak dikenal model. V4 menambahkan augmentasi hard negative
slang metaforis (`ml/pipeline/augment_v4.py`: konteks ibadah, rezeki,
dagangan, panen, sekolah, olahraga) diseimbangkan promosi berkonteks
situs/depo/bonus/CTA, memperluas vocabulary dengan istilah konteks yang
belum pernah dilihat v3 (bobot/IDF lama dipertahankan persis, istilah
baru mulai dari koefisien 0), lalu fine-tune dari bobot v3. Kalibrasi
Platt kini dipasang pada skor out-of-fold baris caption HF saja agar
probabilitas tidak overconfident. Golden held-out macro-F1 0,9668
(v3 0,9696), holdout sintetis v3 0,9737, dan contoh sholat di atas kini
non-promosi. Rerun: `.venv/bin/python -m ml.pipeline.train_v4`.

## Model v5 (29 Desember 2026) — teks pendek sehari-hari

False positive berikutnya: "nasgor semarang gacor" terdeteksi promosi
100% karena "nasgor" dan "semarang" tidak dikenal model, sehingga
"gacor" jadi satu-satunya fitur yang dikenal. V5 menambahkan augmentasi
teks pendek 2–4 token (`ml/pipeline/augment_v5.py`: makanan/kota/benda/
aktivitas + slang, diseimbangkan promosi pendek brand/situs/depo +
slang), memperluas vocabulary lagi, fine-tune dari v4, dan kalibrasi
Platt lebih teregularisasi. Contoh nasgor kini non-promosi; golden
held-out macro-F1 0,9613. Rerun: `.venv/bin/python -m ml.pipeline.train_v5`.

## Model v6 (29 Desember 2026) — promosi tersembunyi di caption bersih

False negative: caption motivasi yang diakhiri "GOOGLE AJA ambil4d"
terdeteksi non-promosi 8,4% karena teks bersih yang panjang
mengencerkan token brand+angka. V6 menambahkan augmentasi ekor promosi
di caption bersih vs caption bersih dengan pencarian legit
(`ml/pipeline/augment_v6.py`), plus fitur bentuk token alfanumerik
`brandtoken` di preprocessing (bobotnya dipelajari model dari data
berlabel, termasuk hard negative legit seperti iphone15/kelas12;
preprocessing hanya menandai bentuk, tidak memutuskan label).
Contoh di atas kini promosi, caption bersihnya tetap non-promosi,
golden held-out macro-F1 0,9696. Rerun:
`.venv/bin/python -m ml.pipeline.train_v6`.

## Model v7 (29 Desember 2026) — testimoni dan pujian pendek ke brand

Dua false negative: testimoni defensif ("di AMBIL4D itu bukan candu
bang tapi emang beneran dapat uang", 0,3%) dan pujian pendek ke brand
("AMBIL4D! TERBEST jepe terus bro!", 6,3%). V7 menambahkan augmentasi
testimoni promosi dan pujian pendek ke brand
(`ml/pipeline/augment_v7.py`), diseimbangkan anti-judi dan testimoni /
pujian legit. Kedua contoh kini promosi, golden held-out macro-F1
0,9668. Rerun: `.venv/bin/python -m ml.pipeline.train_v7`.
