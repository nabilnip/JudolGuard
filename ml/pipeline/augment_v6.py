"""Model v6 augmentation: promotion hidden inside a clean caption.

User-reported false negative (2026-12-29): a motivational caption
ending in "GOOGLE AJA ambil4d" scored non-promotion 8.4% because the
long clean text diluted the brand+number token. Real judol spam often
hides a short brand/CTA tail inside motivational, religious or
everyday captions. Balanced with clean captions ending in legitimate
search/brand mentions.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ml.pipeline.augment_v3 import make_brand, norm_key, obfuscate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v6"
TRAIN_SEED = 20270101
HOLDOUT_SEED = 777006
N_AUG_PER_CLASS = 3000
N_HOLDOUT_PER_CLASS = 500
SYLLABLES_TRAIN = ["am", "bil", "pe", "tir", "ga", "cor", "ra", "ja",
                   "ki", "mo", "nu", "se", "lo", "vi", "ka", "di"]
SYLLABLES_HOLDOUT = ["vo", "la", "ne", "xi", "tu", "me", "so", "da",
                     "lu", "pa", "ni", "go", "fa", "ro"]
CAPTION = [
    "bersyukur untuk hari ini itu langkah pertama menuju kebahagiaan",
    "semangat pagi jangan lupa sarapan dan berdoa sebelum berangkat",
    "hidup itu perjalanan nikmati setiap prosesnya dengan sabar",
    "alhamdulillah rezeki hari ini cukup untuk keluarga di rumah",
    "jangan menyerah keadaan sulit pasti berlalu tetap berusaha",
    "pagi yang cerah cocok untuk jalan santai keliling kampung",
    "terima kasih untuk semua doa baik dari teman teman semua",
    "belajar dari kesalahan kemarin untuk jadi lebih baik besok",
    "senyum itu ibadah sederhana yang bisa kita lakukan tiap hari",
    "waktu bersama keluarga adalah harta yang paling berharga",
]
LEGIT = ["resep masakan rumahan", "jadwal kereta api", "tutorial excel",
         "lirik lagu terbaru", "cuaca besok pagi", "harga tiket pesawat",
         "cara membuat kopi", "berita olahraga hari ini"]
PROMO_TRAIN = [
    ("tr6_caption_google_brand", "{caption} google aja {brand}"),
    ("tr6_caption_cek_brand", "{caption} cek {brand} sekarang"),
    ("tr6_google_brand", "google aja {brand}"),
    ("tr6_cari_brand", "cari di google {brand} gacor"),
]
PROMO_HOLDOUT = [
    ("ho6_caption_search_brand", "{caption} search {brand}"),
    ("ho6_brand_terpercaya", "{brand} situs terpercaya"),
]
NONPROMO_TRAIN = [
    ("tr6_caption_google_legit", "{caption} google aja {legit}"),
    ("tr6_caption", "{caption}"),
    ("tr6_caption_hashtag", "{caption} semangat terus"),
    ("tr6_google_legit", "google aja {legit}"),
    ("tr6_cari_legit", "cari di google {legit}"),
    ("tr6_caption_doa2", "{caption} semoga kita semua sehat selalu"),
    ("tr6_caption_syukur", "{caption} alhamdulillah ya allah"),
    ("tr6_caption_pagi", "{caption} selamat beraktivitas semuanya"),
    ("tr6_legit_alnum", "iphone15 kamera bagus untuk foto keluarga"),
    ("tr6_legit_alnum2", "kelas12 besok ujian matematika pagi hari"),
    ("tr6_legit_alnum3", "laptop ryzen5 untuk tugas kuliah lancar"),
]
NONPROMO_HOLDOUT = [
    ("ho6_caption_doa", "{caption} semoga berkah"),
    ("ho6_search_legit", "search {legit} di internet"),
]


OPENERS = ["bersyukur untuk hari ini", "semangat pagi semua",
           "alhamdulillah untuk hari ini", "pagi yang cerah hari ini",
           "terima kasih untuk hari ini", "tetap semangat menjalani hari",
           "hidup itu perjalanan panjang", "jangan menyerah hari ini"]
MIDDLES = ["itu langkah pertama menuju kebahagiaan",
           "nikmati setiap prosesnya dengan sabar",
           "semoga rezeki kita dilancarkan selalu",
           "jangan lupa sarapan dan berdoa",
           "waktu bersama keluarga itu berharga",
           "belajar dari kesalahan kemarin",
           "senyum itu ibadah yang sederhana",
           "keadaan sulit pasti akan berlalu"]
def render(rng, template, syllables):
    caption = rng.choice(OPENERS) + " " + rng.choice(MIDDLES)
    return template.format(
        caption=caption, legit=rng.choice(LEGIT),
        brand=make_brand(rng, syllables)).strip()


def generate(n_per_class, seed, promo_templates, nonpromo_templates,
             syllables, exclude_norm):
    rng = random.Random(seed)
    rows, seen = [], set()
    for label, templates in ((1, promo_templates), (0, nonpromo_templates)):
        made, attempts = 0, 0
        while made < n_per_class:
            attempts += 1
            assert attempts < n_per_class * 200, "generator cannot reach quota"
            family, template = templates[rng.randrange(len(templates))]
            text = obfuscate(rng, render(rng, template, syllables))
            key = norm_key(text)
            if key in seen or key in exclude_norm:
                continue
            seen.add(key)
            rows.append({"text": text, "label": label, "family": family})
            made += 1
    rng.shuffle(rows)
    return rows


def build(exclude_norm: set[str]):
    aug = generate(N_AUG_PER_CLASS, TRAIN_SEED, PROMO_TRAIN, NONPROMO_TRAIN,
                   SYLLABLES_TRAIN, exclude_norm)
    holdout = generate(N_HOLDOUT_PER_CLASS, HOLDOUT_SEED, PROMO_HOLDOUT,
                       NONPROMO_HOLDOUT, SYLLABLES_HOLDOUT,
                       exclude_norm | {norm_key(r["text"]) for r in aug})
    log = {
        "schema_version": 1,
        "purpose": ("v6: promotion tail hidden in clean caption vs clean "
                    "caption with legitimate search mention; training "
                    "side only."),
        "train_seed": TRAIN_SEED, "holdout_seed": HOLDOUT_SEED,
        "augmentation_rows": len(aug),
        "augmentation_per_class": N_AUG_PER_CLASS,
        "holdout_rows": len(holdout),
        "holdout_per_class": N_HOLDOUT_PER_CLASS,
        "train_families": [f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN],
        "holdout_families": [f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT],
        "families_disjoint": not (
            {f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN}
            & {f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT}),
        "samples": {
            "aug_promo": [r["text"] for r in aug if r["label"] == 1][:8],
            "aug_nonpromo": [r["text"] for r in aug if r["label"] == 0][:8],
            "holdout_promo": [r["text"] for r in holdout if r["label"] == 1][:8],
            "holdout_nonpromo": [r["text"] for r in holdout if r["label"] == 0][:8],
        },
    }
    return aug, holdout, log


if __name__ == "__main__":
    aug, holdout, log = build(set())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "augmentation_v6_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
