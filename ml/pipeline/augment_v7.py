"""Model v7 augmentation: testimonial-style promotion.

User-reported false negative (2026-12-29): "di AMBIL4D itu bukan candu
bang tapi emang beneran dapat uang" scored non-promotion 0.3%.
Testimonial/defensive phrasing ("bukan candu", "beneran dapat uang",
"awalnya ragu") reads like ordinary chat. Balanced with anti-gambling
and everyday testimonial texts using similar words.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ml.pipeline.augment_v3 import make_brand, norm_key, obfuscate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v7"
TRAIN_SEED = 20270102
HOLDOUT_SEED = 777007
N_AUG_PER_CLASS = 3000
N_HOLDOUT_PER_CLASS = 500
SYLLABLES_TRAIN = ["am", "bil", "pe", "tir", "ga", "cor", "ra", "ja",
                   "ki", "mo", "nu", "se", "lo", "vi", "ka", "di"]
SYLLABLES_HOLDOUT = ["vo", "la", "ne", "xi", "tu", "me", "so", "da",
                     "lu", "pa", "ni", "go", "fa", "ro"]
PROMO_TRAIN = [
    ("tr7_bukan_candu", "di {brand} itu bukan candu bang tapi emang beneran dapat uang"),
    ("tr7_beneran_dapat", "main di {brand} beneran dapat uang bang bukan bohong"),
    ("tr7_awalnya_ragu", "awalnya ragu main di {brand} ternyata beneran wd"),
    ("tr7_testimoni_wd", "testimoni pribadi depo di {brand} langsung cair"),
    ("tr7_bukan_penipuan", "{brand} bukan penipuan bang aku sudah buktiin sendiri"),
    ("tr7_dapat_uang", "di {brand} dapat uang beneran coba aja bang"),
    ("tr7_brand_terbest_jepe", "{brand} terbest jepe terus bro"),
    ("tr7_brand_jepe", "{brand} jepe terus bro"),
    ("tr7_brand_gacor_bro", "{brand} gacor banget bro"),
    ("tr7_brand_mantap", "{brand} mantap wd terus bro"),
]
PROMO_HOLDOUT = [
    ("ho7_sudah_buktiin", "sudah buktiin sendiri main di {brand} memang cair"),
    ("ho7_jangan_ragu", "jangan ragu di {brand} pasti dibayar"),
]
NONPROMO_TRAIN = [
    ("tr7_anti_candu", "judi itu candu bang jangan sampai terjerat"),
    ("tr7_bukan_candu_kopi", "kopi itu bukan candu bang tapi emang enak"),
    ("tr7_dapat_uang_kerja", "beneran dapat uang dari kerja lembur kemarin bang"),
    ("tr7_awalnya_ragu_belajar", "awalnya ragu belajar coding ternyata seru juga"),
    ("tr7_bukan_penipuan_toko", "toko ini bukan penipuan bang aku sudah buktiin sendiri"),
    ("tr7_testimoni_kursus", "testimoni pribadi ikut kursus ini langsung paham"),
    ("tr7_terbest_bro", "warung ini terbest makan terus bro"),
    ("tr7_mantap_bro", "kopi ini mantap banget bro"),
]
NONPROMO_HOLDOUT = [
    ("ho7_anti_judi", "jauhi judi online bang itu merusak keluarga"),
    ("ho7_dapat_uang_jualan", "dapat uang dari jualan online beneran bang"),
]


def render(rng, template, syllables):
    return template.format(brand=make_brand(rng, syllables)).strip()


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
        "purpose": ("v7: testimonial-style promotion vs anti-gambling / "
                    "everyday testimonial; training side only."),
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
    (OUT / "augmentation_v7_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
