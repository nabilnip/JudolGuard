"""Model v5 augmentation: short everyday texts with gambling slang.

User-reported false positive (2026-12-29): "nasgor semarang gacor"
scored promotion 100% because "nasgor" and "semarang" were unknown
tokens, leaving "gacor" as the only known feature; adding "banget"
flipped it to non-promotion. Short texts (2-4 tokens) about food,
places, objects and daily activities need training coverage, balanced
with short promotion texts (brand/site/depo + slang).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ml.pipeline.augment_v3 import make_brand, norm_key, obfuscate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v5"
TRAIN_SEED = 20261231
HOLDOUT_SEED = 777005
N_AUG_PER_CLASS = 3500
N_HOLDOUT_PER_CLASS = 500
SYLLABLES_TRAIN = ["pe", "tir", "ga", "cor", "ra", "ja", "ki", "mo",
                   "nu", "se", "lo", "vi", "ka", "di", "pu", "mi"]
SYLLABLES_HOLDOUT = ["vo", "la", "ne", "xi", "tu", "me", "so", "da",
                     "lu", "pa", "ni", "go", "fa", "ro"]
SLANG = ["gacor", "maxwin", "jackpot", "scatter"]
FOOD = ["nasgor", "nasi goreng", "mie ayam", "bakso", "sate", "rendang",
        "ayam geprek", "seblak", "martabak", "kopi", "es teh", "soto",
        "gado gado", "pecel", "rawon", "pempek", "bubur ayam", "roti bakar"]
CITY = ["semarang", "jakarta", "surabaya", "bandung", "jogja", "solo",
        "malang", "medan", "makassar", "palembang", "denpasar", "bogor"]
THING = ["motor", "sepeda", "laptop", "hp baru", "sepatu", "tas", "kamera",
         "gitar", "buku", "jersey", "helm", "jaket"]
ACTIVITY = ["mancing", "masak", "berkebun", "fotografi", "menggambar",
            "berenang", "mendaki", "berkemah", "memancing", "berlari"]
CTA = ["cek bio", "link di bio", "daftar sekarang", "gas sekarang"]
BUSINESS = ["gym", "kafe", "restoran", "salon", "barbershop", "toko baju",
            "studio yoga", "bengkel", "laundry", "kursus bahasa",
            "klinik gigi", "pet shop", "toko elektronik", "apotek"]
BIZNAME = ["arka", "senja", "nusantara", "berkah", "jaya", "sejahtera",
           "prima", "mandiri", "lestari", "cahaya"]
NOMINALS = ["5rb", "10rb", "20rb", "25rb", "50rb"]

NONPROMO_TRAIN = [
    ("tr5_food_city_slang", "{food} {city} {slang}"),
    ("tr5_food_slang", "{food} {slang}"),
    ("tr5_food_enak_slang", "{food} enak {slang}"),
    ("tr5_thing_slang", "{thing} {slang}"),
    ("tr5_activity_slang", "{activity} {slang}"),
    ("tr5_city_food", "kuliner {city} {food} enak"),
    ("tr5_food_city", "{food} khas {city}"),
    ("tr5_biz_promo_member", "promo member baru di {business} {bizname} bonus new member klaim sekarang juga"),
    ("tr5_biz_promo", "promo {business} {bizname} diskon member baru bulan ini"),
    ("tr5_biz_bonus", "bonus member baru {business} {bizname} daftar sekarang"),
    ("tr5_biz_klaim", "klaim promo {business} {bizname} sebelum kehabisan"),
    ("tr5_biz_member_baru", "member baru {business} {bizname} dapat bonus pendaftaran"),
    ("tr5_biz_gratis", "gratis trial untuk member baru di {business} {bizname}"),
    ("tr5_biz_promo_bulan", "promo bulan ini di {business} {bizname} untuk pelanggan setia"),
    ("tr5_biz_daftar", "daftar member {business} {bizname} sekarang dapat diskon"),
]
NONPROMO_HOLDOUT = [
    ("ho5_food_mantap", "{food} mantap {slang}"),
    ("ho5_jalan_city", "jalan jalan di {city} seru"),
    ("ho5_thing_baru", "{thing} baru warnanya bagus"),
    ("ho5_biz_diskon", "diskon besar di {business} {bizname} minggu ini"),
]
PROMO_TRAIN = [
    ("tr5_brand_slang", "{brand} {slang}"),
    ("tr5_slot_slang", "slot {slang}"),
    ("tr5_brand_cta", "{brand} {cta}"),
    ("tr5_depo_slang", "depo {nominal} {slang}"),
    ("tr5_situs_slang", "situs {slang}"),
    ("tr5_judol_member_bonus", "bonus new member {brand} klaim sekarang juga"),
    ("tr5_judol_promo_member", "promo member baru situs {brand} bonus deposit"),
]
PROMO_HOLDOUT = [
    ("ho5_brand_depo", "{brand} depo {nominal}"),
    ("ho5_main_brand", "main di {brand}"),
]


def render(rng, template, syllables):
    return template.format(
        brand=make_brand(rng, syllables), slang=rng.choice(SLANG),
        food=rng.choice(FOOD), city=rng.choice(CITY),
        thing=rng.choice(THING), activity=rng.choice(ACTIVITY),
        cta=rng.choice(CTA), nominal=rng.choice(NOMINALS),
        business=rng.choice(BUSINESS), bizname=rng.choice(BIZNAME)).strip()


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
        "purpose": ("v5: short everyday texts (food/place/object/activity "
                    "+ slang) balanced with short promotion texts; "
                    "training side only."),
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
    (OUT / "augmentation_v5_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
