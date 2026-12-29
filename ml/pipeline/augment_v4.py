"""Model v4 augmentation: metaphorical gambling slang, learned context.

User-reported false positive (2026-12-29): "ayo sholat, pahalanya
gacor" scored as promotion because "gacor" + "ayo" dominated and the
religious context words carried almost no weight. In everyday
Indonesian, gambling slang is used metaphorically all the time:
pahalanya gacor, rezeki gacor, dagangan gacor, panen jackpot.

This generator adds balanced training rows for that boundary:
- non-promotion: religious, work, farming, school, sport and gaming
  contexts where gacor/maxwin/jackpot/scatter are metaphors.
- promotion: the same slang with a site/brand, deposit, bonus, link
  or CTA context, so the model keeps catching real promotion.

Holdout families are disjoint from training families. Training side
only; no keyword list or threshold at inference.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

from ml.pipeline.augment_v3 import make_brand, norm_key, obfuscate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v4"

TRAIN_SEED = 20261230
HOLDOUT_SEED = 777004
N_AUG_PER_CLASS = 1500
N_HOLDOUT_PER_CLASS = 600

SYLLABLES_TRAIN = ["pe", "tir", "ga", "cor", "ra", "ja", "ki", "mo",
                   "nu", "se", "lo", "vi", "ka", "di", "pu", "mi"]
SYLLABLES_HOLDOUT = ["vo", "la", "ne", "xi", "tu", "me", "so", "da",
                     "lu", "pa", "ni", "go", "fa", "ro"]
SLANG = ["gacor", "maxwin", "jackpot", "scatter", "rungkad"]
RELIGIOUS = ["sholat", "ngaji", "sedekah", "puasa", "dzikir", "tahajud",
             "berdoa", "tarawih", "mengaji", "beramal", "sahur", "berbuka"]
EVERYDAY = ["rezeki", "dagangan", "panen", "jualan", "usaha", "toko",
            "kebun", "sawah", "warung", "bisnis", "orderan", "pelanggan"]
SCHOOL = ["belajar", "ujian", "tugas kuliah", "presentasi", "skripsi",
          "latihan soal", "hafalan", "praktikum"]
SPORT = ["futsal", "bola", "badminton", "lari pagi", "basket", "renang"]
CTA = ["cek bio", "link di bio", "daftar sekarang", "gas sekarang",
       "buruan daftar", "klik profil"]
NOMINALS = ["5rb", "10rb", "20rb", "25rb", "50rb", "100rb"]

NONPROMO_TRAIN = [
    ("tr4_ayo_ibadah_slang", "ayo {religious} pahalanya {slang}"),
    ("tr4_ibadah_slang", "{religious} berjamaah pahalanya {slang} banget"),
    ("tr4_ayo_ibadah", "ayo {religious} bareng di masjid nanti malam"),
    ("tr4_rezeki_slang", "{everyday} lagi {slang} hari ini alhamdulillah"),
    ("tr4_ayo_kerja_slang", "ayo semangat {everyday} lagi {slang}"),
    ("tr4_school_slang", "{school} hari ini {slang} banget hasilnya"),
    ("tr4_ayo_sport", "ayo {sport} bareng nanti sore di lapangan"),
    ("tr4_sport_slang", "main {sport} tadi {slang} banget skornya"),
    ("tr4_panen", "panen tahun ini hasilnya melimpah ruah"),
    ("tr4_dagangan", "dagangan ibu laris manis sejak pagi"),
]
NONPROMO_HOLDOUT = [
    ("ho4_ibadah_pahala", "semoga {religious} kita pahalanya berlipat ganda"),
    ("ho4_usaha_lancar", "{everyday} lancar terus bulan ini bersyukur banget"),
    ("ho4_belajar_semangat", "semangat {school} besok pagi jangan lupa sarapan"),
    ("ho4_sport_seru", "{sport} bareng teman memang paling seru"),
]
PROMO_TRAIN = [
    ("tr4_brand_slang_cta", "{brand} lagi {slang} {cta}"),
    ("tr4_ayo_main_brand", "ayo main di {brand} lagi {slang}"),
    ("tr4_slot_slang_depo", "slot {slang} depo {nominal} {cta}"),
    ("tr4_situs_slang", "situs {slang} terpercaya depo {nominal}"),
    ("tr4_brand_bonus", "{brand} bonus member baru {slang} {cta}"),
    ("tr4_main_slang_brand", "main {slang} di {brand} wd lancar"),
]
PROMO_HOLDOUT = [
    ("ho4_brand_hari_ini", "{brand} hari ini {slang} jangan kelewatan"),
    ("ho4_depo_main", "depo {nominal} langsung main {slang} di {brand}"),
    ("ho4_rekomendasi_situs", "rekomendasi situs {slang} buat kalian {cta}"),
]


def render(rng, template, syllables):
    return template.format(
        brand=make_brand(rng, syllables),
        slang=rng.choice(SLANG),
        religious=rng.choice(RELIGIOUS),
        everyday=rng.choice(EVERYDAY),
        school=rng.choice(SCHOOL),
        sport=rng.choice(SPORT),
        cta=rng.choice(CTA),
        nominal=rng.choice(NOMINALS),
    ).strip()


def generate(n_per_class, seed, promo_templates, nonpromo_templates,
             syllables, exclude_norm):
    rng = random.Random(seed)
    rows, seen = [], set()
    for label, templates in ((1, promo_templates), (0, nonpromo_templates)):
        made, attempts = 0, 0
        while made < n_per_class:
            attempts += 1
            assert attempts < n_per_class * 120, "generator cannot reach quota"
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
        "purpose": (
            "v4: metaphorical gambling slang hard negatives (religious/"
            "everyday contexts) balanced with promo-context rows; "
            "training side only, no rules at inference."
        ),
        "train_seed": TRAIN_SEED,
        "holdout_seed": HOLDOUT_SEED,
        "augmentation_rows": len(aug),
        "augmentation_per_class": N_AUG_PER_CLASS,
        "holdout_rows": len(holdout),
        "holdout_per_class": N_HOLDOUT_PER_CLASS,
        "train_families": [f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN],
        "holdout_families": [f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT],
        "families_disjoint": not (
            {f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN}
            & {f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT}
        ),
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
    (OUT / "augmentation_v4_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
