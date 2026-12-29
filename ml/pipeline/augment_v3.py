"""Model v3 training augmentation: zip-prototype signals, learned not ruled.

The standalone ``judol-guard.zip`` prototype detected spam with manual
keyword weights and regex thresholds. Model v3 removes that runtime
layer entirely. Instead, the patterns that prototype knew about --
gambling vocabulary in promotional context, brand+number names,
deposit/withdraw nominals, bonus percentages, fancy-Unicode fonts,
leetspeak -- are turned into labelled TRAINING examples here, balanced
with hard negatives where the same words are innocent (slot parkir,
anti-gambling warnings, bank deposits, employee bonuses, mythology).
The Linear SVM then learns its own weights from data; at inference
there is no keyword list, no regex classifier and no manual threshold
anywhere in the app.

Holdout rows use different phrase families, a different seed and a
different brand syllable pool, so they measure generalization rather
than template memorization. Augmentation touches training only.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v3"

TRAIN_SEED = 20261229
HOLDOUT_SEED = 777003
N_AUG_PER_CLASS = 4000
N_HOLDOUT_PER_CLASS = 800

# Vocabulary the zip prototype scored by hand. Here it only seeds
# training sentences; the model learns whatever weight the data supports.
PROMO_PHRASES = [
    "gacor", "maxwin", "scatter hitam", "jackpot", "togel", "toto",
    "mahjong ways", "pragmatic", "rtp tinggi", "jp paus", "anti rungkad",
    "rungkad", "pola gacor", "bet kecil", "pg soft", "sbobet", "judol",
    "slot gacor", "zeus petir", "olympus maxwin", "wd lancar",
    "bonus new member", "link alternatif", "situs terpercaya",
    "bo terpercaya", "cek bio", "deposit kecil", "garansi kekalahan",
]
CTA = [
    "cek bio", "link di bio", "daftar sekarang", "klaim sekarang",
    "gas sekarang", "buruan daftar", "klik profil", "langsung daftar",
    "jangan ketinggalan", "cobain sekarang",
]
SYLLABLES_TRAIN = [
    "pe", "tir", "ze", "us", "ga", "cor", "ma", "xwin", "slo", "ta",
    "ra", "ja", "ki", "mo", "nu", "se", "lo", "vi", "an", "ber", "ka",
    "di", "pu", "mi", "sa", "ru", "ke", "la", "no", "fi", "da", "pra",
]
SYLLABLES_HOLDOUT = [
    "vo", "la", "ne", "xi", "tu", "ra", "me", "so", "ki", "da",
    "lu", "pa", "re", "ni", "ta", "go", "ze", "mi", "fa", "ro",
]
BRAND_SUFFIX = ["77", "88", "99", "138", "168", "303", "365", "777", "888", "999"]
NOMINALS = ["5rb", "10rb", "20rb", "25rb", "50rb", "100rb", "10 ribu", "25 ribu"]
BONUS_PCT = ["50%", "100%", "150%", "200%", "300%"]

PROMO_TRAIN = [
    ("tr3_brand_phrase_cta", "{brand} {phrase} {cta}"),
    ("tr3_phrase_brand", "{phrase} di {brand} {cta}"),
    ("tr3_depo_brand", "depo {nominal} di {brand} langsung wd lancar"),
    ("tr3_bonus_brand", "bonus {pct} buat member baru di {brand} {cta}"),
    ("tr3_phrase_phrase", "{phrase} {phrase2} {cta}"),
    ("tr3_situs_phrase", "situs {phrase} terpercaya {cta}"),
    ("tr3_brand_depo_bonus", "{brand} depo {nominal} bonus {pct} {cta}"),
    ("tr3_cari_phrase", "yang cari {phrase} merapat {cta}"),
    ("tr3_main_brand_phrase", "main di {brand} lagi {phrase}"),
    ("tr3_wd_brand", "wd lancar di {brand} {phrase}"),
    ("tr3_link_brand", "link alternatif {brand} {phrase} {cta}"),
    ("tr3_modal_brand", "modal {nominal} bisa maxwin di {brand}"),
]
PROMO_HOLDOUT = [
    ("ho3_brand_banget", "{brand} {phrase} banget buruan"),
    ("ho3_masuk_brand", "masuk ke {brand} ada bonus {pct}"),
    ("ho3_phrase_aja", "{phrase} aja di {brand} dijamin puas"),
    ("ho3_depo_aja", "cukup depo {nominal} sudah bisa main {phrase}"),
    ("ho3_rekomendasi", "rekomendasi situs {phrase} buat kalian {cta}"),
    ("ho3_brand_hari_ini", "{brand} hari ini lagi {phrase} jangan sampai kelewatan"),
]

# Hard negatives: same surface words, innocent meaning. Without these the
# model would just relearn the zip's keyword list.
NONPROMO_TRAIN = [
    ("tr3_slot_parkir", "info slot parkir di {place} masih kosong ga ya"),
    ("tr3_anti_judi", "jangan main judi online itu merugikan dan bikin kecanduan"),
    ("tr3_berita_judol", "polisi menangkap promotor judol dan memblokir situsnya"),
    ("tr3_deposit_bank", "deposit tabungan di bank bisa mulai {nominal} per bulan"),
    ("tr3_bonus_karyawan", "bonus karyawan tahun ini naik {pct} dari gaji pokok"),
    ("tr3_withdraw_atm", "withdraw tunai di atm terdekat kena biaya admin"),
    ("tr3_zeus_mitologi", "zeus adalah dewa petir dalam mitologi yunani kuno"),
    ("tr3_olympus_gunung", "gunung olympus adalah gunung tertinggi di yunani"),
    ("tr3_pragmatic_filsafat", "filsafat pragmatic membahas kebenaran yang praktis"),
    ("tr3_cek_bio_profil", "cek bio profilku buat lihat jadwal kuliah semester ini"),
    ("tr3_link_alternatif_kelas", "link alternatif pendaftaran kelas sudah dibagikan dosen"),
    ("tr3_jackpot_undian", "undian berhadiah di acara kampus jackpotnya sepeda lipat"),
    ("tr3_scatter_plot", "scatter plot menunjukkan hubungan dua variabel penelitian"),
    ("tr3_rtp_jaringan", "rtp adalah protokol pengiriman data real time di jaringan"),
    ("tr3_toto_nama", "toto adalah nama kucing peliharaan tetanggaku"),
    ("tr3_brand_app", "aplikasi {brand} enak buat catatan kuliah tiap hari"),
    ("tr3_brand_game", "main game {brand} bareng teman seru banget"),
    ("tr3_edu_judi", "edukasi bahaya judi online untuk pelajar di {place}"),
    ("tr3_bonus_pulsa", "bonus pulsa {pct} untuk pembelian paket data bulan ini"),
    ("tr3_depo_sampah", "depo sampah di {place} buka setiap hari minggu pagi"),
]
NONPROMO_HOLDOUT = [
    ("ho3_parkir_penuh", "slot parkir motor di {place} sudah penuh sejak pagi"),
    ("ho3_lapor_judol", "laporkan akun promosi judol ke layanan pengaduan resmi"),
    ("ho3_tabungan", "menabung {nominal} seminggu buat dana darurat keluarga"),
    ("ho3_mitologi", "cerita zeus dan olympus dibahas di kelas sejarah"),
    ("ho3_undian_kampus", "hadiah undian acara kampus diumumkan minggu depan"),
    ("ho3_aplikasi_belajar", "{brand} membantu belajar bahasa setiap hari"),
]
PLACES = [
    "stasiun", "kampus", "mall", "rumah sakit", "bandara", "pasar",
    "gedung serbaguna", "perpustakaan", "terminal", "kantor",
]

LEET = {"a": "4", "i": "1", "e": "3", "o": "0", "s": "5", "t": "7"}
HOMOGLYPH = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у"}
EMOJI = ["🔥", "💸", "✨", "🚀", "🎉", "⚽", "📚", "🎮"]


def _bold(text: str) -> str:
    out = []
    for ch in text:
        if "a" <= ch <= "z":
            out.append(chr(0x1D41A + ord(ch) - 97))
        elif "A" <= ch <= "Z":
            out.append(chr(0x1D400 + ord(ch) - 65))
        else:
            out.append(ch)
    return "".join(out)


def _squared(text: str) -> str:
    out = []
    for ch in text:
        if "a" <= ch <= "z":
            out.append(chr(0x1F130 + ord(ch) - 97))
        elif "A" <= ch <= "Z":
            out.append(chr(0x1F130 + ord(ch) - 65))
        else:
            out.append(ch)
    return "".join(out)


def _circled(text: str) -> str:
    out = []
    for ch in text:
        if "a" <= ch <= "z":
            out.append(chr(0x24D0 + ord(ch) - 97))
        elif "A" <= ch <= "Z":
            out.append(chr(0x24B6 + ord(ch) - 65))
        else:
            out.append(ch)
    return "".join(out)


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def make_brand(rng: random.Random, syllables: list[str]) -> str:
    core = "".join(rng.choice(syllables) for _ in range(rng.choice([2, 2, 3])))
    if rng.random() < 0.85:
        core += rng.choice(BRAND_SUFFIX)
    return core


def obfuscate(rng: random.Random, text: str) -> str:
    """Surface transforms spammers use; applied to both classes alike."""
    kind = rng.choices(
        ["none", "leet", "separator", "homoglyph", "caps", "emoji",
         "bold", "squared", "circled", "leet_bold"],
        weights=[20, 14, 7, 6, 8, 7, 10, 8, 6, 14],
    )[0]
    if kind == "none":
        return text
    if kind == "caps":
        return text.upper()
    if kind == "emoji":
        return f"{rng.choice(EMOJI)} {text} {rng.choice(EMOJI)}"
    if kind in ("bold", "squared", "circled"):
        # Only the first content words get the fancy font, like real spam.
        words = text.split()
        fn = {"bold": _bold, "squared": _squared, "circled": _circled}[kind]
        return " ".join(fn(w) if i < 3 and w.isalpha() else w
                        for i, w in enumerate(words))
    out = []
    for w in text.split():
        brand_like = bool(re.search(r"\d", w))
        if kind in ("leet", "leet_bold") and not brand_like and rng.random() < 0.8:
            w = "".join(LEET.get(c, c) if c in LEET and rng.random() < 0.7 else c
                        for c in w)
        if kind == "separator" and not brand_like and len(w) >= 4 and rng.random() < 0.5:
            w = rng.choice([".", "_", "-"]).join(list(w))
        if kind == "homoglyph" and rng.random() < 0.8:
            w = "".join(HOMOGLYPH.get(c, c) for c in w)
        out.append(w)
    result = " ".join(out)
    if kind == "leet_bold":
        words = result.split()
        result = " ".join(_bold(w) if i == 0 and w.isalpha() else w
                          for i, w in enumerate(words))
    return result


def render(rng: random.Random, template: str, syllables: list[str]) -> str:
    phrase, phrase2 = rng.sample(PROMO_PHRASES, 2)
    return template.format(
        brand=make_brand(rng, syllables),
        phrase=phrase,
        phrase2=phrase2,
        cta=rng.choice(CTA),
        nominal=rng.choice(NOMINALS),
        pct=rng.choice(BONUS_PCT),
        place=rng.choice(PLACES),
    ).strip()


def generate(n_per_class, seed, promo_templates, nonpromo_templates,
             syllables, exclude_norm):
    rng = random.Random(seed)
    rows, seen = [], set()
    for label, templates in ((1, promo_templates), (0, nonpromo_templates)):
        made, attempts = 0, 0
        while made < n_per_class:
            attempts += 1
            assert attempts < n_per_class * 80, "generator cannot reach quota"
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
            "v3: judol-guard.zip pattern knowledge as labelled training "
            "augmentation (promo contexts + hard negatives), training side "
            "only. No keyword weights or thresholds at inference."
        ),
        "train_seed": TRAIN_SEED,
        "holdout_seed": HOLDOUT_SEED,
        "augmentation_rows": len(aug),
        "augmentation_per_class": N_AUG_PER_CLASS,
        "holdout_rows": len(holdout),
        "holdout_per_class": N_HOLDOUT_PER_CLASS,
        "brand_policy": "invented syllable brands + popular suffix numbers; no real site list",
        "train_families": [f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN],
        "holdout_families": [f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT],
        "families_disjoint": not (
            {f for f, _ in PROMO_TRAIN + NONPROMO_TRAIN}
            & {f for f, _ in PROMO_HOLDOUT + NONPROMO_HOLDOUT}
        ),
        "obfuscations": ["leet", "separator", "homoglyph", "caps", "emoji",
                         "bold", "squared", "circled", "leet_bold", "none"],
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
    (OUT / "augmentation_v3_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
