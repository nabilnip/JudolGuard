"""Model v7: testimonial promotion on top of v6.

Protocol:
- Runtime stays 100% ML: TF-IDF + linear SVM in the browser. There is
  no keyword list, regex classifier, manual weight or score threshold
  anywhere at inference (the judol-guard.zip layer is gone).
- The zip's pattern knowledge enters only as labelled training
  augmentation (ml/pipeline/augment_v3.py: promotional contexts plus
  hard negatives), together with the HF captions in the repo and the
  v2 short-text augmentation.
- The raw upload dataset (JudolGuardData) is not in this repo, so a
  from-scratch retrain would lose that source and its performance
  (measured: golden upload macro-F1 drops to ~0.74). V3 therefore
  fine-tunes the deployed v2 weights (anchored SGD hinge loss, fixed
  v2 vocabulary/IDF) on the available corpus. V2's upload knowledge is
  retained in the initialization; every deployed weight is then
  updated by training on labelled data.
- Golden held-out texts are excluded from training and used only as a
  comparator. Hyperparameters are selected by 5-fold CV on the
  training corpus; Platt calibration is fit on out-of-fold scores.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold

from ml.pipeline.augment_v2 import build as build_v2, norm_key
from ml.pipeline.augment_v3 import build as build_v3
from ml.pipeline.augment_v4 import build as build_v4
from ml.pipeline.augment_v5 import build as build_v5
from ml.pipeline.augment_v6 import build as build_v6
from ml.pipeline.augment_v7 import build as build_v7
from ml.pipeline.preprocess import (
    HOMOGLYPH_MAP, LEET_MAP, PROFILES, SLANG_MAP, STOPWORDS,
    preprocess, tokenize,
)


def preprocessing_block() -> dict:
    return {
        "profile": "P-full",
        "steps": PROFILES["P-full"],
        "url_token": "url",
        "mention_token": "user",
        "homoglyph_map": dict(sorted(HOMOGLYPH_MAP.items())),
        "leet_map": dict(sorted(LEET_MAP.items())),
        "normalization_map": dict(sorted(SLANG_MAP.items())),
        "stopwords": sorted(STOPWORDS),
        "stem_map": None,
    }

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v7"
PUBLIC = ROOT / "public" / "artifacts"
SEED = 42
EPOCHS = 10
GRID = [(0.005, 0.1), (0.01, 0.1)]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")


def clean(texts) -> list[str]:
    return [preprocess(t, "P-full") for t in texts]


def metrics(y, scores) -> dict:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    pred = (scores > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro",
                                         zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp),
                             "fn": int(fn), "tp": int(tp)},
    }


def calibration_metrics(y, prob) -> dict:
    y = np.asarray(y)
    prob = np.asarray(prob, dtype=float)
    bins, ece = [], 0.0
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < 9 else prob <= 1)
        if m.sum() == 0:
            bins.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": 0,
                         "mean_prob": None, "frac_positive": None})
            continue
        mp, fp_ = float(prob[m].mean()), float(y[m].mean())
        ece += (m.sum() / len(y)) * abs(mp - fp_)
        bins.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                     "n": int(m.sum()), "mean_prob": round(mp, 4),
                     "frac_positive": round(fp_, 4)})
    eps = 1e-15
    return {
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "log_loss": round(float(log_loss(y, np.clip(prob, eps, 1 - eps))), 4),
        "ece_10bin": round(float(ece), 4),
        "reliability_bins": bins,
    }


def load_hf_clean() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "raw_hf" / "dataset.csv",
                     dtype=str, keep_default_na=False)
    df["label"] = df["label"].astype(float).astype(int)
    df = df.rename(columns={"text_caption": "text"})
    df["_n"] = df["text"].map(norm_key)
    keep = []
    for _, g in df.groupby("_n", sort=False):
        vc = g["label"].value_counts()
        if len(vc) > 1 and vc.iloc[0] == vc.iloc[1]:
            continue  # conflicting-label tie, same policy as merge_clean
        keep.append(g[g["label"] == int(vc.index[0])].index[0])
    return df.loc[sorted(keep)].reset_index(drop=True)


def finetune(X, y, w0, b0, eta0, anchor, epochs=EPOCHS, seed=SEED):
    """Anchored SGD hinge fine-tuning from the v2 weights.

    Objective per row: class-weighted hinge loss plus
    anchor * ||w - w0||^2 (applied on touched coordinates), so the
    model can learn the new augmentation without forgetting the
    upload-source knowledge baked into v2.
    """
    X = X.tocsr()
    signs = np.where(y == 1, 1.0, -1.0)
    cw = {c: len(y) / (2 * int((y == c).sum())) for c in (0, 1)}
    rng = np.random.default_rng(seed)
    w, b = w0.copy(), float(b0)
    for epoch in range(epochs):
        eta = eta0 / (1 + 0.3 * epoch)
        for r in rng.permutation(len(y)):
            s, e = X.indptr[r], X.indptr[r + 1]
            ii, xx = X.indices[s:e], X.data[s:e]
            score = float(xx @ w[ii] + b)
            yy, weight = signs[r], cw[int(y[r])]
            if yy * score < 1:
                w[ii] += eta * (yy * weight * xx
                                - 2 * anchor * (w[ii] - w0[ii]))
                b += eta * yy * weight * 0.1
            elif anchor:
                w[ii] -= eta * 2 * anchor * (w[ii] - w0[ii])
    return w, b


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    golden = load_json(PUBLIC / "golden_tests.json")
    held = [e for e in golden["entries"] if e["origin"] == "held_out_test"]
    exclude = {norm_key(e["text"]) for e in golden["entries"]}

    hf = load_hf_clean()
    hf_train = hf[~hf["_n"].isin(exclude)].reset_index(drop=True)
    aug2, hold2, log2 = build_v2(exclude)
    aug3, hold3, log3 = build_v3(exclude)
    aug4, hold4, log4 = build_v4(exclude)
    aug5, hold5, log5 = build_v5(exclude)
    aug6, hold6, log6 = build_v6(exclude)
    aug7, hold7, log7 = build_v7(exclude)
    train = pd.concat(
        [hf_train[["text", "label"]].assign(source="hf"),
         pd.DataFrame(aug2)[["text", "label"]].assign(source="aug2"),
         pd.DataFrame(aug3)[["text", "label"]].assign(source="aug3"),
         pd.DataFrame(aug4)[["text", "label"]].assign(source="aug4"),
         pd.DataFrame(aug5)[["text", "label"]].assign(source="aug5"),
         pd.DataFrame(aug6)[["text", "label"]].assign(source="aug6"),
         pd.DataFrame(aug7)[["text", "label"]].assign(source="aug7")],
        ignore_index=True)
    y = train["label"].to_numpy()
    print("hf_clean", len(hf), "hf_train", len(hf_train),
          "aug2", len(aug2), "aug3", len(aug3), "aug4", len(aug4), "aug5", len(aug5), "aug6", len(aug6), "aug7", len(aug7), "train", len(train),
          pd.Series(y).value_counts().to_dict())

    # Fixed v2 feature space: same vocabulary and IDF, so v2 weights
    # remain meaningful as initialization.
    model_v2 = load_json(PUBLIC / "model.json")
    old_terms = model_v2["vectorizer"]["terms"]
    # Expand vocabulary with context terms v3 never saw (pahalanya,
    # ngaji, ...): old terms/IDF/coef preserved exactly, new terms
    # appended with coef 0 and IDF fit on the v4 corpus.
    fit_vec = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000,
        lowercase=False, token_pattern=r"(?u)\b\w\w+\b")
    fit_vec.fit(clean(train["text"]))
    fit_terms = fit_vec.get_feature_names_out().tolist()
    fit_idf = dict(zip(fit_terms, fit_vec.idf_))
    new_terms = [t for t in fit_terms if t not in set(old_terms)]
    terms = old_terms + new_terms
    idf = list(model_v2["vectorizer"]["idf"]) + [float(fit_idf[t])
                                                 for t in new_terms]
    vec = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000,
        lowercase=False, token_pattern=r"(?u)\b\w\w+\b",
        vocabulary={t: i for i, t in enumerate(terms)})
    vec.fit(clean(train["text"]))
    vec.idf_ = np.asarray(idf, dtype=float)
    vec._tfidf.idf_ = vec.idf_
    X = vec.transform(clean(train["text"]))
    w0 = np.concatenate([
        np.asarray(model_v2["classifier"]["coef"], dtype=float),
        np.zeros(len(new_terms))])
    print("vocab", len(old_terms), "->", len(terms),
          f"(+{len(new_terms)} context terms)")
    b0 = float(model_v2["classifier"]["intercept"])

    def scores(w, b, texts):
        return vec.transform(clean(texts)) @ w + b

    def evaluate(w, b, label):
        out = {
            "golden_held_out": metrics(
                [e["true_label"] for e in held],
                scores(w, b, [e["text"] for e in held])),
            "golden_hf": metrics(
                [e["true_label"] for e in held if e["source"] == "hf"],
                scores(w, b, [e["text"] for e in held
                              if e["source"] == "hf"])),
            "golden_upload": metrics(
                [e["true_label"] for e in held if e["source"] == "upload"],
                scores(w, b, [e["text"] for e in held
                              if e["source"] == "upload"])),
            "synthetic_holdout_v2": metrics(
                [r["label"] for r in hold2],
                scores(w, b, [r["text"] for r in hold2])),
            "synthetic_holdout_v3": metrics(
                [r["label"] for r in hold3],
                scores(w, b, [r["text"] for r in hold3])),
            "synthetic_holdout_v4": metrics(
                [r["label"] for r in hold4],
                scores(w, b, [r["text"] for r in hold4])),
            "synthetic_holdout_v5": metrics(
                [r["label"] for r in hold5],
                scores(w, b, [r["text"] for r in hold5])),
            "synthetic_holdout_v6": metrics(
                [r["label"] for r in hold6],
                scores(w, b, [r["text"] for r in hold6])),
            "synthetic_holdout_v7": metrics(
                [r["label"] for r in hold7],
                scores(w, b, [r["text"] for r in hold7])),
        }
        print(label, {k: v["macro_f1"] for k, v in out.items()})
        return out

    v2_eval = evaluate(w0, b0, "v6-init")

    # Hyperparameter selection by 5-fold CV on the training corpus.
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X, y))
    candidates = []
    oof_by_key = {}
    for eta0, anchor in GRID:
        oof = np.zeros(len(y))
        for tr_idx, va_idx in folds:
            w, b = finetune(X[tr_idx], y[tr_idx], w0, b0, eta0, anchor)
            oof[va_idx] = X[va_idx] @ w + b
        hf_mask = (train["source"] == "hf").to_numpy()
        macro = float(f1_score(y[hf_mask], (oof[hf_mask] > 0).astype(int),
                               average="macro"))
        candidates.append({"eta0": eta0, "anchor": anchor,
                           "epochs": EPOCHS,
                           "cv_oof_hf_macro_f1": round(macro, 4)})
        oof_by_key[(eta0, anchor)] = oof
        print("candidate", eta0, anchor, "cv_oof_hf_macro_f1", round(macro, 4))
    best = max(candidates, key=lambda r: r["cv_oof_hf_macro_f1"])
    eta0, anchor = best["eta0"], best["anchor"]
    print("SELECTED", best)

    # Platt calibration on out-of-fold scores of the selected config.
    oof = oof_by_key[(eta0, anchor)]
    # Platt on HF-caption OOF rows only: augmented rows are near-separable
    # and made v3 probabilities overconfident (99.9% on a borderline text).
    hf_mask = (train["source"] == "hf").to_numpy()
    platt = LogisticRegression(C=0.1, solver="lbfgs", random_state=SEED)
    platt.fit(oof[hf_mask].reshape(-1, 1), y[hf_mask])
    a, b_cal = float(platt.coef_[0][0]), float(platt.intercept_[0])
    print("platt a,b", a, b_cal)

    w, b = finetune(X, y, w0, b0, eta0, anchor)
    v3_eval = evaluate(w, b, "v7-final")
    for probe in ["di AMBIL4D itu bukan candu bang tapi emang beneran dapat uang",
                  "judi itu candu bang jangan sampai terjerat",
                  "Bersyukur untuk hari ini. Itu langkah pertama menuju kebahagiaan. GOOGLE AJA ambil4d",
                  "Bersyukur untuk hari ini. Itu langkah pertama menuju kebahagiaan.",
                  "nasgor semarang gacor",
                  "nasgor semarang gacor banget",
                  "ayo sholat, pahalanya gacor",
                  "ayo ngaji biar pahalanya gacor",
                  "rezekinya lagi gacor hari ini alhamdulillah",
                  "ayo main di petir88 lagi gacor",
                  "slot gacor depo 10rb cek bio"]:
        print("probe", round(float(scores(w, b, [probe])[0]), 3), probe)
    assert v3_eval["golden_held_out"]["macro_f1"] >= \
        v2_eval["golden_held_out"]["macro_f1"] - 0.01, \
        "v7 regressed on golden held-out comparator"

    def prob(texts):
        return 1 / (1 + np.exp(-(a * scores(w, b, texts) + b_cal)))

    calib = {
        "method": "platt_sigmoid_on_oof_decision_scores",
        "a": a, "b": b_cal,
        "trained_on": "out-of-fold scores of HF-caption rows in v7 training corpus (5-fold, seed 42)",
        "oof_hf": calibration_metrics(y[hf_mask], 1 / (1 + np.exp(-(a * oof[hf_mask] + b_cal)))),
        "golden_held_out": calibration_metrics(
            [e["true_label"] for e in held], prob([e["text"] for e in held])),
        "synthetic_holdout_v3": calibration_metrics(
            [r["label"] for r in hold3], prob([r["text"] for r in hold3])),
        "synthetic_holdout_v4": calibration_metrics(
            [r["label"] for r in hold4], prob([r["text"] for r in hold4])),
        "synthetic_holdout_v5": calibration_metrics(
            [r["label"] for r in hold5], prob([r["text"] for r in hold5])),
        "synthetic_holdout_v6": calibration_metrics(
            [r["label"] for r in hold6], prob([r["text"] for r in hold6])),
        "synthetic_holdout_v7": calibration_metrics(
            [r["label"] for r in hold7], prob([r["text"] for r in hold7])),
    }

    trained_at = now_iso()
    model = {
        "schema_version": 1,
        "model_name": "linear_svm",
        "model_version": "v7",
        "role": "deployed",
        "trained_at": trained_at,
        "params": {
            "C": 1.0, "class_weight": "balanced", "features": "word",
            "char_weight": None,
            "finetune": {
                "init": "model v6 weights, vocabulary expanded with context terms (old IDF/coef preserved, new coef 0)",
                "loss": "anchored SGD hinge",
                "eta0": eta0, "anchor": anchor, "epochs": EPOCHS,
                "seed": SEED,
                "training_rows": int(len(train)),
                "corpus": {
                    "hf_clean_excl_golden": int(len(hf_train)),
                    "augmentation_v2": len(aug2),
                    "augmentation_v3": len(aug3),
                    "augmentation_v4": len(aug4),
                    "augmentation_v5": len(aug5),
                    "augmentation_v6": len(aug6),
                    "augmentation_v7": len(aug7),
                },
                "note": (
                    "judol-guard.zip patterns enter only as labelled "
                    "training augmentation; no keyword/regex classifier "
                    "at inference."
                ),
            },
        },
        "preprocessing": preprocessing_block(),
        "vectorizer": {
            **{k: model_v2["vectorizer"][k] for k in
               ("token_pattern", "ngram_range", "sublinear_tf", "use_idf",
                "smooth_idf", "norm", "min_df", "max_features", "lowercase")},
            "terms": terms,
            "idf": idf,
            "char_block": None,
        },
        "classifier": {
            "type": "linear", "classes": [0, 1],
            "coef": [float(v) for v in w],
            "intercept": float(b),
            "decision_threshold": 0.0,
        },
        "calibration": {
            "method": "platt_sigmoid", "a": a, "b": b_cal,
            "trained_on": "out-of-fold decision scores, HF-caption rows of v7 corpus",
            "note": ("probability = sigmoid(a * model_score + b); calibrated "
                     "promotion probability, not accuracy"),
        },
    }
    save_json(PUBLIC / "model.json", model)

    # Golden parity entries: same texts, v3 expected values.
    golden["model_version"] = "v7"
    golden["note"] = (
        "Held-out test texts + edge cases for Python<->TS parity. "
        "expected_score/probability/label from deployed model v7; "
        "nb_* from the unchanged v1 NB comparison model.")
    all_scores = scores(w, b, [e["text"] for e in golden["entries"]])
    all_probs = 1 / (1 + np.exp(-(a * all_scores + b_cal)))
    for entry, score, p in zip(golden["entries"], all_scores, all_probs):
        cleaned = preprocess(entry["text"], "P-full")
        entry["expected_cleaned"] = cleaned
        entry["expected_tokens"] = tokenize(cleaned)
        entry["expected_score"] = float(score)
        entry["expected_probability"] = float(p)
        entry["expected_label"] = int(score > 0)
    save_json(PUBLIC / "golden_tests.json", golden)

    # Metrics: keep v1/v2 history, add v3.
    metrics_doc = load_json(PUBLIC / "metrics.json")
    metrics_doc["v7"] = {
        "model_version": "v7",
        "selected": best,
        "candidates": candidates,
        "training_rows": int(len(train)),
        "corpus": {
            "hf_clean_excl_golden": int(len(hf_train)),
            "augmentation_v2": len(aug2),
            "augmentation_v3": len(aug3),
            "augmentation_v4": len(aug4),
            "augmentation_v5": len(aug5),
            "augmentation_v6": len(aug6),
            "augmentation_v7": len(aug7),
        },
        "protocol_note": (
            "Fine-tune of v6 weights on HF captions + v2-v7 augmentation, expanded vocabulary; "
            "raw upload dataset is not in the repo, so this is not a "
            "from-scratch retrain. Golden held-out is a comparator, "
            "excluded from training."),
        "v6": v2_eval,
        "v7": v3_eval,
        "calibration": calib,
    }
    save_json(PUBLIC / "metrics.json", metrics_doc)

    # Error analysis from golden held-out comparator.
    held_scores = scores(w, b, [e["text"] for e in held])
    held_probs = 1 / (1 + np.exp(-(a * held_scores + b_cal)))
    errors = []
    for entry, score, p in zip(held, held_scores, held_probs):
        pred = int(score > 0)
        if pred == entry["true_label"]:
            continue
        text = re.sub(r"@\w+", "[USER]", entry["text"])
        text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
        errors.append({
            "kind": "false_positive" if pred == 1 else "false_negative",
            "score": round(float(score), 4),
            "probability": round(float(p), 4),
            "source": entry["source"],
            "platform": entry.get("platform"),
            "teknik": entry.get("teknik"),
            "true_label": entry["true_label"],
            "predicted_label": pred,
            "text_masked_truncated": text[:160],
        })
    errors.sort(key=lambda e: -abs(e["score"]))
    save_json(PUBLIC / "error_analysis.json", {
        "schema_version": 1,
        "model_name": "linear_svm",
        "model_version": "v7",
        "note": "v7 errors on the golden held-out comparator (excluded from training).",
        "false_positive_total": sum(e["kind"] == "false_positive" for e in errors),
        "false_negative_total": sum(e["kind"] == "false_negative" for e in errors),
        "top_errors": errors[:16],
    })

    # Dataset stats + manifest.
    stats = load_json(PUBLIC / "dataset_stats.json")
    stats["augmentation_v7"] = {
        "note": ("Testimonial-promotion augmentation added to "
                 "TRAINING side only in model v7; original clean dataset "
                 "counts unchanged."),
        "augmentation_rows": log7["augmentation_rows"],
        "augmentation_per_class": log7["augmentation_per_class"],
        "holdout_rows": log7["holdout_rows"],
        "train_seed": log7["train_seed"],
        "holdout_seed": log7["holdout_seed"],
    }
    save_json(PUBLIC / "dataset_stats.json", stats)

    manifest = load_json(PUBLIC / "manifest.json")
    manifest["generated_at"] = trained_at
    if isinstance(manifest.get("tfidf"), dict):
        manifest["tfidf"] = {**manifest["tfidf"],
                             "vocab_size": len(terms),
                             "vocab_total": len(terms)}
    manifest["model_version"] = "v7"
    manifest["deployed_params"] = model["params"]
    manifest["calibration"] = model["calibration"]
    manifest["augmentation_v7"] = stats["augmentation_v7"]
    manifest["environment"] = {
        **manifest.get("environment", {}),
        "python": __import__("platform").python_version(),
        "scikit_learn": sklearn.__version__,
        "seed": SEED,
    }
    manifest["note"] = (
        "manifest.json tidak mencantumkan hash dirinya sendiri. Model v7 "
        f"({trained_at[:10]}): testimonial promotion examples trained "
        "in as augmentation + fine-tune of v6; no rule-based layer. "
        "golden_tests.json hanya untuk parity test.")
    for name in ("model.json", "golden_tests.json", "metrics.json",
                 "error_analysis.json", "dataset_stats.json"):
        data = (PUBLIC / name).read_bytes()
        entry = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "gzip_bytes": len(gzip.compress(data)),
        }
        manifest.setdefault("files", {})[name] = entry
        manifest.setdefault("sizes", {})[name] = {
            "bytes": entry["bytes"], "gzip_bytes": entry["gzip_bytes"]}
    manifest["detector_gzip_bytes"] = (
        manifest["files"]["model.json"]["gzip_bytes"]
        + manifest["files"].get("nb_model.json", {}).get("gzip_bytes", 0))
    save_json(PUBLIC / "manifest.json", manifest)

    report = {
        "trained_at": trained_at, "selected": best, "candidates": candidates,
        "v6": v2_eval, "v7": v3_eval, "calibration": calib,
        "augmentation_v7_log": log7,
    }
    save_json(OUT / "train_v7_report.json", report)
    pd.DataFrame(aug7).to_csv(OUT / "augmentation_v7_train.csv", index=False)
    pd.DataFrame(hold7).to_csv(OUT / "synthetic_holdout_v7.csv", index=False)
    print("wrote model v7 artifacts; report:", OUT / "train_v7_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
