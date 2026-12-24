import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import train_test_split

from src.baselines import (
    RuleBasedSMSBaseline,
    RuleBasedURLBaseline,
    build_logreg_sms_baseline,
)
from src.features import (
    build_url_feature_matrix,
    extract_urls_from_text,
    load_sms_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
INDIA_CSV = ROOT / "data" / "india_test_set.csv"


def fpr_at_recall(y_true: np.ndarray, y_scores: np.ndarray, target_recall: float = 0.95) -> float:
    """Return the lowest false-positive rate achievable at >= target_recall."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    valid = np.where(tpr >= target_recall)[0]
    if len(valid) == 0:
        return 1.0
    return float(fpr[valid[0]])


def eval_binary(y_true: np.ndarray, y_scores: np.ndarray) -> dict:
    pr_auc = float(average_precision_score(y_true, y_scores))
    fpr95 = fpr_at_recall(y_true, y_scores, target_recall=0.95)
    preds = (y_scores >= 0.5).astype(int)
    recall_50 = float(((preds == 1) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1))
    fpr_50 = float(((preds == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1))
    return {
        "pr_auc": round(pr_auc, 4),
        "fpr_at_95_recall": round(fpr95, 4),
        "recall_at_05": round(recall_50, 4),
        "fpr_at_05": round(fpr_50, 4),
    }


def combined_triage_score(
    texts: pd.Series,
    sms_model,
    url_model,
    tranco_domains: set[str],
    url_feature_cols: list[str],
) -> np.ndarray:
    """Score SMS text and any embedded URLs, taking the max risk score."""
    sms_probs = sms_model.predict_proba(texts)[:, 1]
    final_scores = []

    for text, sms_p in zip(texts, sms_probs):
        urls = extract_urls_from_text(str(text))
        if urls:
            u_feats = build_url_feature_matrix(pd.Series(urls), tranco_domains)[url_feature_cols]
            url_p = float(url_model.predict_proba(u_feats)[:, 1].max())
            final_scores.append(max(float(sms_p), url_p))
        else:
            final_scores.append(float(sms_p))

    return np.asarray(final_scores, dtype=float)


# --- Adversarial Perturbations ---
HOMOGLYPH_MAP = str.maketrans(
    {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "i": "1", "s": "$"}
)


def perturb_homoglyphs(text: str) -> str:
    """Replace common letters with Cyrillic/leet look-alikes outside URLs."""
    tokens = str(text).split()
    out = []
    for tok in tokens:
        if "http" in tok.lower() or "www." in tok.lower():
            out.append(tok)
        else:
            out.append(tok.translate(HOMOGLYPH_MAP))
    return " ".join(out)


def perturb_odd_spacing(text: str) -> str:
    """Insert spaces/dots inside high-signal scam keywords."""
    targets = ["KYC", "kyc", "UPI", "upi", "OTP", "otp", "PAN", "bank", "refund", "claim", "lottery", "click"]
    out = str(text)
    for word in targets:
        spaced = " ".join(list(word))
        out = re.sub(rf"\b{re.escape(word)}\b", spaced, out)
    return out


def run_leakage_demo() -> dict:
    """Compare naive random split (with duplicates) vs deduplicated split on UCI SMS."""
    sms_path = ROOT / "data" / "raw" / "sms" / "SMSSpamCollection"
    rows = []
    with sms_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) == 2:
                label = 1 if parts[0].strip().lower() == "spam" else 0
                rows.append((parts[1], label))
    raw_df = pd.DataFrame(rows, columns=["text", "label"])

    naive_tr, naive_te = train_test_split(
        raw_df, test_size=0.2, stratify=raw_df["label"], random_state=42
    )
    overlap = len(set(naive_tr["text"]).intersection(set(naive_te["text"])))

    m_naive = build_logreg_sms_baseline()
    m_naive.fit(naive_tr["text"], naive_tr["label"])
    naive_scores = m_naive.predict_proba(naive_te["text"])[:, 1]
    naive_metrics = eval_binary(naive_te["label"].values, naive_scores)

    # Deduplicate in memory instead of re-reading from disk
    norm_key = raw_df["text"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    clean_df = raw_df.loc[~norm_key.duplicated(keep="first")].reset_index(drop=True)
    duplicates_removed = len(raw_df) - len(clean_df)

    clean_tr, clean_te = train_test_split(
        clean_df, test_size=0.2, stratify=clean_df["label"], random_state=42
    )
    m_clean = build_logreg_sms_baseline()
    m_clean.fit(clean_tr["text"], clean_tr["label"])
    clean_scores = m_clean.predict_proba(clean_te["text"])[:, 1]
    clean_metrics = eval_binary(clean_te["label"].values, clean_scores)

    return {
        "duplicates_in_raw": int(duplicates_removed),
        "exact_test_overlap_in_naive_split": int(overlap),
        "naive_split_logreg": naive_metrics,
        "clean_split_logreg": clean_metrics,
    }

def main() -> None:
    meta = json.loads((MODELS_DIR / "train_meta.json").read_text(encoding="utf-8"))
    url_feature_cols = meta["url_feature_cols"]
    basic_url_cols = meta["basic_url_cols"]

    sms_logreg = joblib.load(MODELS_DIR / "sms_logreg.joblib")
    sms_lgbm = joblib.load(MODELS_DIR / "sms_lgbm.joblib")
    url_logreg = joblib.load(MODELS_DIR / "url_logreg.joblib")
    url_lgbm = joblib.load(MODELS_DIR / "url_lgbm.joblib")
    tranco_domains = joblib.load(MODELS_DIR / "tranco_top100k.joblib")

    sms_test = pd.read_csv(PROCESSED_DIR / "sms_test.csv")
    text_col = "text" if "text" in sms_test.columns else sms_test.columns[0]
    label_col = "label" if "label" in sms_test.columns else sms_test.columns[1]
    y_sms = sms_test[label_col].values

    url_test = pd.read_csv(PROCESSED_DIR / "url_test.csv")
    y_url = url_test["is_phishing"].values

    print("[1/4] Evaluating SMS models on deduplicated UCI test set...")
    sms_results = {
        "Rule-Based Baseline": eval_binary(y_sms, RuleBasedSMSBaseline().predict_proba(sms_test[text_col])[:, 1]),
        "TF-IDF + LogReg Baseline": eval_binary(y_sms, sms_logreg.predict_proba(sms_test[text_col])[:, 1]),
        "Word+Char TF-IDF + Calibrated LGBM": eval_binary(y_sms, sms_lgbm.predict_proba(sms_test[text_col])[:, 1]),
    }

    print("[2/4] Evaluating URL models on pre-click PhiUSIIL test set...")
    url_results = {
        "Rule-Based Baseline": eval_binary(y_url, RuleBasedURLBaseline().predict_proba(url_test[url_feature_cols])[:, 1]),
        "Basic Features + LogReg Baseline": eval_binary(y_url, url_logreg.predict_proba(url_test[basic_url_cols])[:, 1]),
        "Full Pre-Click + Tranco + Calibrated LGBM": eval_binary(y_url, url_lgbm.predict_proba(url_test[url_feature_cols])[:, 1]),
    }

    print("[3/4] Running leakage comparison (naive vs deduplicated SMS split)...")
    leakage_demo = run_leakage_demo()

    print("[4/4] Evaluating on synthetic India-style test set + adversarial slices...")
    india_df = pd.read_csv(INDIA_CSV)
    y_india = india_df["label"].values

    india_rule_scores = RuleBasedSMSBaseline().predict_proba(india_df["text"])[:, 1]
    india_sms_only_scores = sms_lgbm.predict_proba(india_df["text"])[:, 1]
    india_combined_scores = combined_triage_score(
        india_df["text"], sms_lgbm, url_lgbm, tranco_domains, url_feature_cols
    )

    bank_mask = india_df["is_bank_otp"] == 1
    bank_otp_fpr = {
        "Rule-Based Baseline": round(float((india_rule_scores[bank_mask] >= 0.5).mean()), 4),
        "SMS-Only LGBM": round(float((india_sms_only_scores[bank_mask] >= 0.5).mean()), 4),
        "Combined SMS+URL LGBM": round(float((india_combined_scores[bank_mask] >= 0.5).mean()), 4),
    }

    india_results = {
        "Rule-Based Baseline": eval_binary(y_india, india_rule_scores),
        "SMS-Only LGBM (Ablation)": eval_binary(y_india, india_sms_only_scores),
        "Combined SMS+URL LGBM": eval_binary(y_india, india_combined_scores),
        "genuine_bank_otp_fpr_at_05": bank_otp_fpr,
    }

    # Adversarial tests on India scam subset
    scam_df = india_df[india_df["label"] == 1].copy()
    clean_scam_scores = combined_triage_score(scam_df["text"], sms_lgbm, url_lgbm, tranco_domains, url_feature_cols)
    homo_scores = combined_triage_score(
        scam_df["text"].map(perturb_homoglyphs), sms_lgbm, url_lgbm, tranco_domains, url_feature_cols
    )
    space_scores = combined_triage_score(
        scam_df["text"].map(perturb_odd_spacing), sms_lgbm, url_lgbm, tranco_domains, url_feature_cols
    )

    hinglish_mask = scam_df["text"].str.contains(
        r"\b(?:aapka|aapko|aapne|turant|karein|baithe|kamao|badhai|galat)\b", case=False, regex=True
    )
    hinglish_scores = clean_scam_scores[hinglish_mask.values]

    adversarial_results = {
        "clean_india_scams_recall_at_05": round(float((clean_scam_scores >= 0.5).mean()), 4),
        "homoglyph_scams_recall_at_05": round(float((homo_scores >= 0.5).mean()), 4),
        "odd_spacing_scams_recall_at_05": round(float((space_scores >= 0.5).mean()), 4),
        "hinglish_scams_count": int(hinglish_mask.sum()),
        "hinglish_scams_recall_at_05": round(float((hinglish_scores >= 0.5).mean()), 4) if len(hinglish_scores) else 0.0,
    }

    report = {
        "sms_uci_dedup": sms_results,
        "url_phiusiil_preclick": url_results,
        "leakage_demo": leakage_demo,
        "india_synthetic": india_results,
        "adversarial": adversarial_results,
    }

    out_path = MODELS_DIR / "eval_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(report, indent=2))
    print(f"\n[done] Saved evaluation report to {out_path}")


if __name__ == "__main__":
    main()