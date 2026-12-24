import json
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src.baselines import (
    BASIC_URL_COLS,
    build_logreg_sms_baseline,
    build_logreg_url_baseline,
)
from src.features import (
    build_url_feature_matrix,
    load_sms_dataset,
    load_tranco_domains,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"


def load_phiusiil_raw(sample_size: int = 40_000) -> pd.DataFrame:
    csv_path = RAW_DIR / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
    df = pd.read_csv(csv_path, usecols=["URL", "label"])
    df = df.dropna(subset=["URL", "label"]).drop_duplicates(subset=["URL"]).reset_index(drop=True)

    # In PhiUSIIL, label=1 is legitimate and label=0 is phishing -> flip so 1=phishing, 0=benign
    df["is_phishing"] = (df["label"] == 0).astype(int)

    if len(df) > sample_size:
        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["is_phishing"],
            random_state=42,
        )
    return df[["URL", "is_phishing"]].reset_index(drop=True)


def build_lgbm_sms_pipeline() -> Pipeline:
    """Word + character n-grams help catch obfuscated spacing and look-alike characters."""
    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=8000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=12000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    base_clf = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.06,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    calibrated = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
    return Pipeline([("tfidf", vectorizer), ("clf", calibrated)])


def build_lgbm_url_model() -> CalibratedClassifierCV:
    base_clf = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.06,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    return CalibratedClassifierCV(base_clf, method="isotonic", cv=3)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. SMS pipeline (deduplicated before split)
    print("[1/4] Loading and deduplicating UCI SMS dataset...")
    sms_clean, sms_stats = load_sms_dataset(deduplicate=True)
    text_col = "text" if "text" in sms_clean.columns else sms_clean.columns[0]
    label_col = "label" if "label" in sms_clean.columns else sms_clean.columns[1]
    print(f"      SMS stats: {sms_stats}")

    sms_train, sms_test = train_test_split(
        sms_clean,
        test_size=0.2,
        stratify=sms_clean[label_col],
        random_state=42,
    )
    sms_train.to_csv(PROCESSED_DIR / "sms_train.csv", index=False)
    sms_test.to_csv(PROCESSED_DIR / "sms_test.csv", index=False)

    print("[2/4] Training SMS models (LogReg baseline + Calibrated LightGBM)...")
    sms_logreg = build_logreg_sms_baseline()
    sms_logreg.fit(sms_train[text_col], sms_train[label_col])

    sms_lgbm = build_lgbm_sms_pipeline()
    sms_lgbm.fit(sms_train[text_col], sms_train[label_col])

    joblib.dump(sms_logreg, MODELS_DIR / "sms_logreg.joblib")
    joblib.dump(sms_lgbm, MODELS_DIR / "sms_lgbm.joblib")

    # 2. URL pipeline (strictly pre-click features + Tranco check)
    print("[3/4] Loading Tranco top-100k and extracting pre-click URL features...")
    tranco_domains = load_tranco_domains(limit=100_000)
    print(f"      Loaded {len(tranco_domains):,} Tranco domains")

    url_df = load_phiusiil_raw(sample_size=40_000)
    url_feats = build_url_feature_matrix(url_df["URL"], tranco_domains)
    url_feature_cols = list(url_feats.columns)

    # Use matching basic columns for the LogReg baseline
    basic_cols = [c for c in BASIC_URL_COLS if c in url_feature_cols]
    if len(basic_cols) < 3:
        basic_cols = url_feature_cols[:7]

    url_feats["is_phishing"] = url_df["is_phishing"].values
    url_feats["URL"] = url_df["URL"].values

    url_train, url_test = train_test_split(
        url_feats,
        test_size=0.2,
        stratify=url_feats["is_phishing"],
        random_state=42,
    )
    url_train.to_csv(PROCESSED_DIR / "url_train.csv", index=False)
    url_test.to_csv(PROCESSED_DIR / "url_test.csv", index=False)

    print("[4/4] Training URL models (LogReg baseline + Calibrated LightGBM)...")
    url_logreg = build_logreg_url_baseline()
    url_logreg.fit(url_train[basic_cols], url_train["is_phishing"])

    url_lgbm = build_lgbm_url_model()
    url_lgbm.fit(url_train[url_feature_cols], url_train["is_phishing"])

    joblib.dump(url_logreg, MODELS_DIR / "url_logreg.joblib")
    joblib.dump(url_lgbm, MODELS_DIR / "url_lgbm.joblib")
    joblib.dump(tranco_domains, MODELS_DIR / "tranco_top100k.joblib", compress=3)

    meta = {
        "sms_stats": sms_stats,
        "sms_train_rows": int(len(sms_train)),
        "sms_test_rows": int(len(sms_test)),
        "url_train_rows": int(len(url_train)),
        "url_test_rows": int(len(url_test)),
        "tranco_domains_loaded": int(len(tranco_domains)),
        "url_feature_cols": url_feature_cols,
        "basic_url_cols": basic_cols,
    }
    (MODELS_DIR / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[done] Models and metadata saved to models/")


if __name__ == "__main__":
    main()