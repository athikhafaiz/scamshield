import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import extract_urls_from_text as extract_urls

SMS_SCAM_KEYWORDS = [
    "kyc", "blocked", "suspended", "verify", "urgent", "expire", "expires",
    "otp", "upi pin", "cvv", "atm pin", "cashback", "refund", "claim",
    "winner", "won", "lottery", "prize", "lucky draw", "free", "reward",
    "click", "link", "account", "pan", "aadhaar", "disconnect", "unpaid",
    "part-time", "work from home", "earn rs", "daily payout", "anydesk",
    "quicksupport", "gift card", "collect request", "scan this qr",
]

BASIC_URL_COLS = [
    "url_len",
    "host_len",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "is_https",
    "suspicious_tld",
]


class RuleBasedSMSBaseline:
    """Simple keyword + link presence heuristic for SMS/WhatsApp triage."""

    def predict_proba(self, texts) -> np.ndarray:
        scores = []
        for text in texts:
            low = str(text).lower()
            hits = sum(1 for kw in SMS_SCAM_KEYWORDS if kw in low)
            has_url = int(len(extract_urls(low)) > 0)
            has_money = int(bool(re.search(r"(?:rs\.?|inr|₹|\$|£)\s?\d", low)))

            # Map raw rule points into [0, 1]
            raw_points = hits * 0.22 + has_url * 0.25 + has_money * 0.12
            prob = min(0.99, raw_points)
            scores.append([1.0 - prob, prob])
        return np.asarray(scores, dtype=float)


class RuleBasedURLBaseline:
    """Simple pre-click red-flag scorer using extracted URL features."""

    def predict_proba(self, feat_df: pd.DataFrame) -> np.ndarray:
        scores = []
        for _, row in feat_df.iterrows():
            pts = 0.0
            pts += 0.35 * row.get("has_ip_host", 0)
            pts += 0.30 * row.get("has_at_symbol", 0)
            pts += 0.25 * row.get("suspicious_tld", 0)
            pts += 0.20 * row.get("is_shortener", 0)
            pts += 0.25 * (row.get("brand_in_sub_or_path", 0) and not row.get("in_tranco", 0))
            pts += 0.15 * (not row.get("is_https", 1))
            pts += 0.15 * (row.get("subdomain_depth", 0) >= 2)
            pts += 0.15 * (row.get("url_len", 0) > 75)
            pts += 0.15 * (not row.get("in_tranco", 0))

            prob = min(0.99, pts)
            scores.append([1.0 - prob, prob])
        return np.asarray(scores, dtype=float)


def build_logreg_sms_baseline() -> Pipeline:
    """Word-only TF-IDF + Logistic Regression baseline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 1),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_logreg_url_baseline() -> Pipeline:
    """Scaled Logistic Regression on basic pre-click URL counts."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
