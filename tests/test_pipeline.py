import pandas as pd

from src.baselines import RuleBasedSMSBaseline
from src.features import (
    build_url_feature_matrix,
    extract_url_features,
    extract_urls_from_text,
)


def test_extract_urls_from_text():
    msg = "Update KYC at http://sbi-kyc.xyz/login or visit https://www.sbi.co.in"
    urls = extract_urls_from_text(msg)
    assert len(urls) == 2
    assert "http://sbi-kyc.xyz/login" in urls


def test_preclick_url_features_shape():
    urls = pd.Series(["http://192.168.1.1/login", "https://www.google.com"])
    df = build_url_feature_matrix(urls, tranco_domains={"google.com"})
    assert len(df) == 2
    assert not df.isna().any().any()


def test_extract_url_features_handles_weird_input():
    feats = extract_url_features("not-a-valid-url", tranco_domains=set())
    assert isinstance(feats, dict)
    assert len(feats) > 5


def test_rule_baseline_scores_scam_higher_than_benign():
    model = RuleBasedSMSBaseline()
    probs = model.predict_proba(
        [
            "URGENT: Your SBI KYC expired today! Click http://sbi-kyc.xyz to avoid block.",
            "Hey, let's grab coffee at 5 PM.",
        ]
    )[:, 1]
    assert probs[0] > probs[1]