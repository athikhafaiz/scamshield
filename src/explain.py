import html
import json
import re
from pathlib import Path

import joblib
import pandas as pd

from src.features import (
    build_url_feature_matrix,
    extract_url_features,
    extract_urls_from_text,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

CATEGORY_RULES = {
    "KYC / Bank Account": [
        "kyc", "pan", "aadhaar", "blocked", "suspended", "freeze", "deactivate",
        "yono", "netbanking", "debit card", "epfo", "uan", "rbi",
    ],
    "UPI / Refund / Cashback": [
        "upi", "upi pin", "phonepe", "gpay", "paytm", "bhim", "cashback",
        "refund", "collect request", "qr code", "scratch card", "anydesk",
    ],
    "Job / Part-Time Task": [
        "work from home", "part-time", "daily payout", "youtube", "telegram",
        "registration fee", "typing job", "prepaid task", "shortlisted", "hr dept",
    ],
    "Lottery / Prize / Reward": [
        "lottery", "lucky draw", "kbc", "winner", "won", "prize", "reward points",
        "bumper", "voucher", "free 1 year", "iphone",
    ],
    "Parcel / Bill / Challan": [
        "parcel", "package", "courier", "india post", "bluedart", "fedex",
        "customs", "challan", "electricity", "tangedco", "bescom", "fastag", "lpg",
    ],
    "Loan / Impersonation / Crypto": [
        "instant loan", "cibil", "digital arrest", "gift card", "seed phrase",
        "airdrop", "trai", "5g sim", "stock tips",
    ],
}

SAFE_ACTIONS = {
    "KYC / Bank Account": "Never update KYC through SMS links. Open your bank's official app directly or call the number on the back of your debit card.",
    "UPI / Refund / Cashback": "You NEVER need to enter your UPI PIN or scan a QR code to receive money. Decline any unexpected collect request.",
    "Job / Part-Time Task": "Legitimate employers never ask for registration fees, security deposits, or prepaid tasks via WhatsApp/Telegram.",
    "Lottery / Prize / Reward": "You cannot win a lottery you never entered. Do not pay 'shipping' or 'processing' fees to claim prizes.",
    "Parcel / Bill / Challan": "Check parcel status or bills only on the official courier/utility website or app—never pay Rs 10–25 redelivery fees via SMS links.",
    "Loan / Impersonation / Crypto": "Verify urgent family/boss requests by calling their saved number. Police and TRAI never conduct 'digital arrests' over video calls.",
    "General / Unknown": "Do not click links, share OTPs, or install remote-access apps (AnyDesk/QuickSupport) from unverified messages.",
}

TRIGGER_PHRASES = sorted(
    {kw for kws in CATEGORY_RULES.values() for kw in kws}
    | {"urgent", "immediately", "expires", "expire", "click", "verify", "otp", "cvv", "atm pin"},
    key=len,
    reverse=True,
)


def load_artifacts() -> dict:
    meta = json.loads((MODELS_DIR / "train_meta.json").read_text(encoding="utf-8"))
    eval_path = MODELS_DIR / "eval_results.json"
    eval_results = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    return {
        "sms_model": joblib.load(MODELS_DIR / "sms_lgbm.joblib"),
        "url_model": joblib.load(MODELS_DIR / "url_lgbm.joblib"),
        "tranco": joblib.load(MODELS_DIR / "tranco_top100k.joblib"),
        "url_feature_cols": meta["url_feature_cols"],
        "eval_results": eval_results,
    }


def detect_category(text: str) -> str:
    low = text.lower()
    best_cat, best_hits = "General / Unknown", 0
    for cat, kws in CATEGORY_RULES.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_cat, best_hits = cat, hits
    return best_cat


def highlight_triggers(text: str) -> tuple[str, list[str]]:
    escaped = html.escape(text)
    found = []
    for phrase in TRIGGER_PHRASES:
        pattern = re.compile(rf"(?i)\b({re.escape(phrase)})\b")
        if pattern.search(text):
            found.append(phrase)
            escaped = pattern.sub(
                r"<mark style='background:#ffe0b2;color:#b71c1c;padding:1px 4px;border-radius:3px;'>\1</mark>",
                escaped,
            )
    return escaped, found[:8]


def explain_url_flags(url: str, tranco_domains: set[str]) -> list[str]:
    f = extract_url_features(url, tranco_domains)
    flags = []
    if f.get("has_ip_host", 0):
        flags.append("Uses a raw IP address instead of a domain name")
    if f.get("suspicious_tld", 0):
        flags.append("Uses a high-abuse top-level domain (.xyz, .top, .click, .site, .vip, etc.)")
    if f.get("is_shortener", 0):
        flags.append("Uses a URL shortener that hides the true destination")
    if f.get("has_at_symbol", 0):
        flags.append("Contains '@' symbol used to disguise the real host")
    if f.get("brand_in_sub_or_path", 0) and not f.get("in_tranco", 0):
        flags.append("Mentions a trusted brand name on an unverified domain")
    if not f.get("is_https", 1):
        flags.append("Not using HTTPS encryption")
    if not f.get("in_tranco", 0):
        flags.append("Domain is not in the Tranco Top-100k trusted list")
    if f.get("subdomain_depth", 0) >= 2:
        flags.append("Unusually deep subdomain structure")
    return flags or ["No major pre-click lexical red flags detected"]


def looks_like_bank_otp(text: str) -> bool:
    low = text.lower()
    has_otp_or_txn = any(k in low for k in ["otp", "debited", "credited", "a/c", "avl bal", "upi ref"])
    has_url = len(extract_urls_from_text(text)) > 0
    return has_otp_or_txn and not has_url


def triage_input(raw_text: str, artifacts: dict) -> dict:
    text = (raw_text or "").strip()
    if not text:
        return {"empty": True}

    sms_prob = float(artifacts["sms_model"].predict_proba([text])[:, 1][0])
    urls = extract_urls_from_text(text)

    url_details = []
    max_url_prob = 0.0
    if urls:
        u_df = build_url_feature_matrix(pd.Series(urls), artifacts["tranco"])[artifacts["url_feature_cols"]]
        u_probs = artifacts["url_model"].predict_proba(u_df)[:, 1]
        for u, p in zip(urls, u_probs):
            p_float = float(p)
            max_url_prob = max(max_url_prob, p_float)
            url_details.append(
                {
                    "url": u,
                    "prob": round(p_float, 4),
                    "flags": explain_url_flags(u, artifacts["tranco"]),
                }
            )

    final_prob = max(sms_prob, max_url_prob)
    if final_prob >= 0.70:
        verdict = "High Risk"
    elif final_prob >= 0.40:
        verdict = "Suspicious"
    else:
        verdict = "Low Risk"

    category = detect_category(text)
    highlighted_html, triggers = highlight_triggers(text)

    return {
        "empty": False,
        "verdict": verdict,
        "final_prob": round(final_prob, 4),
        "sms_prob": round(sms_prob, 4),
        "url_prob": round(max_url_prob, 4) if urls else None,
        "category": category,
        "safe_action": SAFE_ACTIONS[category],
        "highlighted_html": highlighted_html,
        "triggers": triggers,
        "url_details": url_details,
        "bank_otp_caution": looks_like_bank_otp(text) and final_prob >= 0.40,
    }