import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import tldextract

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"

# Use bundled suffix list so it works offline and loads fast on free hosting
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+|"
    r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|in|co\.in|org|net|xyz|top|tk|ml|ga|cf|gq|info|biz|online|site|club|live|shop|link|click|me|io|ly|gl)(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)

SUSPICIOUS_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "pw", "cc", "buzz",
    "click", "link", "site", "online", "club", "work", "vip", "shop",
    "live", "info", "icu", "monster", "rest", "loan", "win",
}

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "rb.gy", "cutt.ly", "shorturl.at", "rebrand.ly", "tiny.cc",
}

BRAND_KEYWORDS = {
    "sbi", "hdfc", "icici", "axis", "kotak", "pnb", "paytm", "phonepe",
    "gpay", "bhim", "upi", "npci", "rbi", "uidai", "aadhaar", "pan",
    "kyc", "epfo", "irctc", "indiapost", "bluedart", "dtdc", "amazon",
    "flipkart", "whatsapp", "google", "apple", "paypal", "netflix",
}

IP_HOST_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for duplicate detection."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def load_sms_dataset(deduplicate: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load UCI SMS Spam Collection and optionally deduplicate before splitting."""
    sms_path = RAW_DIR / "sms" / "SMSSpamCollection"
    df = pd.read_csv(
        sms_path,
        sep="\t",
        header=None,
        names=["raw_label", "text"],
        encoding="utf-8",
        on_bad_lines="skip",
    )
    df["label"] = (df["raw_label"].str.strip().str.lower() == "spam").astype(int)
    df["norm_text"] = df["text"].apply(normalize_text)

    total_rows = len(df)
    dup_count = int(df.duplicated(subset=["norm_text"]).sum())

    if deduplicate:
        df = df.drop_duplicates(subset=["norm_text"], keep="first").reset_index(drop=True)

    stats = {
        "total_rows": total_rows,
        "duplicates_found": dup_count,
        "rows_after": len(df),
        "spam_rate": round(float(df["label"].mean()), 4),
    }
    return df[["text", "label"]], stats


def load_tranco_domains(limit: int = 100_000) -> set[str]:
    """Load top benign root domains from Tranco."""
    tranco_path = RAW_DIR / "tranco" / "top-1m.csv"
    if not tranco_path.exists():
        return set()
    df = pd.read_csv(tranco_path, header=None, names=["rank", "domain"], nrows=limit)
    return set(df["domain"].astype(str).str.strip().str.lower())


def load_url_dataset(
    tranco_domains: set[str] | None = None,
    tranco_sample_size: int = 15_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Load PhiUSIIL URLs (keeping ONLY the URL string and label, dropping all
    post-click HTML/JS/page-content columns) and augment benign URLs with Tranco.
    """
    phi_path = RAW_DIR / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv"
    df = pd.read_csv(phi_path, usecols=["URL", "label"])
    # PhiUSIIL convention: 0 = phishing, 1 = legitimate -> invert to 1 = scam/phishing
    df["is_scam"] = (df["label"] == 0).astype(int)
    df = df.rename(columns={"URL": "url"})[["url", "is_scam"]]

    raw_count = len(df)
    df["norm_url"] = df["url"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates(subset=["norm_url"]).drop(columns=["norm_url"])

    if tranco_domains:
        rng = np.random.default_rng(random_state)
        domain_list = sorted(tranco_domains)
        sample_n = min(tranco_sample_size, len(domain_list))
        sampled = rng.choice(domain_list, size=sample_n, replace=False)
        tranco_df = pd.DataFrame({
            "url": [f"https://{d}" for d in sampled],
            "is_scam": 0,
        })
        df = pd.concat([df, tranco_df], ignore_index=True)
        df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

    stats = {
        "phiusiil_raw_rows": raw_count,
        "rows_after_dedup_and_tranco": len(df),
        "phishing_rate": round(float(df["is_scam"].mean()), 4),
    }
    return df, stats


def extract_urls_from_text(text: str) -> list[str]:
    """Find URLs inside an SMS or WhatsApp message."""
    if not isinstance(text, str):
        return []
    matches = URL_PATTERN.findall(text)
    cleaned = [m.rstrip(".,;:!?)]}\"'") for m in matches]
    return list(dict.fromkeys(cleaned))


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_url_features(url: str, tranco_domains: set[str] | None = None) -> dict:
    """
    Extract strictly pre-click lexical features from a URL.
    No network calls, no HTML/DOM/page-content features.
    """
    raw = str(url).strip()
    normalized = raw if re.match(r"^[a-zA-Z]+://", raw) else f"http://{raw}"
    parsed = urlparse(normalized)
    ext = _TLD_EXTRACTOR(normalized)

    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    root_domain = f"{ext.domain}.{ext.suffix}".lower() if ext.domain and ext.suffix else host
    subdomain = (ext.subdomain or "").lower()
    tld = (ext.suffix or "").lower().split(".")[-1] if ext.suffix else ""

    url_len = len(raw)
    host_len = len(host)
    digit_count = sum(ch.isdigit() for ch in raw)
    special_count = sum(ch in "-_@?=&#%" for ch in raw)

    # Check if a known brand appears in subdomain or path, NOT as the registered domain
    brand_in_subdomain = int(any(b in subdomain for b in BRAND_KEYWORDS) and ext.domain.lower() not in BRAND_KEYWORDS)
    brand_in_path = int(any(b in path.lower() for b in BRAND_KEYWORDS) and ext.domain.lower() not in BRAND_KEYWORDS)

    in_tranco = int(root_domain in tranco_domains) if tranco_domains else 0

    return {
        "url_len": url_len,
        "host_len": host_len,
        "path_len": len(path),
        "query_len": len(query),
        "dot_count": raw.count("."),
        "hyphen_count": raw.count("-"),
        "slash_count": path.count("/"),
        "digit_count": digit_count,
        "digit_ratio": digit_count / max(url_len, 1),
        "special_char_count": special_count,
        "has_at_symbol": int("@" in raw),
        "has_https": int(raw.lower().startswith("https://")),
        "has_ip_host": int(bool(IP_HOST_PATTERN.match(host))),
        "subdomain_depth": len([p for p in subdomain.split(".") if p]) if subdomain else 0,
        "is_suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "is_shortener": int(root_domain in SHORTENER_DOMAINS),
        "brand_in_subdomain": brand_in_subdomain,
        "brand_in_path": brand_in_path,
        "url_entropy": _shannon_entropy(raw),
        "host_entropy": _shannon_entropy(host),
        "in_tranco_top": in_tranco,
    }


def build_url_feature_matrix(urls: pd.Series, tranco_domains: set[str] | None = None) -> pd.DataFrame:
    """Vectorized wrapper to convert a Series of URLs into a feature DataFrame."""
    rows = [extract_url_features(u, tranco_domains=tranco_domains) for u in urls]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sms_df, sms_stats = load_sms_dataset(deduplicate=True)
    print("SMS stats:", sms_stats)

    tranco = load_tranco_domains(limit=100_000)
    print(f"Loaded {len(tranco):,} Tranco top domains")

    url_df, url_stats = load_url_dataset(tranco_domains=tranco)
    print("URL stats:", url_stats)
    print("\nSample phishing URLs (is_scam=1):")
    print(url_df[url_df["is_scam"] == 1]["url"].head(3).tolist())
    print("\nSample benign URLs (is_scam=0):")
    print(url_df[url_df["is_scam"] == 0]["url"].head(3).tolist())