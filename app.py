import pandas as pd
import streamlit as st

from src.explain import load_artifacts, triage_input

st.set_page_config(
    page_title="ScamShield — SMS, UPI & URL Triage",
    page_icon="🛡️",
    layout="centered",
)

SAMPLES = {
    "KYC Phishing SMS": "Dear Customer, your SBI YONO account will be blocked today. Update PAN KYC immediately at http://sbi-kyc-update.xyz/verify",
    "UPI Refund Scam": "Congratulations! You have received a PhonePe cashback of Rs 4,999. Click http://phonepe-reward-claim.xyz/upi and enter UPI PIN to claim.",
    "Genuine Bank OTP": "HDFC Bank: 482910 is your OTP for transaction of INR 2,499.00 at AMAZON INDIA. Valid for 5 mins. Do NOT share with anyone.",
    "Normal Message": "Hey, are we still meeting at 6 PM near Phoenix Mall?",
}


@st.cache_resource
def get_artifacts():
    return load_artifacts()


artifacts = get_artifacts()
eval_data = artifacts.get("eval_results", {})

st.title("🛡️ ScamShield")
st.caption("Explainable SMS, UPI, and pre-click phishing URL triage with leakage-free evaluation.")

tab_scan, tab_bench, tab_card = st.tabs(["Scan Message / URL", "Benchmarks & Leakage", "Limitations & Model Card"])

with tab_scan:
    st.markdown("**Try a sample or paste any SMS, WhatsApp text, or URL:**")
    cols = st.columns(2)
    for idx, (label, sample_text) in enumerate(SAMPLES.items()):
        if cols[idx % 2].button(label, use_container_width=True):
            st.session_state["input_text"] = sample_text

    user_text = st.text_area(
        "Message or URL to inspect",
        key="input_text",
        height=120,
        placeholder="Paste an SMS, UPI alert, or suspicious link here...",
    )

    if st.button("Analyze Risk", type="primary", use_container_width=True):
        res = triage_input(user_text, artifacts)
        if res.get("empty"):
            st.warning("Please enter a message or URL to analyze.")
        else:
            score_pct = int(round(res["final_prob"] * 100))
            if res["verdict"] == "High Risk":
                st.error(f"**{res['verdict']}** — Estimated Scam Risk: **{score_pct}%**")
            elif res["verdict"] == "Suspicious":
                st.warning(f"**{res['verdict']}** — Estimated Scam Risk: **{score_pct}%**")
            else:
                st.success(f"**{res['verdict']}** — Estimated Scam Risk: **{score_pct}%**")

            m1, m2, m3 = st.columns(3)
            m1.metric("Combined Risk", f"{score_pct}%")
            m2.metric("Text Model", f"{int(round(res['sms_prob'] * 100))}%")
            m3.metric("URL Model", f"{int(round(res['url_prob'] * 100))}%" if res["url_prob"] is not None else "No URL")

            if res["bank_otp_caution"]:
                st.info(
                    "**False-Positive Caution:** This looks like a bank/OTP alert with no clickable link. "
                    "Our UCI-trained text model has a known **47.5% false-positive rate** on genuine Indian bank/OTP alerts. "
                    "Verify the sender ID and never share the OTP."
                )

            st.markdown(f"**Likely Category:** `{res['category']}`")
            st.markdown(f"**Safe Action:** {res['safe_action']}")

            st.markdown("**Highlighted Signals:**")
            st.markdown(
                f"<div style='padding:12px;border:1px solid #ddd;border-radius:8px;line-height:1.6;'>{res['highlighted_html']}</div>",
                unsafe_allow_html=True,
            )

            if res["url_details"]:
                st.markdown("**Pre-Click URL Inspection (no link is fetched or opened):**")
                for u in res["url_details"]:
                    with st.expander(f"{u['url']} — URL Risk: {int(round(u['prob'] * 100))}%", expanded=True):
                        for flag in u["flags"]:
                            st.write(f"- {flag}")

with tab_bench:
    if not eval_data:
        st.info("Run `python -m src.evaluate` to populate benchmark results.")
    else:
        st.subheader("1. Leakage Audit (UCI SMS Deduplication)")
        leak = eval_data["leakage_demo"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Duplicates Removed", leak["duplicates_in_raw"])
        c2.metric("Naive Test Overlap", leak["exact_test_overlap_in_naive_split"])
        c3.metric(
            "Clean vs Naive FPR@95%",
            f"{leak['clean_split_logreg']['fpr_at_95_recall']:.4f}",
            delta=f"{leak['clean_split_logreg']['fpr_at_95_recall'] - leak['naive_split_logreg']['fpr_at_95_recall']:+.4f}",
            delta_color="inverse",
        )
        st.caption("Without deduplication, 119 exact messages leak from train into test, cutting apparent FPR@95% recall in half.")

        st.subheader("2. Model Benchmarks (PR-AUC & FPR @ 95% Recall)")
        st.markdown("**UCI SMS (Deduplicated)**")
        st.dataframe(pd.DataFrame(eval_data["sms_uci_dedup"]).T, use_container_width=True)

        st.markdown("**PhiUSIIL URLs (Strictly Pre-Click Features + Tranco)**")
        st.dataframe(pd.DataFrame(eval_data["url_phiusiil_preclick"]).T, use_container_width=True)

        st.subheader("3. India-Style Distribution Shift & Bank/OTP FPR")
        india_tbl = {k: v for k, v in eval_data["india_synthetic"].items() if k != "genuine_bank_otp_fpr_at_05"}
        st.dataframe(pd.DataFrame(india_tbl).T, use_container_width=True)

        fpr_bank = eval_data["india_synthetic"]["genuine_bank_otp_fpr_at_05"]
        st.warning(
            f"**Genuine Bank/OTP False-Positive Rate (@ 0.50):** "
            f"Combined LGBM = **{fpr_bank['Combined SMS+URL LGBM']*100:.1f}%** | "
            f"Rule Baseline = **{fpr_bank['Rule-Based Baseline']*100:.1f}%**"
        )

        st.subheader("4. Adversarial Stress Tests (India Scam Recall @ 0.50)")
        adv = eval_data["adversarial"]
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Clean Scams", f"{adv['clean_india_scams_recall_at_05']*100:.1f}%")
        a2.metric("Homoglyphs", f"{adv['homoglyph_scams_recall_at_05']*100:.1f}%")
        a3.metric("Odd Spacing", f"{adv['odd_spacing_scams_recall_at_05']*100:.1f}%")
        a4.metric("Hinglish (n=5)", f"{adv['hinglish_scams_recall_at_05']*100:.1f}%")

with tab_card:
    st.subheader("Model Card & Known Limitations")
    st.markdown(
        """
        * **Architecture:** Two-stage CPU pipeline — Calibrated LightGBM on Word+Char TF-IDF (SMS) combined with Calibrated LightGBM on strictly pre-click lexical URL features + Tranco Top-100k domain check.
        * **No Post-Click Leakage:** ScamShield never fetches target web pages, HTML, or DOM metadata. All URL features are computed purely from the URL string before a user clicks.
        * **Known Failure #1 — Genuine Bank/OTP False Positives (47.5% FPR):** The UCI SMS training corpus (2012, UK/Singapore) associates numbers, codes, and currency tokens with spam, causing high false-positive rates on modern Indian bank/UPI alerts without links.
        * **Known Failure #2 — Homoglyph & Obfuscation Drop:** Replacing ASCII letters with Cyrillic/leet look-alikes drops recall on India scams from **88.3% to 80.0%**.
        * **Known Failure #3 — Synthetic India Benchmark:** The 120-message India test set is synthetic (no real user data) and cannot capture every emerging social-engineering script.
        * **Privacy:** All inference runs locally/in-memory; no pasted messages are stored or logged.
        """
    )