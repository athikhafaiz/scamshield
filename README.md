# ScamShield

**Live Demo:** https://scamshield-fpjqxrtqlbo2ivytfdworm.streamlit.app/

ScamShield is a lightweight, CPU-only web app for triaging suspicious SMS, WhatsApp messages, UPI alerts, and links. You paste a message or URL, and it gives you a risk score, highlights the phrases or URL red flags driving that score, and tells you what to do next—without ever opening or fetching the link.

I built this with a focus on honest evaluation. Most scam and phishing demos look great on paper because of data leakage or unrealistic features, then fall apart on real-world Indian messages.

---

## Avoiding the usual traps

1. **Deduplicating SMS before splitting:** The UCI SMS Spam Collection has **415 duplicate messages**. If you do a standard random train/test split, **119 exact messages** end up in both train and test. That cuts the apparent false-positive rate (at 95% recall) in half (`0.0114` vs. `0.0232`). Here, all normalized text is deduplicated before splitting.
2. **Pre-click URL features only:** Many phishing datasets include HTML/DOM features that you can only get *after* visiting a malicious page. ScamShield only looks at the URL string itself (`tldextract` parsing, character entropy, suspicious TLDs, raw IP hosts, shorteners, brand names in paths) plus an offline check against the **Tranco Top-100k** domain list.
3. **Testing on India-style messages:** Since UCI SMS is from 2012 (mostly UK/Singapore), I put together a **120-message synthetic India-style test set** (`data/india_test_set.csv`). It covers 6 common scam patterns (KYC, UPI/Refund, Job, Lottery, Parcel/Bill, Loan/Impersonation) plus 40 genuine Indian bank/UPI/OTP alerts and 20 everyday texts.

---

## Evaluation results

### 1. Leakage check (UCI SMS — Logistic Regression baseline)
| Split | Duplicates removed | Train/Test overlap | PR-AUC | FPR @ 95% Recall |
| :--- | :---: | :---: | :---: | :---: |
| Naive random split | 0 | 119 | 0.9784 | 0.0114 |
| **Deduplicated split (clean)** | **415** | **0** | **0.9728** | **0.0232** |

### 2. UCI SMS (deduplicated test set)
| Model | PR-AUC | FPR @ 95% Recall | Recall @ 0.50 | FPR @ 0.50 |
| :--- | :---: | :---: | :---: | :---: |
| Rule-based baseline | 0.5529 | 1.0000 | 0.1875 | 0.0000 |
| Word TF-IDF + LogReg | 0.9700 | 0.0221 | 0.9297 | 0.0188 |
| **Word+Char TF-IDF + Calibrated LGBM** | **0.9906** | **0.0022** | **0.9375** | **0.0022** |

### 3. PhiUSIIL URLs (pre-click features + Tranco Top-100k)
| Model | PR-AUC | FPR @ 95% Recall | Recall @ 0.50 | FPR @ 0.50 |
| :--- | :---: | :---: | :---: | :---: |
| Rule-based baseline | 0.5681 | 1.0000 | 0.0143 | 0.0000 |
| Basic lexical + LogReg | 0.9873 | 0.0190 | 0.6915 | 0.0100 |
| **Full pre-click + Tranco + Calibrated LGBM** | **0.9984** | **0.0000** | **0.9930** | **0.0000** |

### 4. India-style distribution shift (120 synthetic messages)
| Model | PR-AUC | FPR @ 95% Recall | Recall @ 0.50 | Bank/OTP FPR @ 0.50 |
| :--- | :---: | :---: | :---: | :---: |
| Rule-based baseline | 0.9603 | 0.2500 | 0.6500 | 0.0250 (2.5%) |
| SMS-only LGBM (ablation) | 0.6196 | 0.6667 | 0.4333 | 0.4750 (47.5%) |
| **Combined SMS + URL LGBM** | **0.8999** | **0.5000** | **0.8833** | **0.4750 (47.5%)** |

Adding the pre-click URL model to the SMS classifier makes a huge difference on Indian scams: PR-AUC jumps from **0.6196 to 0.8999** and recall more than doubles (**43.3% to 88.3%**).

### 5. Adversarial stress tests (India scam recall @ 0.50)
| Test slice | Recall @ 0.50 |
| :--- | :---: |
| Clean India scams | 88.3% |
| Look-alike characters (homoglyphs) | 80.0% (-8.3%) |
| Spaced-out keywords (`K Y C`, `U P I`) | 86.7% (-1.6%) |
| Hinglish scams (n=5) | 100.0% |

---

## What failed

* **Genuine Indian bank & OTP alerts get over-flagged (47.5% FPR):** Because the UCI SMS dataset is from 2012, the text model learned that numbers, short codes, and currency amounts usually mean spam. That causes it to flag almost half of normal Indian bank debit/OTP messages. For now, the app shows a clear **Bank/OTP False-Positive Caution** whenever a linkless transaction alert gets flagged. Fixing this properly would require training on labeled Indian transactional SMS.
* **Homoglyphs drop recall by 8.3%:** Swapping normal letters for Cyrillic or leet look-alikes drops recall on India scams from **88.3% to 80.0%**. Adding Unicode confusable normalization before vectorizing text would be the first thing I'd add next.
* **Synthetic test set limits:** The 120 India-style messages are synthetic (no real user data). They cover common patterns, but they won't catch every new social-engineering script—especially linkless scams like "digital arrest" calls.

---

## Run it locally

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python scripts/download_data.py
python scripts/build_india_testset.py
python -m src.train
python -m src.evaluate
pytest -q
streamlit run app.py


AI-use disclosure
I used Gemini as a coding partner to scaffold scripts, draft the synthetic India-style test messages, troubleshoot local Windows/pandas/pytest issues, and tighten up the docs. I ran the full training, evaluation, and test pipeline locally and verified all reported metrics, leakage checks, and failure modes directly from the outputs.