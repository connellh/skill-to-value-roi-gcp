# Skill-to-Value Predictive Engine & Real-Time ROI Platform (GCP)

A production-style Google Cloud ML and Generative AI platform built as an engineering showcase for **higher-education career ROI prediction**, featuring reproducible Vertex AI MLOps, IAM-locked scale-to-zero Cloud Run serving, FERPA-aligned zero-PII audit logging, and a **zero-tolerance verified Gemini explanation layer** that cannot fabricate numbers.

> **Architecture & Security Design:** Read the 2-page Technical Specification in [`docs/TECHNICAL_SPEC.md`](docs/TECHNICAL_SPEC.md).

---

## Key Engineering Highlights

| Capability | Implementation in This Repository | Verified Proof |
| :--- | :--- | :--- |
| **Zero-Leakage Data Governance** | BigQuery ingestion with fail-fast 14-column schema contract, full DLQ quarantine table, parent-institution (`OPEID6`) SHA-256 80/20 split, human-reviewed CIP4 crosswalk (`data/cip_crosswalk.json`), and `$0`-debt preservation | `3,523` TRAIN / `853` EVAL institutions, **`0` overlapping `OPEID6`**, `100%` row reconciliation |
| **Reproducible Vertex AI MLOps** | 3-step KFP v2 pipeline (`pipeline/roi_training_pipeline.py`): leak-free `TargetEncoder` + Log-Target `XGBRegressor`, Vertex AI Experiments tracking, 2-stage Champion/Challenger gate, Model Registry versioning | Versioned artifact in Vertex AI Model Registry; `$0.00` idle serving cost |
| **Zero-Tolerance AI Guardrail** | Pre-formatted closed numeric allowlist, policy-as-config (`api/config/explanation_policy.json`, `en`/`es`), Gemini 3.5 Flash-Lite on US Vertex AI endpoint, bounded 1-retry self-correction, anomaly fail-closed fallback | Automated `pytest` suite + GitHub Actions CI blocking formatting, rounding, shorthand, and word-number bypasses |
| **Security & FERPA Oversight** | Cloud Run `--no-allow-unauthenticated` (edge IAM), least-privilege SAs (`sa-prediction-api` has zero BigQuery access), zero-PII structured Cloud Logging (`prediction_audit`) | Unauthenticated requests blocked with **HTTP 403**; ~615 ms authenticated end-to-end latency |
| **Strict Cost Engineering** | Scale-to-zero Cloud Run (`min=0`, `max=1`), in-process Registry artifact loading, gross-spend GCP budget alerts, automated `scripts/teardown_gcp.sh` | Built & verified end-to-end for **< $0.20 out-of-pocket** (`$0.00/mo` idle) |

## Live Platform Screenshots

### 1. Verified Gemini Explanation & Authorized Numeric Allowlist
![Verified ROI Prediction](docs/assets/dashboard-verified.png)

### 2. Statistical Anomaly Detection & Fail-Closed Deterministic Fallback
![Anomaly Fail-Closed Fallback](docs/assets/dashboard-fallback.png)

### 3. Zero-PII Structured Cloud Logging Audit Trail
![Cloud Logging Audit Trail](docs/assets/cloud-logging-audit.png)

---

## Architecture Overview

    College Scorecard + Synthetic Partner Feeds
       |
       v
    data/ingest_scorecard.py --> BigQuery (clean, quarantine, benchmarks, synthetic demo)
       |                         + GCS (anomaly_bounds.json, cip_crosswalk.json, benchmarks)
       v
    Vertex AI Pipeline (KFP v2) --> Vertex AI Experiments + Model Registry (XGBoost v1+)
       |
       v (Cold-start GCS load -- $0 idle)
    Cloud Run FastAPI (IAM-Locked) --> shared/anomaly.py --> Gemini 3.5 Flash-Lite (US)
       |                                                          |
       |                                                Zero-Tolerance Verifier
       |                                               (1 Bounded Retry / Fallback)
       v
    Local Streamlit ROI Dashboard  +  GCP Cloud Logging (Zero-PII Audit Trail)

---

## Repository Structure

    ├── api/
    │   ├── config/explanation_policy.json  # Single source of truth: rules, retries, en/es templates
    │   ├── guardrail.py                    # Pre-formatter, zero-tolerance verifier, fallback renderer
    │   ├── llm_explainer.py                # Dynamic policy prompts + bounded self-correction loop
    │   ├── main.py                         # FastAPI service (CIP2/CIP4, locale, structured audit logs)
    │   └── model_loader.py                 # Vertex AI Model Registry -> GCS -> in-process bundle
    ├── shared/
    │   └── anomaly.py                      # Shared Log-MAD statistical anomaly engine (ETL + API)
    ├── data/
    │   ├── cip_crosswalk.json              # Versioned, human-reviewed NCES CIP4 governance map
    │   └── ingest_scorecard.py             # Strict schema ingestion, quarantine & OPEID6 split
    ├── pipeline/
    │   └── roi_training_pipeline.py        # KFP v2 Vertex AI Pipeline + 2-Stage Champion Gate
    ├── demo/
    │   └── app.py                          # Local Streamlit ROI Dashboard + live Cloud Logging tab
    ├── scripts/                            # Reproducible gcloud setup, teardown & audit scripts
    ├── tests/test_guardrail.py             # Comprehensive pytest unit suite (CI-enforced)
    ├── docs/TECHNICAL_SPEC.md              # 2-page executive Technical Specification
    └── .github/workflows/ci.yml            # GitHub Actions CI (pytest + ruff)

---

## Quickstart & Verification

Copy `.env.example` to `.env`, populate your GCP project details, and run:

    # 1. Run guardrail, multi-locale, self-correction & anomaly unit tests locally ($0)
    pytest -v tests/test_guardrail.py

    # 2. Launch the local Streamlit ROI Dashboard (authenticates via GCP OIDC Identity Token)
    streamlit run demo/app.py

    # 3. Inspect live structured audit logs in GCP Cloud Logging
    python scripts/verify_audit_logs.py

### Interactive Demo Scenarios Included in the Dashboard

1. **Clean Baseline (`BS Computer Science`, EN):** Verified Gemini explanation on Attempt 1.
2. **Valid `$0` Debt Cohort (`BS Registered Nursing`, GI Bill / Employer Tuition):** Explicitly preserved (`0.0%` debt-to-earnings ratio, zero false anomaly flags).
3. **Human-Reviewed CIP4 Crosswalk (`4301` -> `4304`):** Demonstrates audited NCES CIP-2010 to CIP-2020 remapping.
4. **Multi-Locale Broad Field (`CIP2 = 11`, ES):** Broad-field fallback with Spanish locale policy and Spanish number-word verification.
5. **Statistical Anomaly Fail-Closed (`$295k` debt, `n=9`):** Shared Log-MAD engine bypasses Gemini and returns the audited deterministic caveat template.

---

## Teardown & Cost Safety

    ./scripts/teardown_gcp.sh                 # Deletes Cloud Run, Artifact Registry, BigQuery, GCS ($0 idle)
    ./scripts/teardown_gcp.sh --nuke-project  # Permanently deletes the entire GCP project
