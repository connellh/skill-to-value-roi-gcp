# Technical Specification: Skill-to-Value Predictive Engine & Real-Time ROI Service

**Author:** Connell Hecht 
**Target Stack:** Google Cloud Platform (BigQuery, Vertex AI Pipelines/Experiments/Model Registry, Cloud Run, Gemini on Vertex AI, Cloud Logging, IAM)  
**Status:** Prototype Implementation Complete (Cross-Institution Demo Architecture)

---

## 1. Executive Summary & System Architecture

This document specifies the cloud infrastructure, ML lifecycle, security controls, and zero-hallucination AI explanation architecture for a **Skill-to-Value Predictive Engine and Real-Time ROI Dashboard**. The prototype demonstrates end-to-end readiness for cross-institution testing using public U.S. Department of Education College Scorecard outcomes and zero-PII synthetic partner feeds, while maintaining a strict **scale-to-zero cost posture (<= $1/week)** and a clean migration path to production scale.

                           +----------------------------------------------------------+
                           |          OFFLINE DATA & ML LIFECYCLE (GCP)               |
                           |                                                          |
      College Scorecard -->| data/ingest_scorecard.py  (Schema Contract + CIP4 Map)   |
      & Partner Feeds      |   |--> BigQuery: scorecard_programs_clean (TRAIN/EVAL)   |
                           |   |--> BigQuery: scorecard_quarantine (Full DLQ Audit)   |
                           |   |--> BigQuery: program_benchmarks (TRAIN-Only Refs)    |
                           |   +--> GCS: anomaly_bounds.json, cip_crosswalk.json,     |
                           |             program_benchmarks.json                      |
                           |                         |                                |
                           |                         v                                |
                           | Vertex AI Pipeline (KFP v2, SA: sa-ml-pipeline)          |
                           |   1. Extract & Re-Verify Zero OPEID6 Split Overlap       |
                           |   2. Train Log-Target XGBoost + TargetEncoder Pipeline   |
                           |   3. 2-Stage Gate (Floor + Champion vs. Challenger)      |
                           |                         |                                |
                           |                         v                                |
                           | Vertex AI Experiments  &  Vertex AI Model Registry (vN)  |
                           +-------------------------+--------------------------------+
                                                     | Cold-start GCS load ($0 idle)
                                                     v
    +----------------------+    OIDC IAM Token     +------------------------------------------+
    | Dashboard / Future   | --------------------> | Cloud Run: roi-prediction-api            |
    | Web BFF & Chat Agent |  (Edge-enforced IAM;  | (SA: sa-prediction-api, No BQ Access)    |
    | (Handles Student SSO |   403 if unauth)      |  1. Validate CIP2/CIP4 & Crosswalk       |
    |  & Session State)    | <-------------------- |  2. In-Process XGBoost Inference         |
    +----------------------+   Verified JSON       |  3. Shared Log-MAD Anomaly Engine        |
                                                   |  4. Pre-Format Closed Numeric Allowlist  |
                                                   |  5. Gemini 3.5 Flash-Lite (US Endpoint)  |
                                                   |     + Zero-Tolerance Verifier & 1 Retry  |
                                                   |     + Localized Deterministic Fallback   |
                                                   +------------------+-----------------------+
                                                                      | Structured JSON
                                                                      v
                                                            GCP Cloud Logging
                                                       (Zero-PII prediction_audit)

---

## 2. Data Governance, Lineage & Zero-Leakage Engineering

1. **Fail-Fast Schema Contract:** Ingestion strictly validates the 14 canonical College Scorecard Field of Study columns (`OPEID6`, `UNITID`, `CIPCODE`, `CREDLEV`, `DISTANCE`, `IPEDSCOUNT1`, `IPEDSCOUNT2`, `DEBT_ALL_STGP_EVAL_MDN`, `EARN_MDN_4YR`, and institutional metadata) and raises `SchemaContractError` on upstream drift rather than silently substituting semantically different metrics.
2. **Full Quarantine Accounting (Dead-Letter Pattern):** Every rejected record routes to `scorecard_quarantine` categorized as either `PRIVACY_SUPPRESSED_TARGET` (162,857 federal rows) or `HARD_DATA_QUALITY_ERROR` (5,106 rows plus malformed synthetic partner records), enforcing the reconciliation invariant `raw_rows == valid_pre_agg + quarantined`.
3. **True Federal Outcome Grain (`OPEID6`):** Because federal Scorecard earnings and debt are calculated at the 6-digit parent institution level (`OPEID6`) and repeated across branch campuses (`UNITID`), valid rows are aggregated to `(opeid6, cip_code_4digit, credential_level)`. Campus completions (`IPEDSCOUNT1 + IPEDSCOUNT2`) are summed across branches and `campus_count` is preserved as an explicit structural feature.
4. **Deterministic, Append-Safe 80/20 Split:** Each institution is assigned via `SHA-256(salt + opeid6) % 100 < 80`, yielding **3,523 TRAIN institutions (39,898 programs)** and **853 EVAL institutions (9,895 programs)** with **0 overlapping `OPEID6` entities**. Onboarding new partner institutions never reshuffles historical splits.
5. **Leak-Free Statistics & $0 Debt Preservation:** Debt imputation medians, per-credential Log-Scale Modified Z-Score (Median + MAD, `|M| > 3.5`) anomaly bounds (`anomaly_bounds.json`), and national reference quartiles (`program_benchmarks`) are fit strictly on `TRAIN`. Valid `$0` debt cohorts (GI Bill, employer tuition, scholarships) are explicitly preserved and exempt from low-tail anomaly flags.
6. **Human-Reviewed CIP4 Crosswalk:** Legacy partner codes (e.g., CIP-2010 `4301` -> CIP-2020 `4304`) are mapped via versioned governance artifact `data/cip_crosswalk.json` with reviewer metadata and row-level lineage flags. Production ETL and synthetic partner feeds execute the identical code path; demo scenario annotations live in a separate sidecar table (`synthetic_partner_manifest`).

---

## 3. Reproducible MLOps Pipeline (Vertex AI)

A 3-component Kubeflow Pipelines v2 DAG (`pipeline/roi_training_pipeline.py`) executes under least-privilege service account `sa-ml-pipeline`:

* **Anti-Skew Packaging:** Preprocessing (`TargetEncoder(cv=5, smooth="auto")` for 400+ CIP4 codes, `OneHotEncoder` for low-cardinality categoricals, `SimpleImputer(strategy="median")` for serving resilience) and `TransformedTargetRegressor(np.log / np.exp)` around `XGBRegressor` are serialized into one immutable `model.joblib`. Log-target training optimizes relative accuracy on skewed earnings and mathematically guarantees strictly positive dollar outputs.
* **Runtime Parity & Experiment Tracking:** `model_metadata.json` records exact feature ordering, hyperparameters, `MAE`, `RMSE`, `MedAE`, `MAPE`, `R²`, naive baseline improvement, and exact library versions (`scikit-learn==1.5.2`, `xgboost==2.1.3`), asserted by Cloud Run at startup.
* **2-Stage Champion/Challenger Gate:** Stage 1 blocks registration if a model fails absolute floors (beats naive baseline, `R²`, `MAE`, and tail-error `RMSE`). Stage 2 registers all floor-passing runs for audit lineage (`v1`, `v2`, ...) under `skill-to-value-roi-xgboost`, but promotes `is_default_version=True` (`champion` alias) only when `eval_mae_usd` strictly beats the incumbent Champion.

---

## 4. Zero-Tolerance Verified AI Explanation Layer

To guarantee the requirement *"turns each prediction into plain language without generating numbers of its own,"* the explanation layer enforces deterministic verification driven from a single policy file (`api/config/explanation_policy.json`, supporting `en` and `es`):

1. **Zero LLM Arithmetic:** All display figures (predicted 4-year earnings rounded to `$100`, debt to `$1`, debt-to-earnings percentage, 4-year horizon, and `TRAIN`-only national benchmark) are computed and pre-formatted in Python before calling Gemini, forming a closed `authorized_tokens` allowlist.
2. **Dynamic Policy Prompting & Bounded Self-Correction:** The system instruction dynamically injects the live `authorized_tokens
