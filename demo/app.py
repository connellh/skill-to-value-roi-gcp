"""
Milestone 5: Local Streamlit Real-Time ROI Dashboard & Live Audit Inspector.

Runs locally on macOS ($0 extra GCP cost) and authenticates to the IAM-protected
Cloud Run `roi-prediction-api` using short-lived OIDC Identity Tokens minted via
the local gcloud CLI (zero static service account key files).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional

import requests
import streamlit as st
from dotenv import load_dotenv
from google.cloud import logging as cloud_logging

load_dotenv()

PROJECT_ID = os.getenv("PROJECT_ID", "your-gcp-project-id")
REGION = os.getenv("REGION", "us-central1")
SERVICE_NAME = os.getenv("SERVICE_NAME", "roi-prediction-api")

# Refresh OIDC identity tokens well before GCP's 60-minute expiry
TOKEN_TTL_SECONDS = 2400
REQUEST_TIMEOUT_SECONDS = 30
AUDIT_LOG_LIMIT = 15

CREDENTIAL_OPTIONS = {
    1: "1 — Undergraduate Certificate",
    2: "2 — Associate's Degree",
    3: "3 — Bachelor's Degree",
    4: "4 — Post-baccalaureate Certificate",
    5: "5 — Master's Degree",
    6: "6 — Doctoral Degree",
    7: "7 — Professional Doctoral Degree",
    8: "8 — Graduate / Professional Certificate",
}

DEMO_PRESETS: Dict[str, Dict[str, Any]] = {
    "1. Clean Baseline — BS Computer Science (EN)": {
        "program_name": "Computer Science",
        "cip_code": "1107",
        "credential_level": 3,
        "institution_control": "Public",
        "distance_education_code": 1,
        "median_debt_usd": 22500.0,
        "cohort_size_2yr_pooled": 240,
        "campus_count": 1,
        "locale": "en",
        "note": "Standard online public BS CS. Exercises live Vertex AI Gemini + zero-tolerance verifier.",
    },
    "2. Valid $0 Debt — GI Bill / Employer-Funded BS Nursing (EN)": {
        "program_name": "Registered Nursing",
        "cip_code": "5138",
        "credential_level": 3,
        "institution_control": "Public",
        "distance_education_code": 1,
        "median_debt_usd": 0.0,
        "cohort_size_2yr_pooled": 375,
        "campus_count": 1,
        "locale": "en",
        "note": "Proves $0 debt is preserved cleanly (0.0% debt-to-earnings) and NEVER flagged as an anomaly.",
    },
    "3. Human-Reviewed CIP4 Crosswalk — Legacy Cyber 4301 -> 4304 (EN)": {
        "program_name": "Information Assurance",
        "cip_code": "4301",
        "credential_level": 3,
        "institution_control": "Public",
        "distance_education_code": 1,
        "median_debt_usd": 19800.0,
        "cohort_size_2yr_pooled": 177,
        "campus_count": 1,
        "locale": "en",
        "note": "Applies governed data/cip_crosswalk.json (4301 -> 4304 Security Science & Technology).",
    },
    "4. Multi-Locale Broad Field — CIP2 '11' Computer & Info Sciences (ES)": {
        "program_name": "Ciencias de la Computación",
        "cip_code": "11",
        "credential_level": 3,
        "institution_control": "Public",
        "distance_education_code": 1,
        "median_debt_usd": 18000.0,
        "cohort_size_2yr_pooled": 180,
        "campus_count": 1,
        "locale": "es",
        "note": "Tests 2-digit CIP fallback + Spanish locale policy & Spanish forbidden-number-word verifier.",
    },
    "5. Statistical Anomaly Fail-Closed — Extreme Debt $295k + Tiny Cohort (EN)": {
        "program_name": "Fine and Studio Arts",
        "cip_code": "5007",
        "credential_level": 3,
        "institution_control": "Proprietary",
        "distance_education_code": 0,
        "median_debt_usd": 295000.0,
        "cohort_size_2yr_pooled": 9,
        "campus_count": 1,
        "locale": "en",
        "note": "Triggers shared Log-MAD anomaly engine -> bypasses Gemini completely -> safe fallback template.",
    },
}


# ---------------------------------------------------------------------------
# GCP IAM Authentication Helpers (Zero Static Keys)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def discover_cloud_run_url(project_id: str, region: str, service_name: str) -> str:
    env_url = os.getenv("CLOUD_RUN_SERVICE_URL")
    if env_url:
        return env_url.rstrip("/")
    result = subprocess.run(
        [
            "gcloud", "run", "services", "describe", service_name,
            f"--project={project_id}",
            f"--region={region}",
            "--format=value(status.url)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().rstrip("/")


def get_iam_identity_token() -> str:
    """Mints/caches a short-lived GCP OIDC Identity Token for Cloud Run IAM auth."""
    now = time.time()
    cached = st.session_state.get("_oidc_token")
    fetched_at = st.session_state.get("_oidc_token_ts", 0.0)
    if cached and (now - fetched_at) < TOKEN_TTL_SECONDS:
        return str(cached)

    result = subprocess.run(
        ["gcloud", "auth", "print-identity-token"],
        capture_output=True,
        text=True,
        check=True,
    )
    token = result.stdout.strip()
    st.session_state["_oidc_token"] = token
    st.session_state["_oidc_token_ts"] = now
    return token


def fetch_recent_audit_logs(project_id: str, service_name: str, limit: int = AUDIT_LOG_LIMIT) -> List[Dict[str, Any]]:
    """Queries Cloud Logging for structured `prediction_audit` JSON entries."""
    client = cloud_logging.Client(project=project_id)
    log_filter = (
        f'resource.type="cloud_run_revision" '
        f'AND resource.labels.service_name="{service_name}" '
        f'AND jsonPayload.event_type="prediction_audit"'
    )
    entries = client.list_entries(
        filter_=log_filter,
        order_by=cloud_logging.DESCENDING,
        max_results=limit,
    )
    rows: List[Dict[str, Any]] = []
    for entry in entries:
        payload = entry.payload if isinstance(entry.payload, dict) else {}
        inputs = payload.get("inputs_non_pii", {})
        pred = payload.get("prediction_output", {}).get("formatted_payload", {})
        rows.append(
            {
                "timestamp_utc": payload.get("timestamp_utc", ""),
                "request_id": str(payload.get("request_id", ""))[:8],
                "model_ver": payload.get("model_version", ""),
                "locale": payload.get("locale", ""),
                "cip": inputs.get("canonical_cip_code", ""),
                "pred_4yr": pred.get("predicted_4yr_median_earnings", ""),
                "debt": pred.get("estimated_program_debt", ""),
                "source": payload.get("explanation_source", ""),
                "passed": payload.get("guardrail_passed"),
                "attempts": payload.get("llm_attempts", 0),
                "fallback": payload.get("fallback_used", False),
                "anomalies": ", ".join(payload.get("anomaly_flags", [])) or "NONE",
                "latency_ms": payload.get("latency_ms", 0.0),
                "full_request_id": payload.get("request_id", ""),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Streamlit UI Layout
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Skill-to-Value Real-Time ROI Dashboard",
    page_icon=":material/school:",
    layout="wide",
)

st.markdown(
    """
    <div style="display:flex;align-items:center;gap:14px;padding-bottom:6px;border-bottom:2px solid #CEB888;margin-bottom:10px;">
      <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#B1810B" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M22 10v6M2 10l10-5 10 5-10 5z"/>
        <path d="M6 12v5c3 3 9 3 12 0v-5"/>
      </svg>
      <h1 style="margin:0;font-size:1.85rem;color:#111827;font-weight:700;letter-spacing:-0.02em;">
        Skill-to-Value Predictive Engine &amp; Real-Time ROI Dashboard
      </h1>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Practice portfolio platform for Purdue University Global · "
    "IAM-authenticated Cloud Run API · Vertex AI Model Registry (XGBoost) · "
    "Zero-Tolerance Verified Gemini Explanations"
)

# Sidebar: Service Connection & Health Check
with st.sidebar:
    st.header("GCP Connection (IAM-Locked)")
    try:
        discovered_url = discover_cloud_run_url(PROJECT_ID, REGION, SERVICE_NAME)
    except Exception as exc:
        discovered_url = ""
        st.error(f"Could not auto-discover Cloud Run URL: {exc}")

    service_url = st.text_input("Cloud Run Service URL", value=discovered_url)
    st.text("Project: " + PROJECT_ID + "\nRegion:  " + REGION)

    if st.button("Check API /health (IAM Auth)", use_container_width=True):
        try:
            token = get_iam_identity_token()
            resp = requests.get(
                f"{service_url}/health",
                headers={"Authorization": f"Bearer {token}"},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            st.success("Authenticated 200 OK")
            st.json(resp.json())
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

    if st.button("Verify Unauthenticated Blocked (403)", use_container_width=True):
        try:
            resp = requests.get(f"{service_url}/health", timeout=REQUEST_TIMEOUT_SECONDS)
            if resp.status_code in (401, 403):
                st.success(f"Security Verified: HTTP {resp.status_code} (Blocked at Edge)")
            else:
                st.warning(f"Unexpected status: HTTP {resp.status_code}")
        except Exception as exc:
            st.error(f"Request error: {exc}")

tab_predict, tab_audit = st.tabs([":material/analytics: Real-Time ROI Predictor", ":material/fact_check: Live Cloud Logging Audit Trail"])

# ---------------------------------------------------------------------------
# Tab 1: Real-Time ROI Predictor & Guardrail Inspector
# ---------------------------------------------------------------------------
with tab_predict:
    preset_name = st.selectbox("Interview Demo Scenario Preset", list(DEMO_PRESETS.keys()))
    preset = DEMO_PRESETS[preset_name]
    st.info(f"**Scenario Note:** {preset['note']}")

    with st.form("roi_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            program_name = st.text_input("Program Name", value=preset["program_name"])
            cip_code = st.text_input("CIP Code (2-digit or 4-digit)", value=preset["cip_code"])
            locale = st.selectbox(
                "Explanation Language (Locale)",
                options=["en", "es"],
                index=0 if preset["locale"] == "en" else 1,
            )
        with col2:
            cred_keys = list(CREDENTIAL_OPTIONS.keys())
            credential_level = st.selectbox(
                "Credential Level",
                options=cred_keys,
                format_func=lambda k: CREDENTIAL_OPTIONS[k],
                index=cred_keys.index(preset["credential_level"]),
            )
            institution_control = st.selectbox(
                "Institution Control",
                options=["Public", "Private, nonprofit", "Proprietary"],
                index=["Public", "Private, nonprofit", "Proprietary"].index(
                    preset["institution_control"]
                ),
            )
            distance_code = st.selectbox(
                "Distance Education Code",
                options=[1, 0, 2, -1],
                format_func=lambda v: {
                    1: "1 — Online / Distance Available",
                    0: "0 — In-Person Only",
                    2: "2 — Exclusively Distance",
                    -1: "-1 — Unknown",
                }[v],
                index=[1, 0, 2, -1].index(preset["distance_education_code"]),
            )
        with col3:
            median_debt_usd = st.number_input(
                "Estimated Program Debt (USD, $0 valid)",
                min_value=0.0,
                max_value=500000.0,
                value=float(preset["median_debt_usd"]),
                step=500.0,
            )
            cohort_size = st.number_input(
                "2-Year Pooled Completer Cohort Size",
                min_value=1,
                max_value=50000,
                value=int(preset["cohort_size_2yr_pooled"]),
                step=10,
            )
            campus_count = st.number_input(
                "Campus Count (OPEID6 Branches)",
                min_value=1,
                max_value=100,
                value=int(preset["campus_count"]),
                step=1,
            )

        submitted = st.form_submit_button("Run Authenticated Prediction", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "program_name": program_name,
            "cip_code": cip_code,
            "credential_level": credential_level,
            "institution_control": institution_control,
            "distance_education_code": distance_code,
            "median_debt_usd": median_debt_usd,
            "cohort_size_2yr_pooled": cohort_size,
            "campus_count": campus_count,
            "locale": locale,
        }
        with st.spinner("Calling IAM-protected Cloud Run service & verifying explanation..."):
            try:
                token = get_iam_identity_token()
                resp = requests.post(
                    f"{service_url}/predict",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                if resp.status_code != 200:
                    st.error(f"API returned HTTP {resp.status_code}: {resp.text}")
                else:
                    st.session_state["last_prediction"] = resp.json()
            except Exception as exc:
                st.error(f"Request failed: {exc}")

    data: Optional[Dict[str, Any]] = st.session_state.get("last_prediction")
    if data:
        st.divider()
        fp = data["formatted_prediction"]

        # KPI Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted 4-Yr Earnings", fp["predicted_4yr_median_earnings"])
        m2.metric("Estimated Program Debt", fp["estimated_program_debt"])
        m3.metric("Debt-to-Earnings Ratio", fp["debt_to_earnings_percentage"])
        m4.metric(
            "National Benchmark (4-Yr)",
            fp.get("national_benchmark_4yr_median_earnings", "N/A"),
        )

        # Verified Plain-Language Explanation Card
        st.subheader("Plain-Language Student Explanation")
        if data["explanation_source"] == "VERTEX_GEMINI_VERIFIED":
            st.success(
                f"**Source:** `VERTEX_GEMINI_VERIFIED` · **Guardrail Passed:** `True` · "
                f"**LLM Attempts:** `{data['llm_attempts']}` · **Latency:** `{data['latency_ms']} ms`"
            )
        else:
            st.warning(
                f"**Source:** `DETERMINISTIC_FALLBACK` (Fail-Closed) · "
                f"**Reason:** `{data['guardrail_rejection_reason']}` · **Latency:** `{data['latency_ms']} ms`"
            )

        st.markdown(f"> {data['explanation']}")

        # Governance & Guardrail Transparency Panel
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Zero-Tolerance Authorized Numeric Allowlist**")
            st.code(", ".join(data["authorized_numbers"]), language="text")
            st.markdown(
                f"- **Request ID:** `{data['request_id']}`\n"
                f"- **Model Registry Version:** `v{data['model_version']}`\n"
                f"- **CIP Resolution:** `{data['canonical_cip_code']}` "
                f"(`{data['cip_granularity']}`, crosswalk_applied=`{data['cip_crosswalk_applied']}`)"
            )
        with c_right:
            st.markdown("**Statistical Anomaly Engine (`shared/anomaly.py`)**")
            if data["anomaly_detected"]:
                st.error(f"Anomalies Triggered: {', '.join(data['anomaly_flags'])}")
            else:
                st.info("No statistical anomalies detected (within TRAIN Log-MAD bounds).")

        with st.expander("Inspect Raw API JSON Response"):
            st.json(data)

# ---------------------------------------------------------------------------
# Tab 2: Live Cloud Logging Audit Trail (FERPA-Safe Oversight Verification)
# ---------------------------------------------------------------------------
with tab_audit:
    st.subheader("Structured Cloud Logging Audit Trail (`prediction_audit`)")
    st.caption(
        "Every prediction emits a zero-PII JSON audit log capturing model version, "
        "non-PII inputs, prediction output, anomaly flags, LLM attempts, and fallback status."
    )
    if st.button("Refresh Live Cloud Logging Entries", type="primary"):
        with st.spinner("Querying GCP Cloud Logging..."):
            try:
                st.session_state["audit_rows"] = fetch_recent_audit_logs(PROJECT_ID, SERVICE_NAME)
            except Exception as exc:
                st.error(f"Failed to query Cloud Logging: {exc}")

    audit_rows = st.session_state.get("audit_rows")
    if audit_rows is not None:
        if not audit_rows:
            st.info("No `prediction_audit` entries found yet. Run a prediction in Tab 1, wait ~5s, and refresh.")
        else:
            st.dataframe(audit_rows, use_container_width=True, hide_index=True)
