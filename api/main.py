"""
Milestone 4: Cloud Run FastAPI Prediction Service.

Highlights:
  - Accepts BOTH 4-digit CIP (`1107`, legacy `4301`) AND 2-digit broad field (`11`).
  - Reuses `shared.anomaly.evaluate_record_anomalies` (zero ETL/API duplication).
  - Drives LLM prompts, multi-language templates (`en`/`es`), and verifier rules from one
    config (`api/config/explanation_policy.json`) with bounded 1-retry self-correction.
  - Emits FERPA-safe structured JSON audit logs to Cloud Logging for every request.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from api.guardrail import (
    ExplanationPolicy,
    NUMERIC_TOKEN_PATTERN,
    WORD_TOKEN_PATTERN,
    _fold_accents,
    build_formatted_payload,
    render_fallback_explanation,
)
from api.llm_explainer import VertexGeminiExplainer, generate_verified_explanation_with_retry
from api.model_loader import ServingBundle, load_serving_bundle
from shared.anomaly import evaluate_record_anomalies

MILLISECONDS_PER_SECOND = 1000.0
LATENCY_DECIMAL_PLACES = 2
CIP2_LENGTH = 2
CIP4_LENGTH = 4

POLICY = ExplanationPolicy.load()


def elapsed_ms(start_perf_counter: float) -> float:
    return round(
        (time.perf_counter() - start_perf_counter) * MILLISECONDS_PER_SECOND,
        LATENCY_DECIMAL_PLACES,
    )


def emit_structured_audit_log(payload: Dict[str, Any], severity: str = "INFO") -> None:
    record = {
        "severity": severity,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    sys.stdout.write(json.dumps(record, default=str) + "\n")
    sys.stdout.flush()


class PredictionRequest(BaseModel):
    program_name: str = Field(..., min_length=2, max_length=150, examples=["Computer Science"])
    cip_code: str = Field(
        ...,
        description="Accepts either a 2-digit broad CIP family ('11') or a 4-digit CIP code ('1107' or crosswalked '4301').",
        examples=["1107"],
    )
    credential_level: int = Field(..., ge=1, le=8)
    institution_control: Literal["Public", "Private, nonprofit", "Proprietary"] = "Public"
    distance_education_code: int = Field(default=1, ge=-1, le=4)
    median_debt_usd: Optional[float] = Field(default=None, ge=0.0)
    cohort_size_2yr_pooled: Optional[int] = Field(default=None, ge=1)
    campus_count: int = Field(default=1, ge=1, le=500)
    locale: str = Field(default="en", description="Response explanation language ('en' or 'es').")

    @field_validator("cip_code")
    @classmethod
    def validate_cip_code(cls, value: str) -> str:
        digits = re.sub(r"[^0-9]", "", value.strip())
        if len(digits) not in (CIP2_LENGTH, CIP4_LENGTH):
            raise ValueError(
                "cip_code must contain either 2 digits (broad CIP family, e.g., '11') "
                "or 4 digits (specific program, e.g., '1107')."
            )
        if set(digits) == {"0"}:
            raise ValueError("cip_code cannot be all zeros.")
        return digits

    @field_validator("locale")
    @classmethod
    def validate_locale(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in POLICY.supported_locales:
            raise ValueError(
                f"Unsupported locale '{cleaned}'. Supported locales: {POLICY.supported_locales}"
            )
        return cleaned

    @model_validator(mode="after")
    def validate_program_name_against_locale_policy(self) -> "PredictionRequest":
        cleaned = self.program_name.strip()
        if NUMERIC_TOKEN_PATTERN.search(cleaned):
            raise ValueError("program_name must not contain numeric digits.")
        forbidden = POLICY.forbidden_words(self.locale)
        bad_words = [
            w for w in WORD_TOKEN_PATTERN.findall(cleaned) if _fold_accents(w) in forbidden
        ]
        if bad_words:
            raise ValueError(
                f"program_name must not contain quantitative words for locale '{self.locale}': {bad_words}"
            )
        self.program_name = cleaned
        return self


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    locale: str
    cip_granularity: Literal["CIP4", "CIP2_FAMILY"]
    canonical_cip_code: str
    cip_crosswalk_applied: bool
    predicted_earnings_4yr_usd: float
    formatted_prediction: Dict[str, Any]
    authorized_numbers: List[str]
    anomaly_detected: bool
    anomaly_flags: List[str]
    explanation: str
    explanation_source: Literal["VERTEX_GEMINI_VERIFIED", "DETERMINISTIC_FALLBACK"]
    guardrail_passed: Optional[bool]
    guardrail_rejection_reason: Optional[str]
    llm_attempts: int
    fallback_used: bool
    latency_ms: float


APP_STATE: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    project_id = os.environ["PROJECT_ID"]
    region = os.getenv("REGION", "us-central1")
    bucket_name = os.environ["BUCKET_NAME"]
    model_display_name = os.getenv("MODEL_DISPLAY_NAME", "skill-to-value-roi-xgboost")

    APP_STATE["bundle"] = load_serving_bundle(
        project_id=project_id,
        region=region,
        bucket_name=bucket_name,
        model_display_name=model_display_name,
    )
    APP_STATE["explainer"] = VertexGeminiExplainer(project_id=project_id)

    bundle: ServingBundle = APP_STATE["bundle"]
    emit_structured_audit_log(
        {
            "event_type": "service_ready",
            "model_resource_name": bundle.model_resource_name,
            "model_version": bundle.model_version_id,
            "gemini_model": APP_STATE["explainer"].model_id,
            "gemini_location": APP_STATE["explainer"].location,
            "supported_locales": POLICY.supported_locales,
        }
    )
    yield
    APP_STATE.clear()


app = FastAPI(
    title="Purdue Global Skill-to-Value ROI Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> Dict[str, Any]:
    bundle: Optional[ServingBundle] = APP_STATE.get("bundle")
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model bundle not initialized.")
    return {
        "status": "ok",
        "model_version": bundle.model_version_id,
        "model_resource_name": bundle.model_resource_name,
        "gemini_model": APP_STATE["explainer"].model_id,
        "gemini_location": APP_STATE["explainer"].location,
        "supported_locales": POLICY.supported_locales,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest) -> PredictionResponse:
    start_ts = time.perf_counter()
    request_id = str(uuid.uuid4())
    bundle: ServingBundle = APP_STATE["bundle"]
    explainer: VertexGeminiExplainer = APP_STATE["explainer"]

    # 1. Resolve CIP2 broad-field vs. CIP4 specific-program + human-reviewed crosswalk
    crosswalk_applied = False
    program_display = req.program_name
    if len(req.cip_code) == CIP2_LENGTH:
        cip_granularity: Literal["CIP4", "CIP2_FAMILY"] = "CIP2_FAMILY"
        cip_family_2digit = req.cip_code
        model_cip4_value = f"UNSPECIFIED_CIP2_{cip_family_2digit}"
        canonical_cip_code = cip_family_2digit
    else:
        cip_granularity = "CIP4"
        if req.cip_code in bundle.cip_crosswalk:
            crosswalk_applied = True
            canonical_cip_code = bundle.cip_crosswalk[req.cip_code]["canonical_cip4"]
            program_display = bundle.cip_crosswalk[req.cip_code].get(
                "canonical_description", req.program_name
            )
        else:
            canonical_cip_code = req.cip_code
        cip_family_2digit = canonical_cip_code[:2]
        model_cip4_value = canonical_cip_code

    # 2. Apply TRAIN-only imputation if optional debt/cohort omitted ($0 debt preserved!)
    cred_stats = bundle.anomaly_bounds.get("by_credential_level", {}).get(str(req.credential_level))
    if req.median_debt_usd is None:
        debt_usd = float(
            cred_stats["debt_imputation_median_usd"]
            if cred_stats
            else bundle.anomaly_bounds["global_debt_imputation_median_usd"]
        )
        debt_was_imputed = True
    else:
        debt_usd = float(req.median_debt_usd)
        debt_was_imputed = False

    cohort_size = (
        int(req.cohort_size_2yr_pooled)
        if req.cohort_size_2yr_pooled is not None
        else int(bundle.anomaly_bounds["global_cohort_imputation_median"])
    )

    # 3. Run in-process XGBoost prediction using exact feature allowlist order
    feature_row = {
        "cip_code_4digit": model_cip4_value,
        "institution_control": req.institution_control,
        "cip_family_2digit": cip_family_2digit,
        "distance_education_code": str(req.distance_education_code),
        "credential_level": req.credential_level,
        "median_debt_usd": debt_usd,
        "debt_is_zero": int(debt_usd == 0.0),
        "debt_was_imputed": int(debt_was_imputed),
        "cohort_size_2yr_pooled": cohort_size,
        "campus_count": req.campus_count,
    }
    input_df = pd.DataFrame([feature_row])[bundle.feature_columns]
    predicted_earnings = float(bundle.model.predict(input_df)[0])

    # 4. Deterministic benchmark lookup (supports both CIP4 and CIP2 directly!)
    bench_lookup_key = (
        canonical_cip_code if cip_granularity == "CIP4" else f"{cip_family_2digit}00"
    )
    bench_entry, bench_level = bundle.lookup_benchmark(bench_lookup_key, req.credential_level)
    formatted_payload = build_formatted_payload(
        program_name=program_display,
        credential_level=req.credential_level,
        institution_control=req.institution_control,
        predicted_earnings_4yr_usd=predicted_earnings,
        median_debt_usd=debt_usd,
        debt_was_imputed=debt_was_imputed,
        benchmark_entry=bench_entry,
        benchmark_level_used=bench_level,
        policy=POLICY,
        locale=req.locale,
    )

    # 5. Shared statistical anomaly engine (exact same logic as Milestone 2!)
    anomaly_res = evaluate_record_anomalies(
        credential_level=req.credential_level,
        median_debt_usd=debt_usd,
        cohort_size_2yr_pooled=cohort_size,
        earnings_4yr_usd=predicted_earnings,
        anomaly_bounds=bundle.anomaly_bounds,
        earnings_label_prefix="PREDICTED_EARNINGS",
    )

    # 6. Policy-driven AI Explanation Layer with bounded 1-retry self-correction
    if anomaly_res.has_anomaly:
        explanation = render_fallback_explanation(
            formatted_payload, POLICY, anomaly_flags=anomaly_res.flags
        )
        explanation_source: Literal["VERTEX_GEMINI_VERIFIED", "DETERMINISTIC_FALLBACK"] = (
            "DETERMINISTIC_FALLBACK"
        )
        guardrail_passed: Optional[bool] = None
        rejection_reason: Optional[str] = (
            f"BYPASSED_LLM_DUE_TO_ANOMALY({'; '.join(anomaly_res.flags)})"
        )
        fallback_used = True
        llm_attempts = 0
        attempt_history: List[Dict[str, Any]] = []
    else:
        outcome = generate_verified_explanation_with_retry(
            payload=formatted_payload,
            policy=POLICY,
            generate_fn=explainer.call_model,
        )
        explanation = outcome.explanation
        explanation_source = outcome.explanation_source  # type: ignore[assignment]
        guardrail_passed = outcome.guardrail_passed
        rejection_reason = outcome.final_rejection_reason
        fallback_used = outcome.fallback_used
        llm_attempts = outcome.llm_attempts
        attempt_history = outcome.attempt_history

    total_latency_ms = elapsed_ms(start_ts)

    # 7. FERPA-safe structured JSON audit log to Cloud Logging
    emit_structured_audit_log(
        {
            "event_type": "prediction_audit",
            "request_id": request_id,
            "model_resource_name": bundle.model_resource_name,
            "model_version": bundle.model_version_id,
            "locale": req.locale,
            "inputs_non_pii": {
                "raw_cip_code": req.cip_code,
                "cip_granularity": cip_granularity,
                "canonical_cip_code": canonical_cip_code,
                "cip_crosswalk_applied": crosswalk_applied,
                "credential_level": req.credential_level,
                "institution_control": req.institution_control,
                "median_debt_usd": debt_usd,
                "debt_was_imputed": debt_was_imputed,
                "cohort_size_2yr_pooled": cohort_size,
                "campus_count": req.campus_count,
            },
            "prediction_output": {
                "raw_predicted_earnings_4yr_usd": round(predicted_earnings, 2),
                "formatted_payload": formatted_payload.to_llm_dict(),
                "benchmark_level_used": bench_level,
            },
            "anomaly_detected": anomaly_res.has_anomaly,
            "anomaly_flags": anomaly_res.flags,
            "llm_model": explainer.model_id,
            "llm_attempts": llm_attempts,
            "attempt_history": attempt_history,
            "guardrail_passed": guardrail_passed,
            "guardrail_rejection_reason": rejection_reason,
            "fallback_used": fallback_used,
            "explanation_source": explanation_source,
            "latency_ms": total_latency_ms,
        },
        severity="WARNING" if fallback_used else "INFO",
    )

    return PredictionResponse(
        request_id=request_id,
        model_version=bundle.model_version_id,
        locale=req.locale,
        cip_granularity=cip_granularity,
        canonical_cip_code=canonical_cip_code,
        cip_crosswalk_applied=crosswalk_applied,
        predicted_earnings_4yr_usd=round(predicted_earnings, 2),
        formatted_prediction=formatted_payload.to_llm_dict(),
        authorized_numbers=sorted(formatted_payload.authorized_tokens()),
        anomaly_detected=anomaly_res.has_anomaly,
        anomaly_flags=anomaly_res.flags,
        explanation=explanation,
        explanation_source=explanation_source,
        guardrail_passed=guardrail_passed,
        guardrail_rejection_reason=rejection_reason,
        llm_attempts=llm_attempts,
        fallback_used=fallback_used,
        latency_ms=total_latency_ms,
    )
