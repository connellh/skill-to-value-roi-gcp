"""Unit tests for Policy-Driven Guardrail, Multi-Locale Templates, Self-Correction Loop & Shared Anomaly Engine."""

from __future__ import annotations

import pytest

from api.guardrail import (
    ExplanationPolicy,
    build_formatted_payload,
    render_fallback_explanation,
    verify_llm_explanation,
)
from api.llm_explainer import (
    build_dynamic_system_instruction,
    generate_verified_explanation_with_retry,
)
from shared.anomaly import evaluate_record_anomalies


@pytest.fixture(scope="module")
def policy() -> ExplanationPolicy:
    return ExplanationPolicy.load()


@pytest.fixture
def sample_payload(policy):
    return build_formatted_payload(
        program_name="Computer Science",
        credential_level=3,
        institution_control="Public",
        predicted_earnings_4yr_usd=84218.0,
        median_debt_usd=22500.0,
        debt_was_imputed=False,
        benchmark_entry={"earnings_4yr_median_usd": 78430.0},
        benchmark_level_used="CIP4",
        policy=policy,
        locale="en",
    )


@pytest.fixture
def sample_bounds():
    return {
        "standard_normal_q75": 0.67448975,
        "modified_z_threshold": 3.5,
        "small_cohort_warning_threshold": 15,
        "global_earnings_bounds": {
            "log_median": 10.85, "log_mad": 0.25,
            "soft_lower_usd": 14000.0, "soft_upper_usd": 185000.0,
        },
        "global_debt_upper_bounds": {
            "log_median": 9.85, "log_mad": 0.30,
            "soft_lower_usd": 0.0, "soft_upper_usd": 85000.0,
        },
        "by_credential_level": {
            "3": {
                "debt_imputation_median_usd": 22000.0,
                "earnings_bounds": {
                    "log_median": 10.95, "log_mad": 0.20,
                    "soft_lower_usd": 20000.0, "soft_upper_usd": 160000.0,
                },
                "debt_upper_bounds": {
                    "log_median": 9.95, "log_mad": 0.22,
                    "soft_lower_usd": 0.0, "soft_upper_usd": 65000.0,
                },
            }
        },
    }


def test_exact_preformatted_explanation_passes(sample_payload, policy):
    text = (
        "Graduates of this Bachelor's Degree in Computer Science are projected to earn "
        "$84,200 at 4 years after completion, compared to a national benchmark of $78,400. "
        "With estimated debt of $22,500, the debt-to-earnings ratio is 26.7%."
    )
    res = verify_llm_explanation(text, sample_payload, policy)
    assert res.passed is True
    assert res.rejection_reason is None


@pytest.mark.parametrize(
    "bad_text,expected_fragment",
    [
        ("Projected earnings are $84.2k with debt of $22,500.", "UNAUTHORIZED_NUMERIC_TOKENS"),
        ("Projected earnings are 84200 with debt of $22,500.", "UNAUTHORIZED_NUMERIC_TOKENS"),
        ("Projected earnings are $84,200.12 with debt of $22,500.", "UNAUTHORIZED_NUMERIC_TOKENS"),
        ("Projected earnings are $84,200 ($7,016 monthly).", "UNAUTHORIZED_NUMERIC_TOKENS"),
        ("Projected earnings are $84,200 after four years.", "FORBIDDEN_NUMBER_WORDS"),
        ("Projected earnings of $84,200 are triple your $22,500 debt.", "FORBIDDEN_NUMBER_WORDS"),
        ("By your 4th year, projected earnings reach $84,200.", "UNAUTHORIZED_NUMERIC_TOKENS"),
        ("Strong career growth and manageable student debt.", "MISSING_PRIMARY_PREDICTION"),
    ],
)
def test_zero_tolerance_rejects_violations(sample_payload, policy, bad_text, expected_fragment):
    res = verify_llm_explanation(bad_text, sample_payload, policy)
    assert res.passed is False
    assert expected_fragment in (res.rejection_reason or "")


def test_dynamic_system_instruction_reflects_live_tokens(sample_payload, policy):
    prompt = build_dynamic_system_instruction(sample_payload, policy)
    for tok in sample_payload.authorized_tokens():
        assert tok in prompt


def test_self_correction_succeeds_on_second_attempt(sample_payload, policy):
    prompts_seen = []

    def fake_llm(sys_inst: str, user_prompt: str, pol: ExplanationPolicy) -> str:
        prompts_seen.append(user_prompt)
        if len(prompts_seen) == 1:
            # Attempt 1 fails with shorthand + spelled-out word
            return "Projected earnings are $84.2k after four years with $22,500 debt."
        # Attempt 2 receives error feedback and self-corrects cleanly
        return (
            "Projected earnings are $84,200 at 4 years post-completion with "
            "estimated debt of $22,500 (26.7% debt-to-earnings ratio)."
        )

    outcome = generate_verified_explanation_with_retry(sample_payload, policy, fake_llm)
    assert outcome.guardrail_passed is True
    assert outcome.fallback_used is False
    assert outcome.explanation_source == "VERTEX_GEMINI_VERIFIED"
    assert outcome.llm_attempts == 2
    assert "$84.2k" in prompts_seen[1]  # Proves structured error feedback was sent!
    assert "four" in prompts_seen[1]


def test_self_correction_fails_closed_after_max_attempts(sample_payload, policy):
    def stubborn_bad_llm(sys_inst: str, user_prompt: str, pol: ExplanationPolicy) -> str:
        return "Projected earnings are roughly $85,000 after four years."

    outcome = generate_verified_explanation_with_retry(sample_payload, policy, stubborn_bad_llm)
    assert outcome.guardrail_passed is False
    assert outcome.fallback_used is True
    assert outcome.explanation_source == "DETERMINISTIC_FALLBACK"
    assert outcome.llm_attempts == policy.max_llm_attempts
    assert verify_llm_explanation(outcome.explanation, sample_payload, policy).passed is True


@pytest.mark.parametrize("locale", ["en", "es"])
@pytest.mark.parametrize("cred_level", [1, 2, 3, 4, 5, 6, 7, 8])
def test_all_localized_fallback_templates_and_credentials_pass_verifier(policy, locale, cred_level):
    payload = build_formatted_payload(
        program_name="Computer Science",
        credential_level=cred_level,
        institution_control="Public",
        predicted_earnings_4yr_usd=79500.0,
        median_debt_usd=0.0,
        debt_was_imputed=False,
        benchmark_entry={"earnings_4yr_median_usd": 76000.0},
        benchmark_level_used="CIP4",
        policy=policy,
        locale=locale,
    )
    fb_normal = render_fallback_explanation(payload, policy)
    fb_flagged = render_fallback_explanation(payload, policy, anomaly_flags=["HIGH_DEBT_STAT_ANOMALY"])
    assert verify_llm_explanation(fb_normal, payload, policy).passed is True
    assert verify_llm_explanation(fb_flagged, payload, policy).passed is True


def test_shared_anomaly_engine_preserves_zero_debt_and_flags_outliers(sample_bounds):
    clean_zero_debt = evaluate_record_anomalies(
        credential_level=3,
        median_debt_usd=0.0,
        cohort_size_2yr_pooled=195,
        earnings_4yr_usd=79500.0,
        anomaly_bounds=sample_bounds,
    )
    assert clean_zero_debt.has_anomaly is False

    outlier = evaluate_record_anomalies(
        credential_level=3,
        median_debt_usd=295000.0,
        cohort_size_2yr_pooled=9,
        earnings_4yr_usd=48000.0,
        anomaly_bounds=sample_bounds,
    )
    assert outlier.has_anomaly is True
    assert any(f.startswith("HIGH_DEBT_STAT_ANOMALY") for f in outlier.flags)
    assert any(f.startswith("SMALL_COHORT") for f in outlier.flags)
