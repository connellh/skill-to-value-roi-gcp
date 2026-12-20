"""
Policy-Driven Vertex AI Gemini Explainer with Bounded Self-Correction Loop.

Key Design Improvements:
  1. Zero Policy Drift: System instructions are dynamically rendered directly from the
     live `ExplanationPolicy` and THIS request's `authorized_tokens()` (no stale hardcoded rules).
  2. Bounded Self-Correction (`max_llm_attempts` from policy, default = 2):
     If Attempt 1 violates the zero-tolerance verifier, Gemini receives the exact structured
     error feedback and gets ONE retry to self-correct before failing closed to the
     localized deterministic fallback template.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

from api.guardrail import (
    ExplanationPolicy,
    FormattedPredictionPayload,
    VerificationResult,
    render_fallback_explanation,
    verify_llm_explanation,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_LOCATION = "us"


@dataclass(frozen=True)
class ExplanationOutcome:
    explanation: str
    explanation_source: str  # "VERTEX_GEMINI_VERIFIED" | "DETERMINISTIC_FALLBACK"
    guardrail_passed: bool
    fallback_used: bool
    llm_attempts: int
    final_rejection_reason: str | None
    attempt_history: list[dict[str, Any]] = field(default_factory=list)


def build_dynamic_system_instruction(
    payload: FormattedPredictionPayload,
    policy: ExplanationPolicy,
) -> str:
    """
    Dynamically synthesizes LLM rules directly from the live `ExplanationPolicy` and
    this request's closed `authorized_tokens()` allowlist—zero hardcoded rule drift.
    """
    lang_name = policy.locale_block(payload.locale)["language_name"]
    allowed_json = json.dumps(sorted(payload.authorized_tokens()))
    forbidden_json = json.dumps(sorted(policy.forbidden_words(payload.locale)))

    return (
        f"You are an educational financial transparency assistant. Write 2 to 3 clear, "
        f"student-friendly sentences in {lang_name}.\n"
        f"AUTOMATIC VERIFICATION CONTRACT (enforced strictly in code):\n"
        f"- Every digit-bearing token in your output MUST be an exact string member of: {allowed_json}\n"
        f"- You MUST include this required primary prediction verbatim: \"{payload.predicted_earnings_4yr_fmt}\"\n"
        f"- You MUST NOT emit ANY word in this forbidden quantitative word list: {forbidden_json}\n"
        f"- Never perform calculations, rounding, currency reformatting, or shorthand."
    )


class VertexGeminiExplainer:
    """IAM-authenticated Vertex AI Gemini client."""

    def __init__(
        self,
        project_id: str,
        location: str | None = None,
        model_id: str | None = None,
    ) -> None:
        self.project_id = project_id
        self.location = location or os.getenv("GEMINI_LOCATION", DEFAULT_GEMINI_LOCATION)
        self.model_id = model_id or os.getenv("GEMINI_MODEL_ID", DEFAULT_GEMINI_MODEL)
        self._client = genai.Client(
            vertexai=True,
            project=self.project_id,
            location=self.location,
        )

    def call_model(
        self,
        system_instruction: str,
        user_prompt: str,
        policy: ExplanationPolicy,
    ) -> str:
        response = self._client.models.generate_content(
            model=self.model_id,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=policy.llm_temperature,
                max_output_tokens=policy.llm_max_output_tokens,
            ),
        )
        return (response.text or "").strip()


def generate_verified_explanation_with_retry(
    payload: FormattedPredictionPayload,
    policy: ExplanationPolicy,
    generate_fn: Callable[[str, str, ExplanationPolicy], str],
) -> ExplanationOutcome:
    """
    Pure, easily testable orchestration function implementing the bounded self-correction
    loop (accepts `generate_fn` via dependency injection so pytest can test multi-attempt
    self-correction without touching the network!).
    """
    system_instruction = build_dynamic_system_instruction(payload, policy)
    base_prompt = (
        "Explain this career ROI prediction payload in plain language:\n\n"
        f"{json.dumps(payload.to_llm_dict(), indent=2)}"
    )

    attempt_history: list[dict[str, Any]] = []
    last_verification: VerificationResult | None = None
    last_candidate: str = ""
    current_prompt = base_prompt

    for attempt_num in range(1, policy.max_llm_attempts + 1):
        try:
            candidate_text = generate_fn(system_instruction, current_prompt, policy)
        except Exception as exc:  # noqa: BLE001 - intentional fail-closed boundary to deterministic fallback
            err_reason = f"LLM_API_ERROR({type(exc).__name__})"
            attempt_history.append(
                {"attempt": attempt_num, "passed": False, "rejection_reason": err_reason}
            )
            fallback = render_fallback_explanation(payload, policy)
            return ExplanationOutcome(
                explanation=fallback,
                explanation_source="DETERMINISTIC_FALLBACK",
                guardrail_passed=False,
                fallback_used=True,
                llm_attempts=attempt_num,
                final_rejection_reason=err_reason,
                attempt_history=attempt_history,
            )

        verification = verify_llm_explanation(candidate_text, payload, policy)
        attempt_history.append(
            {
                "attempt": attempt_num,
                "passed": verification.passed,
                "rejection_reason": verification.rejection_reason,
            }
        )

        if verification.passed:
            return ExplanationOutcome(
                explanation=candidate_text,
                explanation_source="VERTEX_GEMINI_VERIFIED",
                guardrail_passed=True,
                fallback_used=False,
                llm_attempts=attempt_num,
                final_rejection_reason=None,
                attempt_history=attempt_history,
            )

        # Prepare structured error feedback for the bounded self-correction retry
        last_verification = verification
        last_candidate = candidate_text
        feedback_json = json.dumps(verification.to_feedback_dict(payload), indent=2)
        current_prompt = (
            f"{base_prompt}\n\n"
            f"Your previous draft failed automated verification:\n"
            f"REJECTED DRAFT:\n{last_candidate}\n\n"
            f"VERIFICATION ERROR DETAILS:\n{feedback_json}\n\n"
            f"Rewrite the explanation so it fixes every listed error strictly."
        )

    # All attempts exhausted -> fail closed to audited localized deterministic template
    fallback = render_fallback_explanation(payload, policy)
    return ExplanationOutcome(
        explanation=fallback,
        explanation_source="DETERMINISTIC_FALLBACK",
        guardrail_passed=False,
        fallback_used=True,
        llm_attempts=policy.max_llm_attempts,
        final_rejection_reason=(
            last_verification.rejection_reason if last_verification else "UNKNOWN_FAILURE"
        ),
        attempt_history=attempt_history,
    )
