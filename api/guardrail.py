"""
Policy-Driven Pre-Formatted Payload Builder, Zero-Tolerance Numeric Verifier,
and Localized Deterministic Fallback Renderer.

All templates, rounding increments, retry limits, and per-locale forbidden word lists
are loaded from `api/config/explanation_policy.json` (Single Source of Truth).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "config" / "explanation_policy.json"

# Matches digit-bearing tokens without consuming trailing sentence punctuation
NUMERIC_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:-?\$|\$?-?)"
    r"\d+(?:,\d+)*(?:\.\d+)?"
    r"(?:%|(?:st|nd|rd|th)(?![A-Za-z])|[kKmMbB](?![A-Za-z])|[xX](?![A-Za-z]))?"
)

# Unicode-aware word tokenizer (handles Spanish accents cleanly before accent-folding)
WORD_TOKEN_PATTERN = re.compile(r"\b[^\W\d_]+\b", flags=re.UNICODE)


def _fold_accents(word: str) -> str:
    """Normalizes accented characters (e.g., 'millón' -> 'millon') for reliable policy checks."""
    nfkd = unicodedata.normalize("NFKD", word.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


@dataclass(frozen=True)
class ExplanationPolicy:
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: Path = DEFAULT_POLICY_PATH) -> ExplanationPolicy:
        with path.open("r", encoding="utf-8") as f:
            return cls(raw=json.load(f))

    @property
    def default_locale(self) -> str:
        return str(self.raw["default_locale"])

    @property
    def supported_locales(self) -> list[str]:
        return list(self.raw["supported_locales"])

    @property
    def earnings_horizon_years(self) -> int:
        return int(self.raw["earnings_horizon_years"])

    @property
    def earnings_rounding_increment_usd(self) -> int:
        return int(self.raw["earnings_rounding_increment_usd"])

    @property
    def min_explanation_chars(self) -> int:
        return int(self.raw["min_explanation_chars"])

    @property
    def max_llm_attempts(self) -> int:
        return int(self.raw["max_llm_attempts"])

    @property
    def llm_temperature(self) -> float:
        return float(self.raw["llm_temperature"])

    @property
    def llm_max_output_tokens(self) -> int:
        return int(self.raw["llm_max_output_tokens"])

    def locale_block(self, locale: str) -> dict[str, Any]:
        if locale not in self.raw["locales"]:
            raise ValueError(
                f"Unsupported locale '{locale}'. Supported: {self.supported_locales}"
            )
        return self.raw["locales"][locale]

    def forbidden_words(self, locale: str) -> set[str]:
        return {_fold_accents(w) for w in self.locale_block(locale)["forbidden_number_words"]}

    def credential_label(self, credential_level: int, locale: str) -> str:
        labels = self.locale_block(locale)["credential_labels"]
        return str(labels.get(str(int(credential_level)), "Postsecondary Program"))


@dataclass(frozen=True)
class FormattedPredictionPayload:
    locale: str
    program_name: str
    credential_desc: str
    institution_control: str
    earnings_horizon_years_fmt: str
    predicted_earnings_4yr_fmt: str
    median_debt_fmt: str
    debt_to_earnings_pct_fmt: str
    national_median_earnings_4yr_fmt: str | None
    benchmark_level_used: str
    debt_is_zero: bool
    debt_was_imputed: bool

    def authorized_tokens(self) -> set[str]:
        tokens = {
            self.earnings_horizon_years_fmt,
            self.predicted_earnings_4yr_fmt,
            self.median_debt_fmt,
            self.debt_to_earnings_pct_fmt,
        }
        if self.national_median_earnings_4yr_fmt is not None:
            tokens.add(self.national_median_earnings_4yr_fmt)
        return tokens

    def to_llm_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "program_name": self.program_name,
            "credential_level": self.credential_desc,
            "institution_control": self.institution_control,
            "earnings_horizon_years": self.earnings_horizon_years_fmt,
            "predicted_4yr_median_earnings": self.predicted_earnings_4yr_fmt,
            "estimated_program_debt": self.median_debt_fmt,
            "debt_to_earnings_percentage": self.debt_to_earnings_pct_fmt,
            "zero_debt_cohort": self.debt_is_zero,
        }
        if self.national_median_earnings_4yr_fmt is not None:
            data["national_benchmark_4yr_median_earnings"] = (
                self.national_median_earnings_4yr_fmt
            )
        return data


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    rejection_reason: str | None
    extracted_numeric_tokens: list[str]
    unauthorized_numeric_tokens: list[str]
    forbidden_number_words: list[str]
    missing_primary_prediction: bool

    def to_feedback_dict(self, payload: FormattedPredictionPayload) -> dict[str, Any]:
        """Structured machine-readable error feedback used for bounded LLM self-correction."""
        return {
            "rejection_reason": self.rejection_reason,
            "unauthorized_numeric_tokens_found": self.unauthorized_numeric_tokens,
            "forbidden_number_words_found": self.forbidden_number_words,
            "missing_required_primary_prediction": (
                payload.predicted_earnings_4yr_fmt if self.missing_primary_prediction else None
            ),
            "exact_authorized_numeric_tokens": sorted(payload.authorized_tokens()),
        }


def format_usd_rounded(amount: float, increment: int) -> str:
    rounded = int(round(amount / float(increment)) * increment)
    return f"${rounded:,}"


def format_usd_exact_dollar(amount: float) -> str:
    return f"${round(amount):,}"


def format_percentage(ratio: float) -> str:
    return f"{ratio * 100.0:.1f}%"


def build_formatted_payload(
    program_name: str,
    credential_level: int,
    institution_control: str,
    predicted_earnings_4yr_usd: float,
    median_debt_usd: float,
    debt_was_imputed: bool,
    benchmark_entry: dict[str, Any] | None,
    benchmark_level_used: str,
    policy: ExplanationPolicy,
    locale: str | None = None,
) -> FormattedPredictionPayload:
    resolved_locale = locale or policy.default_locale
    inc = policy.earnings_rounding_increment_usd
    pred_rounded = float(round(predicted_earnings_4yr_usd / float(inc)) * inc)
    debt_rounded = float(round(median_debt_usd))
    ratio = (debt_rounded / pred_rounded) if pred_rounded > 0 else 0.0

    bench_fmt: str | None = None
    if benchmark_entry and benchmark_entry.get("earnings_4yr_median_usd") is not None:
        bench_fmt = format_usd_rounded(float(benchmark_entry["earnings_4yr_median_usd"]), inc)

    return FormattedPredictionPayload(
        locale=resolved_locale,
        program_name=program_name,
        credential_desc=policy.credential_label(credential_level, resolved_locale),
        institution_control=institution_control,
        earnings_horizon_years_fmt=str(policy.earnings_horizon_years),
        predicted_earnings_4yr_fmt=format_usd_rounded(pred_rounded, inc),
        median_debt_fmt=format_usd_exact_dollar(debt_rounded),
        debt_to_earnings_pct_fmt=format_percentage(ratio),
        national_median_earnings_4yr_fmt=bench_fmt,
        benchmark_level_used=benchmark_level_used,
        debt_is_zero=(debt_rounded == 0.0),
        debt_was_imputed=debt_was_imputed,
    )


def verify_llm_explanation(
    explanation_text: str,
    payload: FormattedPredictionPayload,
    policy: ExplanationPolicy,
) -> VerificationResult:
    """Policy-driven zero-tolerance numeric verifier (exact string allowlist + locale word list)."""
    text = (explanation_text or "").strip()
    if len(text) < policy.min_explanation_chars:
        return VerificationResult(
            passed=False,
            rejection_reason="EMPTY_OR_TOO_SHORT_OUTPUT",
            extracted_numeric_tokens=[],
            unauthorized_numeric_tokens=[],
            forbidden_number_words=[],
            missing_primary_prediction=True,
        )

    authorized = payload.authorized_tokens()
    extracted_nums = NUMERIC_TOKEN_PATTERN.findall(text)
    unauthorized_nums = [tok for tok in extracted_nums if tok not in authorized]

    forbidden_set = policy.forbidden_words(payload.locale)
    words = [_fold_accents(w) for w in WORD_TOKEN_PATTERN.findall(text)]
    found_forbidden_words = sorted({w for w in words if w in forbidden_set})
    missing_primary = payload.predicted_earnings_4yr_fmt not in extracted_nums

    reasons: list[str] = []
    if unauthorized_nums:
        reasons.append(f"UNAUTHORIZED_NUMERIC_TOKENS({unauthorized_nums})")
    if found_forbidden_words:
        reasons.append(f"FORBIDDEN_NUMBER_WORDS({found_forbidden_words})")
    if missing_primary:
        reasons.append(f"MISSING_PRIMARY_PREDICTION({payload.predicted_earnings_4yr_fmt})")

    if reasons:
        return VerificationResult(
            passed=False,
            rejection_reason="; ".join(reasons),
            extracted_numeric_tokens=extracted_nums,
            unauthorized_numeric_tokens=unauthorized_nums,
            forbidden_number_words=found_forbidden_words,
            missing_primary_prediction=missing_primary,
        )

    return VerificationResult(
        passed=True,
        rejection_reason=None,
        extracted_numeric_tokens=extracted_nums,
        unauthorized_numeric_tokens=[],
        forbidden_number_words=[],
        missing_primary_prediction=False,
    )


def render_fallback_explanation(
    payload: FormattedPredictionPayload,
    policy: ExplanationPolicy,
    anomaly_flags: list[str] | None = None,
) -> str:
    """Renders the localized deterministic fallback template from policy config and self-verifies it."""
    tpl = policy.locale_block(payload.locale)["fallback_templates"]
    ctx = {
        "credential_desc": payload.credential_desc,
        "program_name": payload.program_name,
        "institution_control": payload.institution_control,
        "earnings_horizon_years_fmt": payload.earnings_horizon_years_fmt,
        "predicted_earnings_4yr_fmt": payload.predicted_earnings_4yr_fmt,
        "median_debt_fmt": payload.median_debt_fmt,
        "debt_to_earnings_pct_fmt": payload.debt_to_earnings_pct_fmt,
        "national_median_earnings_4yr_fmt": payload.national_median_earnings_4yr_fmt or "",
    }

    parts = [
        tpl["base"].format(**ctx),
        (tpl["debt_zero"] if payload.debt_is_zero else tpl["debt_positive"]).format(**ctx),
    ]
    if payload.national_median_earnings_4yr_fmt is not None:
        parts.append(tpl["benchmark"].format(**ctx))
    if anomaly_flags:
        parts.append(tpl["anomaly_caveat"].format(**ctx))

    text = "".join(parts)
    check = verify_llm_explanation(text, payload, policy)
    assert check.passed, f"Fallback template ({payload.locale}) violated policy: {check.rejection_reason}"
    return text
