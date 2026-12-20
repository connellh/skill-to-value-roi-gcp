"""
Shared Statistical Anomaly Engine (Single Source of Truth for Batch ETL & Online Serving).

Evaluates institutional program records against TRAIN-only Log-MAD bounds stored in
`anomaly_bounds.json`. Used identically by:
  - Milestone 2 (`data/ingest_scorecard.py`) during batch ingestion
  - Milestone 4 (`api/main.py`) during real-time Cloud Run predictions
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Exact 75th percentile of N(0, 1): Phi^-1(0.75), for Iglewicz & Hoaglin Modified Z-Score
STANDARD_NORMAL_Q75 = 0.67448975
DEFAULT_MODIFIED_Z_THRESHOLD = 3.5
DEFAULT_SMALL_COHORT_THRESHOLD = 15


@dataclass(frozen=True)
class AnomalyEvaluation:
    has_anomaly: bool
    flags: list[str] = field(default_factory=list)


def compute_modified_z_score(
    log_value: float,
    log_median: float,
    log_mad: float,
    q75: float = STANDARD_NORMAL_Q75,
) -> float:
    """Computes Iglewicz & Hoaglin Modified Z-Score on an already log-transformed value."""
    return q75 * (log_value - log_median) / log_mad


def evaluate_record_anomalies(
    credential_level: int,
    median_debt_usd: float,
    cohort_size_2yr_pooled: int,
    earnings_4yr_usd: float | None,
    anomaly_bounds: dict[str, Any],
    earnings_label_prefix: str = "EARNINGS",
) -> AnomalyEvaluation:
    """
    Checks debt, cohort size, and (observed or predicted) 4-year earnings against
    TRAIN-fitted per-credential-level Log-MAD bounds.

    Guarantees:
      - Valid $0.00 debt (GI Bill / scholarships / employer tuition) is NEVER flagged.
      - No hardcoded dollar ceilings; bounds scale cleanly with inflation via log-space MAD.
    """
    flags: list[str] = []
    q75 = float(anomaly_bounds.get("standard_normal_q75", STANDARD_NORMAL_Q75))
    z_thresh = float(anomaly_bounds.get("modified_z_threshold", DEFAULT_MODIFIED_Z_THRESHOLD))
    small_cohort = int(
        anomaly_bounds.get("small_cohort_warning_threshold", DEFAULT_SMALL_COHORT_THRESHOLD)
    )

    by_cred = anomaly_bounds.get("by_credential_level", {})
    cstats = by_cred.get(str(int(credential_level)))
    earn_b = cstats["earnings_bounds"] if cstats else anomaly_bounds["global_earnings_bounds"]
    debt_b = cstats["debt_upper_bounds"] if cstats else anomaly_bounds["global_debt_upper_bounds"]

    # 1. Small cohort advisory
    if cohort_size_2yr_pooled < small_cohort:
        flags.append(f"SMALL_COHORT(<{small_cohort})")

    # 2. Upper-tail debt check ($0.00 debt is valid and explicitly exempt)
    if median_debt_usd > 0.0:
        if float(debt_b.get("log_mad", 0.0)) > 0.0:
            z_debt = compute_modified_z_score(
                math.log1p(median_debt_usd),
                float(debt_b["log_median"]),
                float(debt_b["log_mad"]),
                q75,
            )
            if z_debt > z_thresh:
                flags.append(f"HIGH_DEBT_STAT_ANOMALY(z={z_debt:.2f})")
        elif median_debt_usd > float(debt_b["soft_upper_usd"]):
            flags.append("HIGH_DEBT_STAT_ANOMALY")

    # 3. Two-sided earnings check (works identically for observed or predicted earnings)
    if earnings_4yr_usd is not None:
        if earnings_4yr_usd <= 0.0 or not math.isfinite(earnings_4yr_usd):
            flags.append(f"INVALID_{earnings_label_prefix}")
        elif float(earn_b.get("log_mad", 0.0)) > 0.0:
            z_earn = compute_modified_z_score(
                math.log(earnings_4yr_usd),
                float(earn_b["log_median"]),
                float(earn_b["log_mad"]),
                q75,
            )
            if z_earn > z_thresh:
                flags.append(f"HIGH_{earnings_label_prefix}_STAT_ANOMALY(z={z_earn:.2f})")
            elif z_earn < -z_thresh:
                flags.append(f"LOW_{earnings_label_prefix}_STAT_ANOMALY(z={z_earn:.2f})")
        else:
            if earnings_4yr_usd > float(earn_b["soft_upper_usd"]):
                flags.append(f"HIGH_{earnings_label_prefix}_STAT_ANOMALY")
            elif earnings_4yr_usd < float(earn_b["soft_lower_usd"]):
                flags.append(f"LOW_{earnings_label_prefix}_STAT_ANOMALY")

    return AnomalyEvaluation(has_anomaly=bool(flags), flags=flags)
