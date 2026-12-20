"""
Milestone 2: Production-Grade Data Ingestion, Governance & Cross-Institution Demo Pipeline.

Core Engineering Guarantees:
1. Strict Schema Contract (Fail-Fast):
   - Zero silent column fallbacks. Validates the exact 14 canonical U.S. Dept. of Education
     College Scorecard Field of Study columns and raises SchemaContractError on drift.
2. Zero Environment/Test Coupling in Production ETL:
   - Real College Scorecard data and synthetic partner feeds execute the EXACT same code
     path with zero special-casing and zero test columns in production BigQuery schemas.
   - Demo scenario notes live in a separate sidecar table (`synthetic_partner_manifest`).
3. Full Quarantine Accounting & Reconciliation Invariant:
   - Every rejected row (both privacy-suppressed targets and malformed data) is routed to
     `scorecard_quarantine` with a structured `quarantine_category` and `quarantine_reason`.
   - Enforces: raw_row_count == valid_pre_aggregation_count + quarantined_count.
4. True Federal Label Grain (`OPEID6`, `CIP4`, `CREDLEV`):
   - College Scorecard computes earnings & debt at the parent institution (`OPEID6`) level
     and repeats them across branch campuses (`UNITID`), while reporting completions
     (`IPEDSCOUNT1`, `IPEDSCOUNT2`) per campus.
   - We aggregate to `(opeid6, cip_code_4digit, credential_level)`, SUM 2-year pooled
     completions across branches, record `campus_count`, and retain main-campus metadata.
5. Deterministic, Append-Safe 80/20 Split (`SHA-256(salt + opeid6)`):
   - Zero cross-campus leakage between TRAIN and EVAL.
   - Onboarding new partner institutions never reshuffles historical TRAIN/EVAL assignments.
6. Leak-Free, Zero-Magic-Dollar Statistical Bounds (TRAIN-Only):
   - Debt/cohort imputation medians, Log-MAD anomaly bounds (with Tukey IQR & Global Log-MAD
     fallbacks), and national program benchmarks are fit STRICTLY on TRAIN rows.
   - Valid $0 debt (GI Bill, scholarships, employer-paid) is preserved and NEVER flagged.

Cost Impact: $0.00 (BigQuery batch loads are free; total tables < 40 MB in 10 GB free tier).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from google.cloud import bigquery, storage

# ---------------------------------------------------------------------------
# Logging Setup (Java equivalent: SLF4J / Logback)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("ingest_scorecard")

# Official U.S. Dept. of Education Field of Study dataset (Oct 15, 2026 release).
DEFAULT_SCORECARD_ZIP_URL = (
    "https://ed-public-download.scorecard.network/downloads/"
    "Most-Recent-Cohorts-Field-of-Study_10152026.zip"
)

# ---------------------------------------------------------------------------
# Named Statistical & Governance Constants (Zero Inline Magic Numbers)
# ---------------------------------------------------------------------------
# Versioned salt for deterministic SHA-256 parent-institution (OPEID6) splitting.
SPLIT_HASH_SALT = "pgu-skill-roi-split-v1"
TRAIN_SPLIT_PERCENT = 80  # 80% TRAIN / 20% EVAL by parent institution (OPEID6)

# Exact 75th percentile of the Standard Normal distribution N(0, 1): Phi^-1(0.75).
# Used in Iglewicz & Hoaglin (1993) Modified Z-Score so MAD / STANDARD_NORMAL_Q75 is
# an asymptotically consistent estimator of standard deviation for normal data.
STANDARD_NORMAL_Q75 = 0.67448975

# Standard Iglewicz & Hoaglin (1993) outlier threshold (~3.5 robust standard deviations).
MODIFIED_Z_THRESHOLD = 3.5

# Standard Tukey (1977) "far out" fence multiplier used ONLY if local MAD == 0.
TUKEY_FAR_OUT_IQR_MULTIPLIER = 3.0

# Minimum non-null observations in a credential group required to trust local spread
# statistics before falling back to global TRAIN spread statistics (CLT rule of thumb).
MIN_GROUP_SIZE_FOR_LOCAL_STATS = 30

# Small-cohort advisory threshold: federal education datasets commonly apply privacy
# perturbation/suppression to cells with fewer than ~10-30 completers across 2 years.
SMALL_COHORT_WARNING_THRESHOLD = 15

# Strict Schema Contract: exact canonical College Scorecard Field of Study columns.
REQUIRED_SCORECARD_COLUMNS = {
    "UNITID",                   # Campus-level IPEDS identifier
    "OPEID6",                   # 6-digit parent institution ID (true federal outcome grain)
    "INSTNM",                   # Institution name
    "CONTROL",                  # Governance (Public, Private nonprofit, Proprietary)
    "MAIN",                     # 1 = main campus, 0 = branch campus
    "CIPCODE",                  # 4-digit NCES Classification of Instructional Programs code
    "CIPDESC",                  # Program description
    "CREDLEV",                  # NCES credential level (1..8)
    "CREDDESC",                 # Credential description
    "DISTANCE",                 # Distance education availability indicator
    "IPEDSCOUNT1",              # Year 1 completions in the 2-year pooled Scorecard cohort
    "IPEDSCOUNT2",              # Year 2 completions in the 2-year pooled Scorecard cohort
    "DEBT_ALL_STGP_EVAL_MDN",   # Median Stafford+GradPLUS debt at THIS institution
    "EARN_MDN_4YR",             # Canonical target: 4-year post-completion median earnings
}

CREDENTIAL_LEVEL_MAP = {
    1: "Undergraduate Certificate or Diploma",
    2: "Associate's Degree",
    3: "Bachelor's Degree",
    4: "Post-baccalaureate Certificate",
    5: "Master's Degree",
    6: "Doctoral Degree",
    7: "First Professional Degree",
    8: "Graduate/Professional Certificate",
}

PRIVACY_SUPPRESSED_TOKENS = {"privacysuppressed", "ps", "null", "na", "n/a", ""}


class SchemaContractError(RuntimeError):
    """Raised immediately when an input dataset violates REQUIRED_SCORECARD_COLUMNS."""


@dataclass(frozen=True)
class IngestionConfig:
    """Immutable runtime config loaded from .env (Java equivalent: record)."""

    project_id: str
    region: str
    bucket_name: str
    bq_dataset: str
    crosswalk_path: Path = Path("data/cip_crosswalk.json")
    cache_dir: Path = Path("data/.cache")

    @classmethod
    def from_env(cls) -> "IngestionConfig":
        load_dotenv()
        missing = [
            key
            for key in ("PROJECT_ID", "REGION", "BUCKET_NAME", "BQ_DATASET")
            if not os.getenv(key)
        ]
        if missing:
            raise EnvironmentError(
                f"Missing required environment variables in .env: {', '.join(missing)}"
            )
        return cls(
            project_id=os.environ["PROJECT_ID"],
            region=os.environ["REGION"],
            bucket_name=os.environ["BUCKET_NAME"],
            bq_dataset=os.environ["BQ_DATASET"],
        )


# ---------------------------------------------------------------------------
# Reusable Statistical Helpers (DRY, Zero Duplicated Formulas)
# ---------------------------------------------------------------------------
def compute_modified_z_score(value: float, median: float, mad: float) -> float:
    """Computes Iglewicz & Hoaglin Modified Z-Score for a single (already log-transformed) value."""
    return STANDARD_NORMAL_Q75 * (value - median) / mad


def fit_log_scale_bounds(
    values: np.ndarray,
    use_log1p: bool,
    global_fallback: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fits scale-invariant, inflation-proof statistical bounds in log space using a
    strict 3-tier hierarchy (ZERO hardcoded dollar amounts):

      Tier 1 (`LOG_MAD`):   n >= MIN_GROUP_SIZE_FOR_LOCAL_STATS and MAD > 0
      Tier 2 (`LOG_TUKEY`): n >= MIN_GROUP_SIZE_FOR_LOCAL_STATS, MAD == 0, and IQR > 0
      Tier 3 (`GLOBAL_FALLBACK`): small group or zero local spread -> borrow global TRAIN bounds

    Parameters
    ----------
    values : np.ndarray
        Positive numeric values (for earnings, use_log1p=False; for positive debt, use_log1p=True).
    use_log1p : bool
        If True, uses log(1 + x) / expm1; else uses log(x) / exp.
    global_fallback : dict, optional
        Pre-computed global TRAIN bounds used strictly for Tier 3 fallback.
    """
    transform = np.log1p if use_log1p else np.log
    inverse = np.expm1 if use_log1p else np.exp
    n = int(len(values))

    if n >= MIN_GROUP_SIZE_FOR_LOCAL_STATS:
        log_vals = transform(values)
        log_med = float(np.median(log_vals))
        log_mad = float(np.median(np.abs(log_vals - log_med)))

        # Tier 1: Robust Log-MAD (preferred)
        if log_mad > 0.0:
            half_width = (MODIFIED_Z_THRESHOLD * log_mad) / STANDARD_NORMAL_Q75
            return {
                "method": "LOG_MAD",
                "sample_count": n,
                "log_median": round(log_med, 6),
                "log_mad": round(log_mad, 6),
                "soft_lower_usd": round(float(inverse(log_med - half_width)), 2),
                "soft_upper_usd": round(float(inverse(log_med + half_width)), 2),
            }

        # Tier 2: Tukey Far-Out Fence on log scale when >50% of values are identical (MAD == 0)
        q1, q3 = np.percentile(log_vals, [25.0, 75.0])
        iqr = float(q3 - q1)
        if iqr > 0.0:
            lower_log = float(q1 - TUKEY_FAR_OUT_IQR_MULTIPLIER * iqr)
            upper_log = float(q3 + TUKEY_FAR_OUT_IQR_MULTIPLIER * iqr)
            return {
                "method": "LOG_TUKEY_IQR",
                "sample_count": n,
                "log_median": round(log_med, 6),
                "log_mad": 0.0,
                "soft_lower_usd": round(float(max(0.0, inverse(lower_log))), 2),
                "soft_upper_usd": round(float(inverse(upper_log)), 2),
            }

    # Tier 3: Borrow Global TRAIN bounds (completely data-driven, never hardcoded dollars)
    if global_fallback is not None:
        return {
            **global_fallback,
            "method": f"GLOBAL_FALLBACK({global_fallback['method']})",
            "sample_count": n,
        }

    raise ValueError(
        f"Cannot fit global statistical bounds: degenerate distribution with n={n}."
    )


# ---------------------------------------------------------------------------
# Governance Helpers: CIP4 Crosswalk & Deterministic Split
# ---------------------------------------------------------------------------
def load_cip_crosswalk(path: Path) -> Dict[str, Dict[str, str]]:
    """Loads the version-controlled, human-reviewed CIP4 crosswalk artifact."""
    if not path.exists():
        raise FileNotFoundError(
            f"Human-reviewed CIP4 crosswalk not found at {path}. "
            "Create data/cip_crosswalk.json before running ingestion."
        )
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    mappings = payload.get("mappings", {})
    logger.info(
        "Loaded CIP4 crosswalk v%s (reviewed_by=%s, %d mappings).",
        payload.get("schema_version", "unknown"),
        payload.get("reviewed_by", "unknown"),
        len(mappings),
    )
    return mappings


def assign_deterministic_split(
    opeid6: str,
    train_percent: int = TRAIN_SPLIT_PERCENT,
    salt: str = SPLIT_HASH_SALT,
) -> str:
    """
    Deterministically assigns a parent institution (`opeid6`) to 'TRAIN' or 'EVAL'
    via SHA-256 hashing. Guarantees zero cross-campus leakage and 100% append stability
    when new partner institutions are onboarded later.
    """
    key = f"{salt}:{opeid6.strip().upper()}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    bucket = int.from_bytes(digest[:8], byteorder="big", signed=False) % 100
    return "TRAIN" if bucket < train_percent else "EVAL"


# ---------------------------------------------------------------------------
# Step 1: Download / Cache Raw Scorecard Dataset
# ---------------------------------------------------------------------------
def download_and_extract_scorecard(
    cache_dir: Path,
    source_url: str = DEFAULT_SCORECARD_ZIP_URL,
    local_file: Optional[Path] = None,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)

    if local_file is not None:
        if not local_file.exists():
            raise FileNotFoundError(f"Provided --local-file does not exist: {local_file}")
        if local_file.suffix.lower() == ".csv":
            return local_file
        if local_file.suffix.lower() == ".zip":
            return _extract_csv_from_zip(local_file, cache_dir)
        raise ValueError("Supported --local-file extensions are .csv and .zip")

    cached_csvs = sorted(cache_dir.glob("*Field-of-Study*.csv"))
    if cached_csvs:
        logger.info("Using cached CSV: %s", cached_csvs[0])
        return cached_csvs[0]

    zip_path = cache_dir / "scorecard_field_of_study.zip"
    if not zip_path.exists():
        logger.info("Downloading College Scorecard dataset from %s ...", source_url)
        try:
            with requests.get(source_url, stream=True, timeout=90) as resp:
                resp.raise_for_status()
                with zip_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Download failed ({exc}). Download 'Most Recent Data by Field of Study' "
                "manually from https://collegescorecard.ed.gov/data/ and re-run with "
                "`--local-file /path/to/file.zip`."
            ) from exc
        logger.info("Saved ZIP to %s (%.1f MB)", zip_path, zip_path.stat().st_size / 1e6)

    return _extract_csv_from_zip(zip_path, cache_dir)


def _extract_csv_from_zip(zip_path: Path, dest_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV file found inside {zip_path}")
        target_member = csv_members[0]
        logger.info("Extracting %s from %s ...", target_member, zip_path.name)
        return Path(zf.extract(target_member, path=dest_dir))


# ---------------------------------------------------------------------------
# Step 2: Uniform Strict Validation, Quarantine & Parent-Grain Aggregation
# ---------------------------------------------------------------------------
def _parse_strict_float(raw_val: Any) -> Tuple[Optional[float], bool]:
    """
    Returns (float_value, was_malformed):
    - Privacy-suppressed / empty tokens -> (None, False)
    - Numeric strings (including '0', '$22,500') -> (float, False)
    - Unparseable strings -> (None, True)
    """
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return None, False
    text = str(raw_val).strip()
    if text.lower() in PRIVACY_SUPPRESSED_TOKENS:
        return None, False
    cleaned = text.replace("$", "").replace(",", "")
    try:
        val = float(cleaned)
        if np.isnan(val) or np.isinf(val):
            return None, True
        return val, False
    except ValueError:
        return None, True


def _normalize_opeid6(raw_val: Any) -> str:
    text = str(raw_val or "").strip()
    if not text or text.lower() in PRIVACY_SUPPRESSED_TOKENS:
        return ""
    if text.isdigit():
        return text.zfill(6)[:6]
    if re.fullmatch(r"\d+\.0+", text):
        return text.split(".")[0].zfill(6)[:6]
    return text


def _normalize_cip4(raw_val: Any) -> Optional[str]:
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if not text or text.lower() in PRIVACY_SUPPRESSED_TOKENS:
        return None
    if re.fullmatch(r"\d{3,4}\.0+", text):
        text = text.split(".")[0]
    digits = re.sub(r"[^0-9]", "", text)
    if not digits or len(digits) > 4:
        return None
    cip4 = digits.zfill(4)
    return None if cip4 == "0000" else cip4


def _parse_pooled_ipedscount(raw_c1: Any, raw_c2: Any) -> Tuple[Optional[int], int, bool]:
    """
    Combines the two consecutive IPEDS award years (`IPEDSCOUNT1` + `IPEDSCOUNT2`)
    that form College Scorecard's 2-year pooled earnings/debt cohort.

    Returns: (pooled_count_or_None, years_reported [0|1|2], was_malformed_or_negative)
    """
    c1, c1_bad = _parse_strict_float(raw_c1)
    c2, c2_bad = _parse_strict_float(raw_c2)
    if c1_bad or c2_bad:
        return None, 0, True
    if (c1 is not None and c1 < 0) or (c2 is not None and c2 < 0):
        return None, 0, True

    years = 0
    total = 0.0
    if c1 is not None:
        total += c1
        years += 1
    if c2 is not None:
        total += c2
        years += 1

    if years == 0 or total <= 0:
        return None, years, False
    return int(round(total)), years, False


def validate_and_aggregate_programs(
    raw_df: pd.DataFrame,
    crosswalk: Dict[str, Dict[str, str]],
    source_dataset: str,
    require_target_earnings: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Uniform, environment-agnostic validation + quarantine + OPEID6-grain aggregation.

    ZERO `if source_dataset == ...` branches and ZERO test-specific columns!
    Every single rejected row is written to `quarantine_df`, enforcing:
        len(raw_df) == valid_pre_agg_count + len(quarantine_df)
    """
    missing_cols = sorted(REQUIRED_SCORECARD_COLUMNS - set(raw_df.columns))
    if missing_cols:
        raise SchemaContractError(
            f"[{source_dataset}] Upstream schema contract violation! "
            f"Missing canonical columns: {missing_cols}"
        )

    now_utc = datetime.now(timezone.utc)
    valid_rows: List[Dict[str, Any]] = []
    quarantine_rows: List[Dict[str, Any]] = []

    # Converting to dict records is ~10x faster than pandas .iterrows() on 228k rows.
    for idx, row in enumerate(raw_df.to_dict(orient="records")):
        opeid6 = _normalize_opeid6(row["OPEID6"])
        unitid = str(row["UNITID"] or "").strip() or "UNKNOWN"
        inst_name = str(row["INSTNM"] or "").strip() or "Unknown Institution"
        control = str(row["CONTROL"] or "").strip() or "Unknown"

        raw_cip = str(row["CIPCODE"] or "").strip()
        raw_cred = str(row["CREDLEV"] or "").strip()
        raw_debt = str(row["DEBT_ALL_STGP_EVAL_MDN"] or "").strip()
        raw_earn = str(row["EARN_MDN_4YR"] or "").strip()

        hard_errors: List[str] = []
        target_suppressed = False

        # 1. Parent institution ID (required for zero-leakage grouping & federal label grain)
        if not opeid6:
            hard_errors.append("MISSING_OPEID6")

        # 2. CIP4 parsing + human-reviewed crosswalk
        original_cip4 = _normalize_cip4(raw_cip)
        crosswalk_applied = False
        canonical_cip4 = original_cip4
        cip_desc = str(row["CIPDESC"] or "").strip() or "Unknown Program"

        if original_cip4 is None:
            hard_errors.append(f"MALFORMED_CIP4({raw_cip})")
        elif original_cip4 in crosswalk:
            mapping = crosswalk[original_cip4]
            canonical_cip4 = mapping["canonical_cip4"]
            cip_desc = mapping.get("canonical_description", cip_desc)
            crosswalk_applied = True

        # 3. Credential level (strictly integer in 1..8)
        cred_float, cred_malformed = _parse_strict_float(raw_cred)
        cred_int: Optional[int] = None
        if cred_malformed or cred_float is None or int(cred_float) != cred_float:
            hard_errors.append(f"MALFORMED_CREDENTIAL_LEVEL({raw_cred})")
        else:
            cred_int = int(cred_float)
            if cred_int not in CREDENTIAL_LEVEL_MAP:
                hard_errors.append(f"INVALID_CREDENTIAL_LEVEL({cred_int})")

        # 4. Debt: $0.00 is VALID (GI Bill / employer-funded / scholarships); negative/garbage is NOT
        debt_val, debt_malformed = _parse_strict_float(raw_debt)
        if debt_malformed:
            hard_errors.append(f"MALFORMED_DEBT({raw_debt})")
        elif debt_val is not None and debt_val < 0:
            hard_errors.append(f"NEGATIVE_DEBT({debt_val})")

        # 5. Pooled 2-year IPEDS completions count
        pooled_cohort, cohort_years_reported, cohort_bad = _parse_pooled_ipedscount(
            row["IPEDSCOUNT1"], row["IPEDSCOUNT2"]
        )
        if cohort_bad:
            hard_errors.append(
                f"MALFORMED_IPEDSCOUNT(c1={row['IPEDSCOUNT1']},c2={row['IPEDSCOUNT2']})"
            )

        # 6. Target 4-year median earnings (NO hardcoded upper dollar cap!)
        earn_val, earn_malformed = _parse_strict_float(raw_earn)
        if earn_malformed:
            hard_errors.append(f"MALFORMED_EARNINGS_4YR({raw_earn})")
        elif earn_val is not None and earn_val <= 0:
            hard_errors.append(f"NON_POSITIVE_EARNINGS_4YR({earn_val})")
        elif require_target_earnings and earn_val is None:
            target_suppressed = True

        # Route EVERY rejected row uniformly to quarantine (zero silent drops!)
        if hard_errors or target_suppressed:
            if hard_errors:
                category = "HARD_DATA_QUALITY_ERROR"
                reasons = hard_errors + (
                    [f"PRIVACY_SUPPRESSED_EARNINGS_4YR({raw_earn})"] if target_suppressed else []
                )
            else:
                category = "PRIVACY_SUPPRESSED_TARGET"
                reasons = [f"PRIVACY_SUPPRESSED_EARNINGS_4YR({raw_earn})"]

            quarantine_rows.append(
                {
                    "raw_row_index": int(idx),
                    "source_dataset": source_dataset,
                    "opeid6": opeid6 or "MISSING",
                    "institution_id": unitid,
                    "institution_name": inst_name,
                    "raw_cip_code": raw_cip,
                    "credential_level_raw": raw_cred,
                    "raw_debt": raw_debt,
                    "raw_earnings_4yr": raw_earn,
                    "quarantine_category": category,
                    "quarantine_reason": "; ".join(reasons),
                    "ingested_at_utc": now_utc,
                }
            )
            continue

        # Parse auxiliary fields
        main_val, _ = _parse_strict_float(row["MAIN"])
        is_main_campus = bool(main_val == 1.0)
        dist_val, _ = _parse_strict_float(row["DISTANCE"])
        distance_code = int(dist_val) if dist_val is not None else -1

        valid_rows.append(
            {
                "opeid6": opeid6,
                "institution_id": unitid,
                "institution_name": inst_name,
                "institution_control": control,
                "is_main_campus": is_main_campus,
                "original_cip_code_4digit": original_cip4,
                "cip_code_4digit": canonical_cip4,
                "cip_family_2digit": canonical_cip4[:2],
                "cip_crosswalk_applied": crosswalk_applied,
                "cip_description": cip_desc,
                "credential_level": cred_int,
                "credential_desc": CREDENTIAL_LEVEL_MAP[cred_int],
                "distance_education_code": distance_code,
                "cohort_size_2yr_pooled": pooled_cohort,
                "cohort_years_reported": cohort_years_reported,
                "median_debt_usd": debt_val,
                "debt_was_imputed": debt_val is None,
                "debt_is_zero": (debt_val == 0.0),
                "median_earnings_4yr_usd": earn_val,
                "dataset_split": assign_deterministic_split(opeid6),
                "source_dataset": source_dataset,
                "ingested_at_utc": now_utc,
            }
        )

    # Hard Accounting Reconciliation Invariant: not a single row is silently lost
    assert len(raw_df) == len(valid_rows) + len(quarantine_rows), (
        f"Reconciliation mismatch: raw={len(raw_df)} != "
        f"valid={len(valid_rows)} + quarantined={len(quarantine_rows)}"
    )

    valid_df = pd.DataFrame(valid_rows)
    quarantine_df = pd.DataFrame(quarantine_rows)

    # Aggregate campus rows to the true federal outcome grain: (opeid6, cip4, credlev).
    # Why? Federal earnings & debt are computed at OPEID6 and repeated across branches,
    # whereas IPEDSCOUNT1/2 are campus-level. Aggregating prevents branch-campus sample
    # weight bias while summing branch completions to recover the true OPEID6 cohort size.
    if not valid_df.empty:
        valid_df = _aggregate_to_parent_institution_grain(valid_df)

    hard_err_count = (
        int((quarantine_df["quarantine_category"] == "HARD_DATA_QUALITY_ERROR").sum())
        if not quarantine_df.empty
        else 0
    )
    ps_count = (
        int((quarantine_df["quarantine_category"] == "PRIVACY_SUPPRESSED_TARGET").sum())
        if not quarantine_df.empty
        else 0
    )
    logger.info(
        "[%s] Reconciliation PASSED | raw=%d -> valid_pre_agg=%d (aggregated_programs=%d) "
        "+ quarantined=%d (hard_errors=%d, privacy_suppressed_target=%d)",
        source_dataset,
        len(raw_df),
        len(valid_rows),
        len(valid_df),
        len(quarantine_df),
        hard_err_count,
        ps_count,
    )
    return valid_df, quarantine_df


def _aggregate_to_parent_institution_grain(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates campus-level (`UNITID`) rows to the parent-institution program grain
    `(opeid6, cip_code_4digit, credential_level)`:
    - Selects the main campus (`is_main_campus=True`, deterministic tie-break on largest
      campus cohort then `institution_id`) for institution metadata.
    - Sums `cohort_size_2yr_pooled` across all branch campuses offering that program.
    - Adds `campus_count` (count of distinct UNITIDs offering that program under OPEID6).
    """
    group_keys = ["opeid6", "cip_code_4digit", "credential_level"]

    # Sort deterministically so .first() picks the main campus row cleanly
    ordered = df.sort_values(
        by=["is_main_campus", "cohort_size_2yr_pooled", "institution_id"],
        ascending=[False, False, True],
        na_position="last",
    )

    # Campus-level aggregations
    branch_aggs = (
        ordered.groupby(group_keys, as_index=False)
        .agg(
            campus_count=("institution_id", "nunique"),
            # Sum non-null branch completions; keep NaN if ALL branches lacked IPEDS counts
            cohort_size_2yr_pooled=(
                "cohort_size_2yr_pooled",
                lambda s: float(s.sum()) if s.notna().any() else np.nan,
            ),
            cohort_years_reported=("cohort_years_reported", "max"),
        )
    )

    # Representative main-campus metadata row
    primary_rows = ordered.drop_duplicates(subset=group_keys, keep="first").drop(
        columns=["cohort_size_2yr_pooled", "cohort_years_reported"]
    )

    merged = primary_rows.merge(branch_aggs, on=group_keys, how="inner")
    merged["campus_count"] = merged["campus_count"].astype("int64")
    merged["cohort_years_reported"] = merged["cohort_years_reported"].astype("int64")
    return merged.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3: Fit Leak-Free TRAIN-Only Statistics & Zero-Magic-Dollar Anomaly Bounds
# ---------------------------------------------------------------------------
def fit_train_statistics(train_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Fits ALL statistical parameters strictly on the TRAIN split (zero EVAL leakage).
    Exported to `gs://<bucket>/artifacts/anomaly_bounds.json` for serving-time parity.
    """
    assert (train_df["dataset_split"] == "TRAIN").all(), (
        "fit_train_statistics MUST receive TRAIN rows only!"
    )

    global_debt_series = train_df["median_debt_usd"].dropna()
    global_debt_median = float(global_debt_series.median())
    global_cohort_median = int(round(float(train_df["cohort_size_2yr_pooled"].dropna().median())))

    # Global TRAIN bounds serve as Tier-3 fallback for tiny/degenerate credential groups
    global_earn_bounds = fit_log_scale_bounds(
        train_df["median_earnings_4yr_usd"].dropna().to_numpy(dtype=float),
        use_log1p=False,
    )
    global_pos_debt = global_debt_series[global_debt_series > 0].to_numpy(dtype=float)
    global_debt_bounds = fit_log_scale_bounds(global_pos_debt, use_log1p=True)

    cred_stats: Dict[str, Dict[str, Any]] = {}
    for cred_lev, group in train_df.groupby("credential_level"):
        cred_key = str(int(cred_lev))

        earn_bounds = fit_log_scale_bounds(
            group["median_earnings_4yr_usd"].dropna().to_numpy(dtype=float),
            use_log1p=False,
            global_fallback=global_earn_bounds,
        )

        group_debt = group["median_debt_usd"].dropna()
        cred_debt_median = (
            float(group_debt.median()) if not group_debt.empty else global_debt_median
        )
        pos_debt = group_debt[group_debt > 0].to_numpy(dtype=float)
        debt_bounds = fit_log_scale_bounds(
            pos_debt,
            use_log1p=True,
            global_fallback=global_debt_bounds,
        )

        cred_stats[cred_key] = {
            "credential_desc": CREDENTIAL_LEVEL_MAP.get(int(cred_lev), "Unknown"),
            "train_program_count": int(len(group)),
            "debt_imputation_median_usd": round(cred_debt_median, 2),
            "earnings_bounds": earn_bounds,
            "debt_upper_bounds": debt_bounds,
        }

    stats_artifact = {
        "schema_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_hash_salt": SPLIT_HASH_SALT,
        "standard_normal_q75": STANDARD_NORMAL_Q75,
        "modified_z_threshold": MODIFIED_Z_THRESHOLD,
        "tukey_far_out_iqr_multiplier": TUKEY_FAR_OUT_IQR_MULTIPLIER,
        "min_group_size_for_local_stats": MIN_GROUP_SIZE_FOR_LOCAL_STATS,
        "small_cohort_warning_threshold": SMALL_COHORT_WARNING_THRESHOLD,
        "global_debt_imputation_median_usd": round(global_debt_median, 2),
        "global_cohort_imputation_median": global_cohort_median,
        "global_earnings_bounds": global_earn_bounds,
        "global_debt_upper_bounds": global_debt_bounds,
        "by_credential_level": cred_stats,
    }
    logger.info(
        "Fit leak-free TRAIN statistics across %d credential levels (zero hardcoded dollar caps).",
        len(cred_stats),
    )
    return stats_artifact


def apply_imputation_and_anomaly_flags(
    df: pd.DataFrame,
    train_stats: Dict[str, Any],
) -> pd.DataFrame:
    """
    Applies TRAIN-fitted imputation and Tier-2 soft statistical anomaly flags to any dataset.
    Soft anomalies are FLAGGED (never silently dropped) so serving-time APIs can fail closed
    to a deterministic template when anomalous records occur.
    """
    if df.empty:
        return df

    out = df.copy()
    cred_map = train_stats["by_credential_level"]
    global_debt_med = float(train_stats["global_debt_imputation_median_usd"])
    global_cohort_med = int(train_stats["global_cohort_imputation_median"])
    global_earn_b = train_stats["global_earnings_bounds"]
    global_debt_b = train_stats["global_debt_upper_bounds"]
    z_thresh = float(train_stats["modified_z_threshold"])
    small_cohort_thresh = int(train_stats["small_cohort_warning_threshold"])

    imputed_debts: List[float] = []
    imputed_cohorts: List[int] = []
    cohort_was_imputed_list: List[bool] = []
    anomaly_flag_strings: List[str] = []
    has_anomaly_list: List[bool] = []
    ratios: List[Optional[float]] = []

    for row in out.to_dict(orient="records"):
        cred_key = str(int(row["credential_level"]))
        cstats = cred_map.get(cred_key)
        earn_b = cstats["earnings_bounds"] if cstats else global_earn_b
        debt_b = cstats["debt_upper_bounds"] if cstats else global_debt_b
        flags: List[str] = []

        # 1. Debt imputation (strictly from TRAIN; preserve real $0.00 debt!)
        debt_raw = row["median_debt_usd"]
        if pd.isna(debt_raw):
            debt_val = float(cstats["debt_imputation_median_usd"]) if cstats else global_debt_med
            flags.append("DEBT_IMPUTED_FROM_TRAIN")
        else:
            debt_val = float(debt_raw)
        imputed_debts.append(debt_val)

        # 2. Pooled 2-year cohort imputation (strictly from TRAIN)
        cohort_raw = row["cohort_size_2yr_pooled"]
        if pd.isna(cohort_raw):
            cohort_int = global_cohort_med
            cohort_was_imputed_list.append(True)
            flags.append("COHORT_IMPUTED_FROM_TRAIN")
        else:
            cohort_int = int(round(float(cohort_raw)))
            cohort_was_imputed_list.append(False)
        imputed_cohorts.append(cohort_int)

        if cohort_int < small_cohort_thresh:
            flags.append(f"SMALL_COHORT(<{small_cohort_thresh})")

        # 3. Upper-tail Debt Anomaly Check ($0.00 debt is NEVER flagged!)
        if debt_val > 0.0:
            if debt_b["log_mad"] > 0.0:
                z_debt = compute_modified_z_score(
                    float(np.log1p(debt_val)), debt_b["log_median"], debt_b["log_mad"]
                )
                if z_debt > z_thresh:
                    flags.append(f"HIGH_DEBT_STAT_ANOMALY(z={z_debt:.2f})")
            elif debt_val > debt_b["soft_upper_usd"]:
                flags.append("HIGH_DEBT_STAT_ANOMALY")

        # 4. Two-sided Earnings Anomaly Check (scale-invariant, inflation-proof!)
        earn_raw = row["median_earnings_4yr_usd"]
        if pd.notna(earn_raw):
            earn_f = float(earn_raw)
            if earn_b["log_mad"] > 0.0:
                z_earn = compute_modified_z_score(
                    float(np.log(earn_f)), earn_b["log_median"], earn_b["log_mad"]
                )
                if z_earn > z_thresh:
                    flags.append(f"HIGH_EARNINGS_STAT_ANOMALY(z={z_earn:.2f})")
                elif z_earn < -z_thresh:
                    flags.append(f"LOW_EARNINGS_STAT_ANOMALY(z={z_earn:.2f})")
            else:
                if earn_f > earn_b["soft_upper_usd"]:
                    flags.append("HIGH_EARNINGS_STAT_ANOMALY")
                elif earn_f < earn_b["soft_lower_usd"]:
                    flags.append("LOW_EARNINGS_STAT_ANOMALY")

            # Safe ratio math ($0 debt -> 0.0000 ratio). Analytics-only; NOT a model feature!
            ratios.append(round(debt_val / earn_f, 4) if earn_f > 0 else None)
        else:
            ratios.append(None)

        # 5. Crosswalk lineage flag (informational, not an anomaly)
        if bool(row["cip_crosswalk_applied"]):
            flags.append(
                f"CIP4_CROSSWALK({row['original_cip_code_4digit']}->{row['cip_code_4digit']})"
            )

        is_stat_anomaly = any(
            f.startswith(("HIGH_DEBT_", "HIGH_EARNINGS_", "LOW_EARNINGS_", "SMALL_COHORT"))
            for f in flags
        )
        has_anomaly_list.append(is_stat_anomaly)
        anomaly_flag_strings.append("; ".join(flags) if flags else "NONE")

    out["median_debt_usd"] = imputed_debts
    out["cohort_size_2yr_pooled"] = pd.Series(imputed_cohorts, dtype="int64").values
    out["cohort_was_imputed"] = cohort_was_imputed_list
    out["debt_to_earnings_4yr_ratio"] = ratios
    out["has_anomaly_flag"] = has_anomaly_list
    out["anomaly_flags"] = anomaly_flag_strings
    return out


# ---------------------------------------------------------------------------
# Step 4: Deterministic TRAIN-Only Program Benchmarks (Foundation for Zero-Math LLM)
# ---------------------------------------------------------------------------
def build_program_benchmarks(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Materializes national reference quartiles/medians strictly from TRAIN rows so
    Milestone 4's API computes 100% of comparative numbers deterministically before
    Gemini generates plain-language explanations.
    """
    assert (train_df["dataset_split"] == "TRAIN").all(), (
        "Benchmarks MUST be computed from TRAIN rows only!"
    )
    now_utc = datetime.now(timezone.utc)

    def _agg_benchmarks(df: pd.DataFrame, group_col: str, level_label: str) -> pd.DataFrame:
        grp = (
            df.groupby([group_col, "credential_level"], as_index=False)
            .agg(
                program_count=("median_earnings_4yr_usd", "count"),
                earnings_4yr_p25_usd=(
                    "median_earnings_4yr_usd",
                    lambda s: round(float(s.quantile(0.25)), 2),
                ),
                earnings_4yr_median_usd=(
                    "median_earnings_4yr_usd",
                    lambda s: round(float(s.median()), 2),
                ),
                earnings_4yr_p75_usd=(
                    "median_earnings_4yr_usd",
                    lambda s: round(float(s.quantile(0.75)), 2),
                ),
                debt_median_usd=(
                    "median_debt_usd",
                    lambda s: round(float(s.median()), 2),
                ),
            )
            .rename(columns={group_col: "benchmark_key"})
        )
        grp["benchmark_level"] = level_label
        return grp

    cip4_grp = _agg_benchmarks(train_df, "cip_code_4digit", "CIP4")
    cip2_grp = _agg_benchmarks(train_df, "cip_family_2digit", "CIP2_FALLBACK")

    cols = [
        "benchmark_level",
        "benchmark_key",
        "credential_level",
        "program_count",
        "earnings_4yr_p25_usd",
        "earnings_4yr_median_usd",
        "earnings_4yr_p75_usd",
        "debt_median_usd",
    ]
    benchmarks = pd.concat([cip4_grp[cols], cip2_grp[cols]], ignore_index=True)
    benchmarks["computed_at_utc"] = now_utc
    logger.info(
        "Built %d deterministic TRAIN-only benchmark groups (%d CIP4 + %d CIP2 fallback).",
        len(benchmarks),
        len(cip4_grp),
        len(cip2_grp),
    )
    return benchmarks


# ---------------------------------------------------------------------------
# Step 5: Synthetic Partner Feed (Pure Schema Parity) + Separate Sidecar Manifest
# ---------------------------------------------------------------------------
def build_synthetic_partner_feed_and_manifest() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns TWO cleanly separated DataFrames:
    1. `raw_feed_df`: Contains ONLY the exact 14 canonical College Scorecard columns so it
       exercises the production ingestion code with ZERO test/demo coupling.
    2. `manifest_df`: Separate sidecar metadata table (`synthetic_partner_manifest`) with
       human-readable scenario notes and expected outcomes for interview walkthroughs & pytest.
    """
    now_utc = datetime.now(timezone.utc)
    scenarios = [
        {
            "payload": {
                "UNITID": "SYNTH-1001", "OPEID6": "SYNTHPGU",
                "INSTNM": "Purdue Global Demo Sandbox (Synthetic)", "CONTROL": "Public", "MAIN": "1",
                "CIPCODE": "1107", "CIPDESC": "Computer Science",
                "CREDLEV": "3", "CREDDESC": "Bachelor's Degree", "DISTANCE": "1",
                "IPEDSCOUNT1": "210", "IPEDSCOUNT2": "240",
                "DEBT_ALL_STGP_EVAL_MDN": "22500", "EARN_MDN_4YR": "84000",
            },
            "demo_scenario_note": "Clean baseline: online public BS Computer Science (2-yr pooled cohort=450).",
            "expected_outcome": "VALID | Clean pass, zero anomalies.",
        },
        {
            "payload": {
                "UNITID": "SYNTH-1002", "OPEID6": "SYNTHPGU",
                "INSTNM": "Purdue Global Demo Sandbox (Synthetic)", "CONTROL": "Public", "MAIN": "1",
                "CIPCODE": "5138", "CIPDESC": "Registered Nursing",
                "CREDLEV": "3", "CREDDESC": "Bachelor's Degree", "DISTANCE": "1",
                "IPEDSCOUNT1": "180", "IPEDSCOUNT2": "195",
                "DEBT_ALL_STGP_EVAL_MDN": "0", "EARN_MDN_4YR": "79500",
            },
            "demo_scenario_note": "VALID $0 debt scenario (GI Bill / employer tuition reimbursement cohort).",
            "expected_outcome": "VALID | debt_is_zero=True, ratio=0.0, NOT flagged as anomaly.",
        },
        {
            "payload": {
                "UNITID": "SYNTH-2001", "OPEID6": "SYNTHMTW",
                "INSTNM": "Mountain West Online Partner (Synthetic)", "CONTROL": "Public", "MAIN": "1",
                "CIPCODE": " 43.01 ", "CIPDESC": "Legacy Information Assurance (CIP-2010)",
                "CREDLEV": "3", "CREDDESC": "Bachelor's Degree", "DISTANCE": "1",
                "IPEDSCOUNT1": "85", "IPEDSCOUNT2": "92",
                "DEBT_ALL_STGP_EVAL_MDN": "$19,800", "EARN_MDN_4YR": "$72,400",
            },
            "demo_scenario_note": "Messy recoverable format: padded legacy CIP ' 43.01 ' + '$' currency strings.",
            "expected_outcome": "VALID | Crosswalked 4301->4304, currency parsed cleanly.",
        },
        {
            "payload": {
                "UNITID": "SYNTH-3001", "OPEID6": "SYNTHGLK",
                "INSTNM": "Great Lakes Adult Learning Partner (Synthetic)", "CONTROL": "Private, nonprofit", "MAIN": "1",
                "CIPCODE": "5202", "CIPDESC": "Business Administration and Management",
                "CREDLEV": "5", "CREDDESC": "Master's Degree", "DISTANCE": "1",
                "IPEDSCOUNT1": "64", "IPEDSCOUNT2": "PrivacySuppressed",
                "DEBT_ALL_STGP_EVAL_MDN": "PrivacySuppressed", "EARN_MDN_4YR": "88000",
            },
            "demo_scenario_note": "Partner PrivacySuppressed debt & Year-2 completions (1-yr cohort=64; debt imputed from TRAIN).",
            "expected_outcome": "VALID | debt_was_imputed=True, cohort_years_reported=1.",
        },
        {
            "payload": {
                "UNITID": "SYNTH-4001", "OPEID6": "SYNTHANM",
                "INSTNM": "Demo Statistical Anomaly Partner (Synthetic)", "CONTROL": "Proprietary", "MAIN": "1",
                "CIPCODE": "5007", "CIPDESC": "Fine and Studio Arts",
                "CREDLEV": "3", "CREDDESC": "Bachelor's Degree", "DISTANCE": "0",
                "IPEDSCOUNT1": "5", "IPEDSCOUNT2": "4",
                "DEBT_ALL_STGP_EVAL_MDN": "295000", "EARN_MDN_4YR": "41000",
            },
            "demo_scenario_note": "Tier-2 soft anomaly: extreme Bachelor's debt ($295k) + tiny 2-yr cohort (n=9). Kept & flagged.",
            "expected_outcome": "VALID_WITH_ANOMALY | HIGH_DEBT_STAT_ANOMALY + SMALL_COHORT.",
        },
        {
            "payload": {
                "UNITID": "SYNTH-5001", "OPEID6": "SYNTHBAD",
                "INSTNM": "Malformed Data Partner (Synthetic)", "CONTROL": "Public", "MAIN": "1",
                "CIPCODE": "1107", "CIPDESC": "Computer Science",
                "CREDLEV": "3", "CREDDESC": "Bachelor's Degree", "DISTANCE": "1",
                "IPEDSCOUNT1": "50", "IPEDSCOUNT2": "55",
                "DEBT_ALL_STGP_EVAL_MDN": "-4500", "EARN_MDN_4YR": "76000",
            },
            "demo_scenario_note": "Tier-1 hard malformed record: negative student loan debt (-$4,500) from upstream ETL sign bug.",
            "expected_outcome": "QUARANTINED | HARD_DATA_QUALITY_ERROR: NEGATIVE_DEBT(-4500.0).",
        },
        {
            "payload": {
                "UNITID": "SYNTH-5002", "OPEID6": "SYNTHBAD",
                "INSTNM": "Malformed Data Partner (Synthetic)", "CONTROL": "Public", "MAIN": "1",
                "CIPCODE": "CS-BS", "CIPDESC": "Non-standard internal course code",
                "CREDLEV": "99", "CREDDESC": "Invalid Code", "DISTANCE": "1",
                "IPEDSCOUNT1": "40", "IPEDSCOUNT2": "42",
                "DEBT_ALL_STGP_EVAL_MDN": "15000", "EARN_MDN_4YR": "0",
            },
            "demo_scenario_note": "Tier-1 multi-error malformed record: non-numeric CIP ('CS-BS'), invalid credlev (99), $0 earnings.",
            "expected_outcome": "QUARANTINED | HARD_DATA_QUALITY_ERROR (multi-reason).",
        },
        {
            "payload": {
                "UNITID": "SYNTH-5003", "OPEID6": "SYNTHBAD",
                "INSTNM": "Malformed Data Partner (Synthetic)", "CONTROL": "Public", "MAIN": "1",
                "CIPCODE": "1107", "CIPDESC": "Computer Science",
                "CREDLEV": "3", "CREDDESC": "Bachelor's Degree", "DISTANCE": "1",
                "IPEDSCOUNT1": "12", "IPEDSCOUNT2": "14",
                "DEBT_ALL_STGP_EVAL_MDN": "18000", "EARN_MDN_4YR": "PrivacySuppressed",
            },
            "demo_scenario_note": "Privacy-suppressed earnings target: quarantined cleanly under PRIVACY_SUPPRESSED_TARGET.",
            "expected_outcome": "QUARANTINED | PRIVACY_SUPPRESSED_TARGET.",
        },
    ]

    raw_feed_df = pd.DataFrame([s["payload"] for s in scenarios])
    manifest_df = pd.DataFrame(
        [
            {
                "institution_id": s["payload"]["UNITID"],
                "opeid6": s["payload"]["OPEID6"],
                "raw_cip_code": s["payload"]["CIPCODE"].strip(),
                "demo_scenario_note": s["demo_scenario_note"],
                "expected_outcome": s["expected_outcome"],
                "created_at_utc": now_utc,
            }
            for s in scenarios
        ]
    )
    return raw_feed_df, manifest_df


# ---------------------------------------------------------------------------
# Step 6: Proof of Deterministic, Append-Safe 80/20 Split
# ---------------------------------------------------------------------------
def verify_append_safe_split(clean_df: pd.DataFrame) -> None:
    """
    Proves two guarantees programmatically:
    1. ZERO cross-contamination between TRAIN and EVAL OPEID6 parent institutions.
    2. 100% append stability when onboarding brand-new partner institutions.
    """
    train_schools = set(clean_df.loc[clean_df["dataset_split"] == "TRAIN", "opeid6"])
    eval_schools = set(clean_df.loc[clean_df["dataset_split"] == "EVAL", "opeid6"])
    overlap = train_schools & eval_schools
    assert len(overlap) == 0, f"CRITICAL LEAKAGE: {len(overlap)} OPEID6s in both splits!"

    total_schools = len(train_schools) + len(eval_schools)
    train_pct = 100.0 * len(train_schools) / max(total_schools, 1)

    before_map = (
        clean_df[["opeid6", "dataset_split"]]
        .drop_duplicates()
        .set_index("opeid6")["dataset_split"]
        .to_dict()
    )

    new_school_ids = ["999901", "999902", "999903", "999904", "999905"]
    after_map = {
        oid: assign_deterministic_split(oid)
        for oid in list(before_map.keys()) + new_school_ids
    }
    drifted = [oid for oid, old_split in before_map.items() if after_map[oid] != old_split]
    assert len(drifted) == 0, f"SPLIT DRIFT DETECTED on {len(drifted)} historical schools!"

    logger.info(
        "SPLIT AUDIT PASSED | Unique OPEID6s=%d | TRAIN=%.2f%% (%d) | EVAL=%.2f%% (%d) | "
        "Cross-contamination=0 | Historical drift after adding 5 new schools=0 | New=%s",
        total_schools,
        train_pct,
        len(train_schools),
        100.0 - train_pct,
        len(eval_schools),
        {oid: after_map[oid] for oid in new_school_ids},
    )


# ---------------------------------------------------------------------------
# Step 7: Explicit BigQuery Schemas (Zero Test Pollution!) & Idempotent Load
# ---------------------------------------------------------------------------
CLEAN_PROGRAMS_BQ_SCHEMA = [
    bigquery.SchemaField("opeid6", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("institution_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("institution_name", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("institution_control", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("is_main_campus", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("campus_count", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("original_cip_code_4digit", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("cip_code_4digit", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("cip_family_2digit", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("cip_crosswalk_applied", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("cip_description", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("credential_level", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("credential_desc", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("distance_education_code", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("cohort_size_2yr_pooled", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("cohort_years_reported", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("cohort_was_imputed", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("median_debt_usd", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("debt_was_imputed", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("debt_is_zero", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("median_earnings_4yr_usd", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("debt_to_earnings_4yr_ratio", "FLOAT64", mode="NULLABLE"),
    bigquery.SchemaField("has_anomaly_flag", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("anomaly_flags", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("dataset_split", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("source_dataset", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("ingested_at_utc", "TIMESTAMP", mode="REQUIRED"),
]

QUARANTINE_BQ_SCHEMA = [
    bigquery.SchemaField("raw_row_index", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("source_dataset", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("opeid6", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("institution_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("institution_name", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("raw_cip_code", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("credential_level_raw", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("raw_debt", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("raw_earnings_4yr", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("quarantine_category", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("quarantine_reason", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("ingested_at_utc", "TIMESTAMP", mode="REQUIRED"),
]

BENCHMARKS_BQ_SCHEMA = [
    bigquery.SchemaField("benchmark_level", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("benchmark_key", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("credential_level", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("program_count", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("earnings_4yr_p25_usd", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("earnings_4yr_median_usd", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("earnings_4yr_p75_usd", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("debt_median_usd", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("computed_at_utc", "TIMESTAMP", mode="REQUIRED"),
]

SYNTHETIC_MANIFEST_BQ_SCHEMA = [
    bigquery.SchemaField("institution_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("opeid6", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("raw_cip_code", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("demo_scenario_note", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("expected_outcome", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("created_at_utc", "TIMESTAMP", mode="REQUIRED"),
]


def ensure_bq_dataset(
    client: bigquery.Client, project_id: str, dataset_id: str, location: str
) -> None:
    full_id = f"{project_id}.{dataset_id}"
    dataset = bigquery.Dataset(full_id)
    dataset.location = location
    dataset.description = (
        "Purdue Global Skill-to-Value Predictive Engine practice data: "
        "public College Scorecard outcomes, deterministic TRAIN benchmarks, "
        "full quarantine audit log, and zero-PII synthetic partner demo records."
    )
    client.create_dataset(dataset, exists_ok=True)
    logger.info("Verified BigQuery dataset: %s (location=%s)", full_id, location)


def load_dataframe_to_bq(
    client: bigquery.Client,
    df: pd.DataFrame,
    table_id: str,
    schema: List[bigquery.SchemaField],
) -> None:
    schema_cols = [field.name for field in schema]
    ordered_df = df[schema_cols] if not df.empty else pd.DataFrame(columns=schema_cols)

    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    logger.info("Loading %d rows into BigQuery table %s ...", len(ordered_df), table_id)
    job = client.load_table_from_dataframe(ordered_df, table_id, job_config=job_config)
    job.result()
    table = client.get_table(table_id)
    logger.info("BigQuery load complete: %s now has %d rows.", table_id, table.num_rows)


def upload_file_to_gcs(local_path: Path, bucket_name: str, blob_path: str) -> str:
    gcs_client = storage.Client()
    blob = gcs_client.bucket(bucket_name).blob(blob_path)
    blob.upload_from_filename(str(local_path))
    uri = f"gs://{bucket_name}/{blob_path}"
    logger.info("Uploaded artifact to %s", uri)
    return uri


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest College Scorecard & synthetic partner demo datasets into BigQuery."
    )
    parser.add_argument(
        "--local-file",
        type=Path,
        default=None,
        help="Optional local path to downloaded College Scorecard ZIP or CSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full validation, reconciliation, split audit, and anomaly flagging locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = IngestionConfig.from_env()
    crosswalk = load_cip_crosswalk(cfg.crosswalk_path)

    # 1. Real public College Scorecard ingestion
    csv_path = download_and_extract_scorecard(
        cache_dir=cfg.cache_dir, local_file=args.local_file
    )
    logger.info("Reading raw College Scorecard CSV as strict strings...")
    raw_scorecard_df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    scorecard_valid, scorecard_quarantine = validate_and_aggregate_programs(
        raw_df=raw_scorecard_df,
        crosswalk=crosswalk,
        source_dataset="college_scorecard",
        require_target_earnings=True,
    )

    # 2. Prove deterministic 80/20 split has ZERO cross-contamination & ZERO append drift
    verify_append_safe_split(scorecard_valid)

    # 3. Fit ALL imputation & Log-MAD anomaly bounds strictly on TRAIN split
    train_only_raw = scorecard_valid[scorecard_valid["dataset_split"] == "TRAIN"]
    train_stats = fit_train_statistics(train_only_raw)

    scorecard_final = apply_imputation_and_anomaly_flags(scorecard_valid, train_stats)
    benchmarks_df = build_program_benchmarks(
        scorecard_final[scorecard_final["dataset_split"] == "TRAIN"]
    )

    # 4. Run the EXACT SAME pipeline on pure-schema synthetic partner data
    raw_synth_df, synth_manifest_df = build_synthetic_partner_feed_and_manifest()
    synth_valid, synth_quarantine = validate_and_aggregate_programs(
        raw_df=raw_synth_df,
        crosswalk=crosswalk,
        source_dataset="synthetic_partner_demo",
        require_target_earnings=True,
    )
    synth_final = apply_imputation_and_anomaly_flags(synth_valid, train_stats)

    combined_quarantine = pd.concat(
        [scorecard_quarantine, synth_quarantine], ignore_index=True
    )

    # Persist local JSON artifact of TRAIN-only anomaly bounds
    bounds_local_path = cfg.cache_dir / "anomaly_bounds.json"
    with bounds_local_path.open("w", encoding="utf-8") as f:
        json.dump(train_stats, f, indent=2)

    logger.info(
        "SCORECARD SUMMARY | unique_programs=%d | multi_campus_programs=%d | "
        "zero_debt_preserved=%d | crosswalked=%d | soft_anomalies_flagged=%d (%.2f%%)",
        len(scorecard_final),
        int((scorecard_final["campus_count"] > 1).sum()),
        int(scorecard_final["debt_is_zero"].sum()),
        int(scorecard_final["cip_crosswalk_applied"].sum()),
        int(scorecard_final["has_anomaly_flag"].sum()),
        100.0 * int(scorecard_final["has_anomaly_flag"].sum()) / max(len(scorecard_final), 1),
    )

    if args.dry_run:
        logger.info("Dry-run complete (no GCP writes). Previewing synthetic partner join:")
        synth_preview = synth_final.merge(
            synth_manifest_df[["institution_id", "demo_scenario_note"]],
            on="institution_id",
            how="left",
        )
        print("\n=== SYNTHETIC PARTNER VALID / FLAGGED (JOINED WITH MANIFEST) ===")
        print(
            synth_preview[
                [
                    "institution_id", "cip_code_4digit", "cohort_size_2yr_pooled",
                    "median_debt_usd", "debt_is_zero", "has_anomaly_flag",
                    "anomaly_flags", "demo_scenario_note",
                ]
            ].to_string(index=False)
        )
        quar_preview = synth_quarantine.merge(
            synth_manifest_df[["institution_id", "demo_scenario_note"]],
            on="institution_id",
            how="left",
        )
        print("\n=== SYNTHETIC PARTNER QUARANTINED (JOINED WITH MANIFEST) ===")
        print(
            quar_preview[
                [
                    "institution_id", "quarantine_category",
                    "quarantine_reason", "demo_scenario_note",
                ]
            ].to_string(index=False)
        )
        return

    # 5. Load all 5 cleanly separated BigQuery tables ($0.00 batch load)
    bq_client = bigquery.Client(project=cfg.project_id, location=cfg.region)
    ensure_bq_dataset(bq_client, cfg.project_id, cfg.bq_dataset, cfg.region)

    load_dataframe_to_bq(
        bq_client, scorecard_final,
        f"{cfg.project_id}.{cfg.bq_dataset}.scorecard_programs_clean",
        CLEAN_PROGRAMS_BQ_SCHEMA,
    )
    load_dataframe_to_bq(
        bq_client, synth_final,
        f"{cfg.project_id}.{cfg.bq_dataset}.synthetic_partner_demo",
        CLEAN_PROGRAMS_BQ_SCHEMA,
    )
    load_dataframe_to_bq(
        bq_client, combined_quarantine,
        f"{cfg.project_id}.{cfg.bq_dataset}.scorecard_quarantine",
        QUARANTINE_BQ_SCHEMA,
    )
    load_dataframe_to_bq(
        bq_client, benchmarks_df,
        f"{cfg.project_id}.{cfg.bq_dataset}.program_benchmarks",
        BENCHMARKS_BQ_SCHEMA,
    )
    load_dataframe_to_bq(
        bq_client, synth_manifest_df,
        f"{cfg.project_id}.{cfg.bq_dataset}.synthetic_partner_manifest",
        SYNTHETIC_MANIFEST_BQ_SCHEMA,
    )

    # 6. Upload governance & training-serving consistency artifacts to GCS
    scorecard_parquet = cfg.cache_dir / "scorecard_programs_clean.parquet"
    scorecard_final.to_parquet(scorecard_parquet, index=False)
    upload_file_to_gcs(scorecard_parquet, cfg.bucket_name, "data/scorecard_programs_clean.parquet")
    upload_file_to_gcs(bounds_local_path, cfg.bucket_name, "artifacts/anomaly_bounds.json")
    upload_file_to_gcs(cfg.crosswalk_path, cfg.bucket_name, "artifacts/cip_crosswalk.json")

    logger.info("Milestone 2 complete! All 5 BigQuery tables and GCS artifacts are live.")


if __name__ == "__main__":
    main()
