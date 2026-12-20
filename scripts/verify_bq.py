"""Milestone 2 Audit Script: Verifies BigQuery reconciliation, zero leakage, and demo views."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from google.cloud import bigquery


def main() -> None:
    load_dotenv()
    project_id = os.environ["PROJECT_ID"]
    region = os.environ["REGION"]
    dataset = os.environ["BQ_DATASET"]
    prefix = f"`{project_id}.{dataset}"

    client = bigquery.Client(project=project_id, location=region)

    queries = [
        (
            "1. Quarantine reconciliation (every rejected row accounted for)",
            f"""
            SELECT source_dataset, quarantine_category, COUNT(*) AS row_count
            FROM {prefix}.scorecard_quarantine`
            GROUP BY source_dataset, quarantine_category
            ORDER BY source_dataset, row_count DESC
            """,
        ),
        (
            "2. Split ratios, multi-campus rollups, $0 debt preservation & soft anomaly flags",
            f"""
            SELECT
              dataset_split,
              COUNT(DISTINCT opeid6) AS unique_institutions,
              COUNT(*) AS unique_programs,
              COUNTIF(campus_count > 1) AS multi_campus_programs,
              COUNTIF(debt_is_zero) AS zero_debt_programs,
              COUNTIF(has_anomaly_flag) AS soft_flagged_programs
            FROM {prefix}.scorecard_programs_clean`
            GROUP BY dataset_split
            ORDER BY dataset_split
            """,
        ),
        (
            "2b. Hard zero-leakage check (UPPERCASE TRAIN vs EVAL)",
            f"""
            SELECT COUNT(*) AS overlapping_opeid6
            FROM (
              SELECT DISTINCT opeid6 FROM {prefix}.scorecard_programs_clean` WHERE dataset_split = 'TRAIN'
              INTERSECT DISTINCT
              SELECT DISTINCT opeid6 FROM {prefix}.scorecard_programs_clean` WHERE dataset_split = 'EVAL'
            )
            """,
        ),
        (
            "3. Synthetic cross-institution partner walkthrough (joined with sidecar manifest)",
            f"""
            SELECT
              m.institution_id,
              COALESCE(CAST(p.has_anomaly_flag AS STRING), 'QUARANTINED') AS status_flag,
              COALESCE(p.anomaly_flags, q.quarantine_reason) AS pipeline_outcome,
              m.demo_scenario_note
            FROM {prefix}.synthetic_partner_manifest` m
            LEFT JOIN {prefix}.synthetic_partner_demo` p
              ON m.institution_id = p.institution_id
            LEFT JOIN {prefix}.scorecard_quarantine` q
              ON m.institution_id = q.institution_id AND q.source_dataset = 'synthetic_partner_demo'
            ORDER BY m.institution_id
            """,
        ),
    ]

    for title, sql in queries:
        print(f"\n==> {title}")
        df = client.query(sql).to_dataframe()
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
