"""Exports TRAIN-only program_benchmarks from BigQuery to GCS for zero-DB Cloud Run serving."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from google.cloud import bigquery, storage


def main() -> None:
    load_dotenv()
    project_id = os.environ["PROJECT_ID"]
    region = os.environ["REGION"]
    bucket_name = os.environ["BUCKET_NAME"]
    dataset = os.environ["BQ_DATASET"]

    bq = bigquery.Client(project=project_id, location=region)
    sql = f"""
    SELECT
      benchmark_level,
      benchmark_key,
      credential_level,
      program_count,
      earnings_4yr_p25_usd,
      earnings_4yr_median_usd,
      earnings_4yr_p75_usd,
      debt_median_usd
    FROM `{project_id}.{dataset}.program_benchmarks`
    """
    df = bq.query(sql).to_dataframe()

    lookup: dict[str, dict[str, object]] = {}
    for row in df.to_dict(orient="records"):
        key = f"{row['benchmark_level']}:{row['benchmark_key']}:{int(row['credential_level'])}"
        lookup[key] = {
            "program_count": int(row["program_count"]),
            "earnings_4yr_p25_usd": float(row["earnings_4yr_p25_usd"]),
            "earnings_4yr_median_usd": float(row["earnings_4yr_median_usd"]),
            "earnings_4yr_p75_usd": float(row["earnings_4yr_p75_usd"]),
            "debt_median_usd": float(row["debt_median_usd"]),
        }

    payload = {
        "schema_version": "1.0.0",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "entry_count": len(lookup),
        "benchmarks": lookup,
    }

    gcs = storage.Client(project=project_id)
    blob = gcs.bucket(bucket_name).blob("artifacts/program_benchmarks.json")
    blob.upload_from_string(json.dumps(payload, indent=2), content_type="application/json")
    print(f"Exported {len(lookup)} benchmark entries -> gs://{bucket_name}/artifacts/program_benchmarks.json")


if __name__ == "__main__":
    main()
