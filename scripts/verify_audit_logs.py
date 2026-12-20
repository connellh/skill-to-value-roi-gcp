"""Milestone 5 CLI Audit Script: Queries live Cloud Logging `prediction_audit` entries."""

from __future__ import annotations

import os

import pandas as pd
from dotenv import load_dotenv
from google.cloud import logging as cloud_logging


def main() -> None:
    load_dotenv()
    project_id = os.getenv("PROJECT_ID", "your-gcp-project-id")
    service_name = os.getenv("SERVICE_NAME", "roi-prediction-api")

    client = cloud_logging.Client(project=project_id)
    log_filter = (
        f'resource.type="cloud_run_revision" '
        f'AND resource.labels.service_name="{service_name}" '
        f'AND jsonPayload.event_type="prediction_audit"'
    )

    entries = list(
        client.list_entries(
            filter_=log_filter,
            order_by=cloud_logging.DESCENDING,
            max_results=10,
        )
    )
    if not entries:
        print("No prediction_audit entries found yet.")
        return

    rows = []
    for entry in entries:
        p = entry.payload if isinstance(entry.payload, dict) else {}
        fp = p.get("prediction_output", {}).get("formatted_payload", {})
        rows.append(
            {
                "timestamp_utc": str(p.get("timestamp_utc", ""))[:19],
                "req_id": str(p.get("request_id", ""))[:8],
                "ver": p.get("model_version", ""),
                "loc": p.get("locale", ""),
                "pred": fp.get("predicted_4yr_median_earnings", ""),
                "debt": fp.get("estimated_program_debt", ""),
                "source": p.get("explanation_source", ""),
                "passed": p.get("guardrail_passed"),
                "tries": p.get("llm_attempts", 0),
                "fallback": p.get("fallback_used", False),
                "anomalies": "; ".join(p.get("anomaly_flags", [])) or "NONE",
                "ms": p.get("latency_ms", 0.0),
            }
        )

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
