"""
Zero-Idle Serving Artifact Loader (Vertex AI Model Registry -> GCS -> In-Process).

At Cloud Run startup:
  1. Queries Vertex AI Model Registry for the default/champion version of
     `skill-to-value-roi-xgboost` (cost: $0.00).
  2. Downloads `model.joblib` and `model_metadata.json` from its immutable GCS URI.
  3. Loads Milestone 2 governance artifacts from GCS (`anomaly_bounds.json`,
     `cip_crosswalk.json`, `program_benchmarks.json`) so runtime serving requires
     ZERO BigQuery permissions (strict least-privilege IAM).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import sklearn
import xgboost
from google.cloud import aiplatform, storage


@dataclass
class ServingBundle:
    model: Any
    model_resource_name: str
    model_version_id: str
    artifact_gcs_uri: str
    model_metadata: Dict[str, Any]
    feature_columns: List[str]
    anomaly_bounds: Dict[str, Any]
    cip_crosswalk: Dict[str, Dict[str, str]]
    program_benchmarks: Dict[str, Dict[str, Any]]

    def lookup_benchmark(
        self, cip_code_4digit: str, credential_level: int
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Deterministic CIP4 benchmark lookup with CIP2 family fallback."""
        cip4_key = f"CIP4:{cip_code_4digit}:{int(credential_level)}"
        if cip4_key in self.program_benchmarks:
            return self.program_benchmarks[cip4_key], "CIP4"

        cip2_key = f"CIP2_FALLBACK:{cip_code_4digit[:2]}:{int(credential_level)}"
        if cip2_key in self.program_benchmarks:
            return self.program_benchmarks[cip2_key], "CIP2_FALLBACK"

        return None, "UNAVAILABLE"


def _download_gcs_json(gcs_client: storage.Client, bucket_name: str, blob_path: str) -> Dict[str, Any]:
    blob = gcs_client.bucket(bucket_name).blob(blob_path)
    return json.loads(blob.download_as_text(encoding="utf-8"))


def load_serving_bundle(
    project_id: str,
    region: str,
    bucket_name: str,
    model_display_name: str = "skill-to-value-roi-xgboost",
) -> ServingBundle:
    """Loads the Champion model from Vertex AI Model Registry + GCS governance artifacts."""
    aiplatform.init(project=project_id, location=region)
    models = aiplatform.Model.list(
        filter=f'display_name="{model_display_name}"',
        project=project_id,
        location=region,
    )
    if not models:
        raise RuntimeError(
            f"No registered model found with display_name='{model_display_name}' "
            f"in {project_id}/{region}. Run Milestone 3 pipeline first."
        )

    champion = models[0]  # Default/Champion version in Model Registry
    artifact_uri = champion.uri.rstrip("/")
    if not artifact_uri.startswith("gs://"):
        raise ValueError(f"Expected GCS artifact URI, got: {artifact_uri}")

    art_bucket, art_prefix = artifact_uri[5:].split("/", 1)
    gcs_client = storage.Client(project=project_id)

    # Download model.joblib + model_metadata.json to ephemeral container /tmp
    tmp_dir = Path(tempfile.mkdtemp(prefix="roi_model_"))
    local_model_path = tmp_dir / "model.joblib"
    gcs_client.bucket(art_bucket).blob(f"{art_prefix}/model.joblib").download_to_filename(
        str(local_model_path)
    )
    model_metadata = _download_gcs_json(
        gcs_client, art_bucket, f"{art_prefix}/model_metadata.json"
    )

    # Runtime parity verification (catches pickle/sklearn version drift early!)
    trained_versions = model_metadata.get("runtime_versions", {})
    if trained_versions.get("scikit_learn") != sklearn.__version__:
        raise RuntimeError(
            f"scikit-learn version mismatch! Trained={trained_versions.get('scikit_learn')}, "
            f"Serving={sklearn.__version__}"
        )
    if trained_versions.get("xgboost") != xgboost.__version__:
        raise RuntimeError(
            f"xgboost version mismatch! Trained={trained_versions.get('xgboost')}, "
            f"Serving={xgboost.__version__}"
        )

    model = joblib.load(local_model_path)
    feature_columns = list(model_metadata["feature_contract"]["ordered_columns"])

    # Load Milestone 2 governance artifacts from the shared artifacts bucket
    anomaly_bounds = _download_gcs_json(gcs_client, bucket_name, "artifacts/anomaly_bounds.json")
    crosswalk_doc = _download_gcs_json(gcs_client, bucket_name, "artifacts/cip_crosswalk.json")
    benchmarks_doc = _download_gcs_json(
        gcs_client, bucket_name, "artifacts/program_benchmarks.json"
    )

    return ServingBundle(
        model=model,
        model_resource_name=champion.resource_name,
        model_version_id=str(champion.version_id),
        artifact_gcs_uri=artifact_uri,
        model_metadata=model_metadata,
        feature_columns=feature_columns,
        anomaly_bounds=anomaly_bounds,
        cip_crosswalk=crosswalk_doc.get("mappings", {}),
        program_benchmarks=benchmarks_doc.get("benchmarks", {}),
    )
