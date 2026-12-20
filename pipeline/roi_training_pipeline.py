"""
Milestone 3: Reproducible Vertex AI Training Pipeline (XGBoost + Experiments + Model Registry).

Architecture:
  1. extract_and_validate_splits:
     Reads `scorecard_programs_clean` from BigQuery, enforces an explicit serving-time
     feature allowlist (zero target leakage), re-verifies zero OPEID6 overlap between
     TRAIN and EVAL (defense-in-depth), logs row & institution split percentages, and
     writes immutable TRAIN / EVAL Parquet artifacts.
  2. train_and_evaluate_xgboost:
     Fits a single self-contained scikit-learn Pipeline (TargetEncoder for high-cardinality
     CIP4 + OneHotEncoder for low-cardinality categoricals + SimpleImputer for serving
     resilience) wrapped in TransformedTargetRegressor(np.log / np.exp) around XGBRegressor.
     Logs MAE, RMSE, MedAE, MAPE, R2, and baseline improvement to Vertex AI Experiments,
     and persists `model.joblib` + `model_metadata.json` to GCS.
  3. gate_and_register_model (Industry-Standard 2-Stage Gate):
     - Stage 1 (Absolute Floor Guardrails): Must beat naive median baseline AND satisfy
       min R2, max MAE, and max RMSE (tail-error protection). Failed models are blocked.
     - Stage 2 (Champion vs. Challenger): Reads the current Champion's `model_metadata.json`
       from Model Registry. Registers every floor-passing challenger for audit lineage,
       but ONLY promotes it (`is_default_version=True`, alias=`champion`) if it beats
       the existing Champion's `eval_mae_usd`. Never deploys a Vertex Endpoint ($0 idle).

Cost Impact: ~$0.01-$0.03 per pipeline run; $0.00/month idle cost.
"""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from dotenv import load_dotenv
from google.cloud import aiplatform
from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

# ---------------------------------------------------------------------------
# Pinned Runtime Dependencies (Shared Contract Between Training & Cloud Run)
# ---------------------------------------------------------------------------
BASE_IMAGE = "python:3.12-slim"

EXTRACT_PACKAGES = [
    "google-cloud-bigquery==3.26.0",
    "pandas==2.2.3",
    "pyarrow==18.0.0",
    "db-dtypes==1.3.0",
]

TRAIN_PACKAGES = [
    "numpy==2.1.3",
    "pandas==2.2.3",
    "pyarrow==18.0.0",
    "scikit-learn==1.5.2",
    "xgboost==2.1.3",
    "joblib==1.4.2",
]

REGISTER_PACKAGES = [
    "google-cloud-aiplatform==1.71.1",
    "google-cloud-storage==2.18.2",
]

# Prebuilt Vertex AI sklearn serving image stored purely as Registry metadata ($0 cost),
# ensuring immediate portability to managed Vertex AI Endpoints at production scale.
VERTEX_PREBUILT_SKLEARN_IMAGE = (
    "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-5:latest"
)


# ---------------------------------------------------------------------------
# Component 1: BigQuery Extraction + Split Ratio & Zero-Leakage Audit
# ---------------------------------------------------------------------------
@dsl.component(base_image=BASE_IMAGE, packages_to_install=EXTRACT_PACKAGES)
def extract_and_validate_splits(
    project_id: str,
    bq_dataset: str,
    bq_region: str,
    exclude_soft_anomalies_in_train: bool,
    train_dataset: Output[Dataset],
    eval_dataset: Output[Dataset],
    data_metrics: Output[Metrics],
) -> NamedTuple(
    "ExtractOutputs",
    [
        ("train_rows", int),
        ("eval_rows", int),
        ("train_row_pct", float),
        ("eval_row_pct", float),
        ("train_institutions", int),
        ("eval_institutions", int),
        ("train_institution_pct", float),
        ("eval_institution_pct", float),
    ],
):
    """
    Extracts TRAIN and EVAL datasets from BigQuery using an explicit serving-time
    feature allowlist (strictly excluding `debt_to_earnings_4yr_ratio` to prevent
    target leakage) and logs exact TRAIN/EVAL counts and percentages.
    """
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id, location=bq_region)
    table_ref = f"`{project_id}.{bq_dataset}.scorecard_programs_clean`"

    sql = f"""
    SELECT
        opeid6,
        dataset_split,
        has_anomaly_flag,
        institution_control,
        cip_family_2digit,
        cip_code_4digit,
        CAST(distance_education_code AS STRING) AS distance_education_code,
        credential_level,
        median_debt_usd,
        CAST(debt_is_zero AS INT64) AS debt_is_zero,
        CAST(debt_was_imputed AS INT64) AS debt_was_imputed,
        cohort_size_2yr_pooled,
        campus_count,
        median_earnings_4yr_usd
    FROM {table_ref}
    WHERE dataset_split IN ('TRAIN', 'EVAL')
      AND median_earnings_4yr_usd IS NOT NULL
      AND median_earnings_4yr_usd > 0
    """
    df = client.query(sql).to_dataframe()

    train_df = df[df["dataset_split"] == "TRAIN"].copy()
    eval_df = df[df["dataset_split"] == "EVAL"].copy()

    # Defense-in-depth zero-leakage assertion inside the ML pipeline
    train_insts = set(train_df["opeid6"].unique())
    eval_insts = set(eval_df["opeid6"].unique())
    overlap = train_insts & eval_insts
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping OPEID6s!"
    assert len(train_df) > 0 and len(eval_df) > 0, "TRAIN or EVAL split is empty!"

    if exclude_soft_anomalies_in_train:
        before_count = len(train_df)
        train_df = train_df[~train_df["has_anomaly_flag"]].copy()
        data_metrics.log_metric("train_soft_anomalies_filtered", float(before_count - len(train_df)))
    else:
        data_metrics.log_metric("train_soft_anomalies_filtered", 0.0)

    total_rows = len(train_df) + len(eval_df)
    train_row_pct = round(100.0 * len(train_df) / total_rows, 2)
    eval_row_pct = round(100.0 * len(eval_df) / total_rows, 2)

    train_inst_count = len(set(train_df["opeid6"].unique()))
    eval_inst_count = len(eval_insts)
    total_insts = train_inst_count + eval_inst_count
    train_inst_pct = round(100.0 * train_inst_count / total_insts, 2)
    eval_inst_pct = round(100.0 * eval_inst_count / total_insts, 2)

    train_df.to_parquet(train_dataset.path, index=False)
    eval_df.to_parquet(eval_dataset.path, index=False)

    # Log both raw counts and percentages to Vertex AI Experiments
    data_metrics.log_metric("train_rows", float(len(train_df)))
    data_metrics.log_metric("eval_rows", float(len(eval_df)))
    data_metrics.log_metric("train_row_pct", train_row_pct)
    data_metrics.log_metric("eval_row_pct", eval_row_pct)
    data_metrics.log_metric("train_unique_institutions", float(train_inst_count))
    data_metrics.log_metric("eval_unique_institutions", float(eval_inst_count))
    data_metrics.log_metric("train_institution_pct", train_inst_pct)
    data_metrics.log_metric("eval_institution_pct", eval_inst_pct)

    Outputs = NamedTuple(
        "ExtractOutputs",
        [
            ("train_rows", int),
            ("eval_rows", int),
            ("train_row_pct", float),
            ("eval_row_pct", float),
            ("train_institutions", int),
            ("eval_institutions", int),
            ("train_institution_pct", float),
            ("eval_institution_pct", float),
        ],
    )
    return Outputs(
        len(train_df),
        len(eval_df),
        train_row_pct,
        eval_row_pct,
        train_inst_count,
        eval_inst_count,
        train_inst_pct,
        eval_inst_pct,
    )


# ---------------------------------------------------------------------------
# Component 2: Self-Contained Sklearn + Log-Target XGBoost Training & Evaluation
# ---------------------------------------------------------------------------
@dsl.component(base_image=BASE_IMAGE, packages_to_install=TRAIN_PACKAGES)
def train_and_evaluate_xgboost(
    train_dataset: Input[Dataset],
    eval_dataset: Input[Dataset],
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    subsample: float,
    colsample_bytree: float,
    min_child_weight: int,
    reg_lambda: float,
    random_seed: int,
    run_tag: str,
    model_artifact: Output[Model],
    eval_metrics: Output[Metrics],
) -> NamedTuple(
    "TrainOutputs",
    [
        ("eval_mae_usd", float),
        ("eval_rmse_usd", float),
        ("eval_medae_usd", float),
        ("eval_mape_pct", float),
        ("eval_r2", float),
        ("mae_improvement_over_baseline_pct", float),
        ("eval_clean_mae_usd", float),
        ("eval_clean_r2", float),
    ],
):
    """
    Trains an XGBoost Regressor inside a single serializable scikit-learn artifact:
      - High-cardinality `cip_code_4digit` (~400+ majors) -> TargetEncoder (5-fold CV on TRAIN)
      - Low-cardinality categoricals -> OneHotEncoder(handle_unknown="ignore")
      - Numeric features -> SimpleImputer(strategy="median")
        (Note: While XGBoost supports native NaN routing, keeping a TRAIN-fitted median
         imputer inside the Pipeline guarantees model-agnostic serving safety if the Data
         Scientist later swaps XGBoost for a linear/neural estimator.)
      - Target Transform -> TransformedTargetRegressor(func=np.log, inverse_func=np.exp)
        Optimizes relative accuracy on right-skewed salaries and guarantees positive dollars.
    """
    import json
    import os
    import platform
    from datetime import datetime, timezone

    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    import xgboost as xgb
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        median_absolute_error,
        r2_score,
        root_mean_squared_error,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, TargetEncoder

    train_df = pd.read_parquet(train_dataset.path)
    eval_df = pd.read_parquet(eval_dataset.path)

    HIGH_CARD_CAT_FEATURES = ["cip_code_4digit"]
    LOW_CARD_CAT_FEATURES = [
        "institution_control",
        "cip_family_2digit",
        "distance_education_code",
    ]
    NUMERIC_FEATURES = [
        "credential_level",
        "median_debt_usd",
        "debt_is_zero",
        "debt_was_imputed",
        "cohort_size_2yr_pooled",
        "campus_count",
    ]
    FEATURE_COLUMNS = HIGH_CARD_CAT_FEATURES + LOW_CARD_CAT_FEATURES + NUMERIC_FEATURES
    TARGET_COLUMN = "median_earnings_4yr_usd"

    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)

    X_eval = eval_df[FEATURE_COLUMNS].copy()
    y_eval = eval_df[TARGET_COLUMN].to_numpy(dtype=float)

    for col in HIGH_CARD_CAT_FEATURES + LOW_CARD_CAT_FEATURES:
        X_train[col] = X_train[col].astype(str)
        X_eval[col] = X_eval[col].astype(str)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cip4_target_enc",
                TargetEncoder(
                    target_type="continuous",
                    smooth="auto",
                    cv=5,
                    random_state=random_seed,
                ),
                HIGH_CARD_CAT_FEATURES,
            ),
            (
                "low_card_ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                LOW_CARD_CAT_FEATURES,
            ),
            (
                "num_impute",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )

    xgb_model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=random_seed,
        n_jobs=-1,
    )

    inner_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", xgb_model),
        ]
    )

    full_model = TransformedTargetRegressor(
        regressor=inner_pipeline,
        func=np.log,
        inverse_func=np.exp,
    )

    full_model.fit(X_train, y_train)

    # Full held-out EVAL evaluation (zero OPEID6 overlap)
    y_pred = full_model.predict(X_eval)
    assert np.all(y_pred > 0), "Log-target model must strictly emit positive earnings predictions!"

    eval_mae = float(mean_absolute_error(y_eval, y_pred))
    eval_rmse = float(root_mean_squared_error(y_eval, y_pred))
    eval_medae = float(median_absolute_error(y_eval, y_pred))
    eval_mape_pct = float(mean_absolute_percentage_error(y_eval, y_pred) * 100.0)
    eval_r2 = float(r2_score(y_eval, y_pred))

    # Non-anomalous EVAL diagnostic slice
    clean_mask = ~eval_df["has_anomaly_flag"].to_numpy(dtype=bool)
    eval_clean_mae = float(mean_absolute_error(y_eval[clean_mask], y_pred[clean_mask]))
    eval_clean_r2 = float(r2_score(y_eval[clean_mask], y_pred[clean_mask]))

    # Naive Baseline comparison (always predicting TRAIN median)
    naive_pred = np.full_like(y_eval, float(np.median(y_train)))
    baseline_mae = float(mean_absolute_error(y_eval, naive_pred))
    mae_improvement_pct = float(100.0 * (baseline_mae - eval_mae) / baseline_mae)

    # Log metrics natively to Vertex AI Experiments
    eval_metrics.log_metric("eval_mae_usd", round(eval_mae, 2))
    eval_metrics.log_metric("eval_rmse_usd", round(eval_rmse, 2))
    eval_metrics.log_metric("eval_medae_usd", round(eval_medae, 2))
    eval_metrics.log_metric("eval_mape_pct", round(eval_mape_pct, 2))
    eval_metrics.log_metric("eval_r2", round(eval_r2, 4))
    eval_metrics.log_metric("eval_clean_mae_usd", round(eval_clean_mae, 2))
    eval_metrics.log_metric("eval_clean_r2", round(eval_clean_r2, 4))
    eval_metrics.log_metric("baseline_median_mae_usd", round(baseline_mae, 2))
    eval_metrics.log_metric("mae_improvement_over_baseline_pct", round(mae_improvement_pct, 2))

    # Persist model.joblib + serving-contract metadata inside Output[Model] GCS directory
    os.makedirs(model_artifact.path, exist_ok=True)
    joblib.dump(full_model, os.path.join(model_artifact.path, "model.joblib"))

    metadata = {
        "schema_version": "1.0.0",
        "run_tag": run_tag,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_column": TARGET_COLUMN,
        "target_transform": "log_exp_via_TransformedTargetRegressor",
        "feature_contract": {
            "ordered_columns": FEATURE_COLUMNS,
            "high_cardinality_categoricals": HIGH_CARD_CAT_FEATURES,
            "low_cardinality_categoricals": LOW_CARD_CAT_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
        },
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "min_child_weight": min_child_weight,
            "reg_lambda": reg_lambda,
            "random_seed": random_seed,
        },
        "eval_metrics": {
            "eval_mae_usd": round(eval_mae, 2),
            "eval_rmse_usd": round(eval_rmse, 2),
            "eval_medae_usd": round(eval_medae, 2),
            "eval_mape_pct": round(eval_mape_pct, 2),
            "eval_r2": round(eval_r2, 4),
            "eval_clean_mae_usd": round(eval_clean_mae, 2),
            "eval_clean_r2": round(eval_clean_r2, 4),
            "baseline_median_mae_usd": round(baseline_mae, 2),
            "mae_improvement_over_baseline_pct": round(mae_improvement_pct, 2),
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "joblib": joblib.__version__,
        },
    }
    with open(os.path.join(model_artifact.path, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    model_artifact.metadata["run_tag"] = run_tag
    model_artifact.metadata["eval_mae_usd"] = round(eval_mae, 2)
    model_artifact.metadata["eval_rmse_usd"] = round(eval_rmse, 2)
    model_artifact.metadata["eval_r2"] = round(eval_r2, 4)

    Outputs = NamedTuple(
        "TrainOutputs",
        [
            ("eval_mae_usd", float),
            ("eval_rmse_usd", float),
            ("eval_medae_usd", float),
            ("eval_mape_pct", float),
            ("eval_r2", float),
            ("mae_improvement_over_baseline_pct", float),
            ("eval_clean_mae_usd", float),
            ("eval_clean_r2", float),
        ],
    )
    return Outputs(
        round(eval_mae, 2),
        round(eval_rmse, 2),
        round(eval_medae, 2),
        round(eval_mape_pct, 2),
        round(eval_r2, 4),
        round(mae_improvement_pct, 2),
        round(eval_clean_mae, 2),
        round(eval_clean_r2, 2),
    )


# ---------------------------------------------------------------------------
# Component 3: Industry-Standard 2-Stage Gate (Floor + Champion vs. Challenger)
# ---------------------------------------------------------------------------
@dsl.component(base_image=BASE_IMAGE, packages_to_install=REGISTER_PACKAGES)
def gate_and_register_model(
    project_id: str,
    region: str,
    model_display_name: str,
    serving_container_image_uri: str,
    run_tag: str,
    eval_mae_usd: float,
    eval_rmse_usd: float,
    eval_r2: float,
    mae_improvement_over_baseline_pct: float,
    min_r2_threshold: float,
    max_mae_usd_threshold: float,
    max_rmse_usd_threshold: float,
    trained_model: Input[Model],
) -> NamedTuple(
    "RegisterOutputs",
    [
        ("passed_floor_gate", bool),
        ("promoted_to_champion", bool),
        ("promotion_decision_reason", str),
        ("registered_model_resource", str),
        ("model_version_id", str),
        ("artifact_gcs_uri", str),
    ],
):
    """
    2-Stage Production Model Gate:
      Stage 1 (Absolute Floor Guardrails):
        Blocks registration unless ALL hold:
          - beats naive baseline (mae_improvement_over_baseline_pct > 0)
          - eval_r2 >= min_r2_threshold
          - eval_mae_usd <= max_mae_usd_threshold
          - eval_rmse_usd <= max_rmse_usd_threshold  (protects against catastrophic tail misses)
      Stage 2 (Champion vs. Challenger):
        - Reads the current default/champion version's `model_metadata.json` from GCS.
        - Registers EVERY floor-passing challenger under `parent_model` (v1, v2, v3...)
          for full auditability.
        - ONLY promotes (`is_default_version=True`, alias=`champion`) if no prior champion
          exists OR this challenger strictly improves `eval_mae_usd` over the current champion.
    """
    import json

    from google.cloud import aiplatform, storage

    aiplatform.init(project=project_id, location=region)
    artifact_uri = trained_model.uri

    Outputs = NamedTuple(
        "RegisterOutputs",
        [
            ("passed_floor_gate", bool),
            ("promoted_to_champion", bool),
            ("promotion_decision_reason", str),
            ("registered_model_resource", str),
            ("model_version_id", str),
            ("artifact_gcs_uri", str),
        ],
    )

    # --- Stage 1: Absolute Floor Guardrails ---
    floor_failures = []
    if mae_improvement_over_baseline_pct <= 0.0:
        floor_failures.append(
            f"did_not_beat_baseline({mae_improvement_over_baseline_pct:.2f}%)"
        )
    if eval_r2 < min_r2_threshold:
        floor_failures.append(f"r2({eval_r2:.4f})<min({min_r2_threshold})")
    if eval_mae_usd > max_mae_usd_threshold:
        floor_failures.append(f"mae({eval_mae_usd:.2f})>max({max_mae_usd_threshold:.2f})")
    if eval_rmse_usd > max_rmse_usd_threshold:
        floor_failures.append(f"rmse({eval_rmse_usd:.2f})>max({max_rmse_usd_threshold:.2f})")

    if floor_failures:
        reason = "BLOCKED_STAGE1_FLOOR_GATE: " + "; ".join(floor_failures)
        print(reason)
        return Outputs(False, False, reason, "NOT_REGISTERED", "NONE", artifact_uri)

    # --- Stage 2: Champion vs. Challenger Comparison ---
    existing = aiplatform.Model.list(
        filter=f'display_name="{model_display_name}"',
        project=project_id,
        location=region,
    )

    parent_model_name = None
    promote_to_champion = True
    decision_reason = "PROMOTED_FIRST_CHAMPION"

    if existing:
        champion_model = existing[0]  # Points to current `default` / champion version
        parent_model_name = champion_model.resource_name
        champion_uri = champion_model.uri.rstrip("/")

        # Read exact prior Champion MAE from its immutable GCS model_metadata.json
        assert champion_uri.startswith("gs://"), f"Unexpected champion URI: {champion_uri}"
        bucket_name, prefix = champion_uri[5:].split("/", 1)
        gcs_client = storage.Client(project=project_id)
        blob = gcs_client.bucket(bucket_name).blob(f"{prefix}/model_metadata.json")
        champion_meta = json.loads(blob.download_as_text(encoding="utf-8"))
        champion_mae = float(champion_meta["eval_metrics"]["eval_mae_usd"])
        champion_rmse = float(champion_meta["eval_metrics"]["eval_rmse_usd"])

        if eval_mae_usd < champion_mae:
            promote_to_champion = True
            decision_reason = (
                f"PROMOTED_NEW_CHAMPION: challenger_mae(${eval_mae_usd:,.2f}) < "
                f"prior_champion_v{champion_model.version_id}_mae(${champion_mae:,.2f}) "
                f"[prior_rmse=${champion_rmse:,.2f}, new_rmse=${eval_rmse_usd:,.2f}]"
            )
        else:
            promote_to_champion = False
            decision_reason = (
                f"REGISTERED_AS_NON_DEFAULT_CHALLENGER: challenger_mae(${eval_mae_usd:,.2f}) >= "
                f"champion_v{champion_model.version_id}_mae(${champion_mae:,.2f}); "
                "production remains pinned to current champion."
            )

    version_desc = (
        f"run={run_tag} | eval_mae=${eval_mae_usd:,.2f} | eval_rmse=${eval_rmse_usd:,.2f} | "
        f"eval_r2={eval_r2:.4f} | decision={decision_reason}"
    )

    upload_kwargs = {
        "display_name": model_display_name,
        "parent_model": parent_model_name,
        "artifact_uri": artifact_uri,
        "serving_container_image_uri": serving_container_image_uri,
        "is_default_version": promote_to_champion,
        "version_description": version_desc,
        "labels": {
            "project": "purdue-global-roi-demo",
            "model_family": "xgboost-log-target",
            "serving_mode": "cloud-run-zero-idle",
        },
        "sync": True,
    }
    if promote_to_champion:
        upload_kwargs["version_aliases"] = ["champion"]

    registered = aiplatform.Model.upload(**upload_kwargs)

    print(
        f"REGISTERED MODEL: {registered.resource_name} (version_id={registered.version_id}) | "
        f"promoted_to_champion={promote_to_champion} | {decision_reason}"
    )
    return Outputs(
        True,
        promote_to_champion,
        decision_reason,
        registered.resource_name,
        str(registered.version_id),
        artifact_uri,
    )


# ---------------------------------------------------------------------------
# Pipeline Definition (Compiles to Standard KFP v2 YAML)
# ---------------------------------------------------------------------------
@dsl.pipeline(
    name="skill-to-value-roi-xgboost-pipeline",
    description=(
        "Reproducible XGBoost training pipeline for Purdue Global Skill-to-Value ROI demo: "
        "leak-free OPEID6 split extraction -> log-target XGBoost -> 2-stage Champion/Challenger "
        "gate -> Vertex AI Model Registry (zero idle endpoint cost)."
    ),
)
def roi_training_pipeline(
    project_id: str,
    region: str,
    bq_dataset: str,
    model_display_name: str = "skill-to-value-roi-xgboost",
    run_tag: str = "v1",
    exclude_soft_anomalies_in_train: bool = False,
    n_estimators: int = 400,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: int = 5,
    reg_lambda: float = 1.0,
    random_seed: int = 42,
    min_r2_threshold: float = 0.50,
    max_mae_usd_threshold: float = 15000.0,
    max_rmse_usd_threshold: float = 30000.0,
):
    extract_task = extract_and_validate_splits(
        project_id=project_id,
        bq_dataset=bq_dataset,
        bq_region=region,
        exclude_soft_anomalies_in_train=exclude_soft_anomalies_in_train,
    )

    train_task = train_and_evaluate_xgboost(
        train_dataset=extract_task.outputs["train_dataset"],
        eval_dataset=extract_task.outputs["eval_dataset"],
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        random_seed=random_seed,
        run_tag=run_tag,
    )

    gate_and_register_model(
        project_id=project_id,
        region=region,
        model_display_name=model_display_name,
        serving_container_image_uri=VERTEX_PREBUILT_SKLEARN_IMAGE,
        run_tag=run_tag,
        eval_mae_usd=train_task.outputs["eval_mae_usd"],
        eval_rmse_usd=train_task.outputs["eval_rmse_usd"],
        eval_r2=train_task.outputs["eval_r2"],
        mae_improvement_over_baseline_pct=train_task.outputs["mae_improvement_over_baseline_pct"],
        min_r2_threshold=min_r2_threshold,
        max_mae_usd_threshold=max_mae_usd_threshold,
        max_rmse_usd_threshold=max_rmse_usd_threshold,
        trained_model=train_task.outputs["model_artifact"],
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint: Compile Locally & Submit to Vertex AI Pipelines + Experiments
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile and optionally submit the Vertex AI XGBoost training pipeline."
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit the compiled pipeline to Vertex AI Pipelines (otherwise compiles YAML only).",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Block and wait until the submitted Vertex AI Pipeline job finishes.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="skill-to-value-roi-xgboost",
        help="Vertex AI Experiment name (lowercase letters, digits, hyphens).",
    )
    parser.add_argument("--run-tag", type=str, default=None, help="Short label for this run.")
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--exclude-soft-anomalies",
        action="store_true",
        help="Experiment toggle: filter soft-flagged anomaly rows out of TRAIN only.",
    )
    parser.add_argument(
        "--disable-caching",
        action="store_true",
        help="Force fresh execution of all KFP steps instead of reusing cached outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()

    project_id = os.environ["PROJECT_ID"]
    region = os.environ["REGION"]
    bucket_name = os.environ["BUCKET_NAME"]
    bq_dataset = os.environ["BQ_DATASET"]
    pipeline_sa = f"{os.environ['PIPELINE_SA_NAME']}@{project_id}.iam.gserviceaccount.com"

    compiled_yaml = Path("pipeline/roi_training_pipeline.yaml")
    compiler.Compiler().compile(
        pipeline_func=roi_training_pipeline,
        package_path=str(compiled_yaml),
    )
    print(f"Compiled KFP v2 pipeline spec -> {compiled_yaml}")

    if not args.submit:
        print("Compile-only mode complete. Re-run with `--submit --wait` to execute on Vertex AI.")
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_tag = args.run_tag or f"depth{args.max_depth}-lr{str(args.learning_rate).replace('.', 'p')}-{timestamp}"
    job_id = f"roi-xgb-{timestamp}"

    aiplatform.init(project=project_id, location=region)

    job = aiplatform.PipelineJob(
        display_name=f"roi-xgb-{run_tag}",
        template_path=str(compiled_yaml),
        job_id=job_id,
        pipeline_root=f"gs://{bucket_name}/pipeline_root",
        parameter_values={
            "project_id": project_id,
            "region": region,
            "bq_dataset": bq_dataset,
            "run_tag": run_tag,
            "exclude_soft_anomalies_in_train": args.exclude_soft_anomalies,
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "learning_rate": args.learning_rate,
        },
        enable_caching=not args.disable_caching,
    )

    print(
        f"Submitting PipelineJob '{job_id}' as least-privilege SA '{pipeline_sa}' "
        f"under Vertex AI Experiment '{args.experiment_name}'..."
    )
    job.submit(
        service_account=pipeline_sa,
        experiment=args.experiment_name,
    )
    print(f"Vertex AI Pipeline Console URL: {job._dashboard_uri()}")

    if args.wait:
        print("Waiting for pipeline completion (typically ~3-5 minutes)...")
        job.wait()
        print(f"Pipeline finished with state: {job.state}")


if __name__ == "__main__":
    main()
