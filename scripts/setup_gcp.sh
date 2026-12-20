#!/usr/bin/env bash
# ------------------------------------------------------------------------------
# setup_gcp.sh
# Reproducibly provisions an isolated GCP project, gross-spend budget alerts,
# required APIs, storage, Artifact Registry, and least-privilege IAM roles.
# Target budget: <= $1/week (Free Trial safe, zero idle compute).
# ------------------------------------------------------------------------------
set -euo pipefail

if [[ ! -f .env ]]; then
  echo "ERROR: .env file not found. Create it from Milestone 1 instructions first."
  exit 1
fi
source .env

if [[ "${BILLING_ACCOUNT}" == "REPLACE_WITH_YOUR_BILLING_ACCOUNT_ID" ]]; then
  echo "ERROR: Set BILLING_ACCOUNT in .env before running."
  exit 1
fi

PIPELINE_SA_EMAIL="${PIPELINE_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
API_SA_EMAIL="${API_SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> 1. Creating GCP project: ${PROJECT_ID}"
if ! gcloud projects describe "${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud projects create "${PROJECT_ID}" --name="Skill-to-Value ROI Demo"
fi
gcloud config set project "${PROJECT_ID}"
gcloud auth application-default set-quota-project "${PROJECT_ID}" >/dev/null 2>&1 || true

echo "==> 2. Linking billing account: ${BILLING_ACCOUNT}"
gcloud billing projects link "${PROJECT_ID}" --billing-account="${BILLING_ACCOUNT}"

echo "==> 3. Enabling required APIs (takes ~1-2 minutes)..."
gcloud services enable \
  billingbudgets.googleapis.com \
  bigquery.googleapis.com \
  storage.googleapis.com \
  aiplatform.googleapis.com \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  logging.googleapis.com \
  iam.googleapis.com

echo "==> 4. Creating \$5/month GROSS-SPEND budget alert (alerts at \$1, \$2.50, \$4, \$5)..."
# exclude-all-credits ensures alerts fire on gross usage even during the Free Trial.
EXISTING_BUDGET=$(gcloud billing budgets list \
  --billing-account="${BILLING_ACCOUNT}" \
  --filter="displayName='ROI-Demo-5USD-Gross-Alert'" \
  --format="value(name)" 2>/dev/null || true)

if [[ -z "${EXISTING_BUDGET}" ]]; then
  gcloud billing budgets create \
    --billing-account="${BILLING_ACCOUNT}" \
    --display-name="ROI-Demo-5USD-Gross-Alert" \
    --budget-amount=5USD \
    --filter-projects="projects/${PROJECT_ID}" \
    --credit-types-treatment=exclude-all-credits \
    --threshold-rule=percent=0.20,basis=current-spend \
    --threshold-rule=percent=0.50,basis=current-spend \
    --threshold-rule=percent=0.80,basis=current-spend \
    --threshold-rule=percent=1.00,basis=current-spend \
    --threshold-rule=percent=1.00,basis=forecasted-spend
else
  echo "    Budget alert already exists: ${EXISTING_BUDGET}"
fi

echo "==> 5. Creating regional GCS bucket (us-central1) with uniform access..."
if ! gcloud storage buckets describe "gs://${BUCKET_NAME}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
fi

echo "==> 6. Creating Artifact Registry repository for Cloud Run containers..."
if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="Docker images for Skill-to-Value ROI Prediction API"
fi

echo "==> 7. Creating least-privilege Service Accounts..."
# 7a. ML Pipeline Service Account (runs Vertex AI Pipelines, reads BQ, writes models)
if ! gcloud iam service-accounts describe "${PIPELINE_SA_EMAIL}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${PIPELINE_SA_NAME}" \
    --display-name="Vertex AI ML Pipeline SA (Least Privilege)"
fi

for ROLE in \
  "roles/aiplatform.user" \
  "roles/bigquery.dataViewer" \
  "roles/bigquery.jobUser" \
  "roles/storage.objectAdmin" \
  "roles/logging.logWriter"
do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${PIPELINE_SA_EMAIL}" \
    --role="${ROLE}" \
    --quiet >/dev/null
done

# 7b. Prediction API Service Account (Cloud Run runtime: NO BigQuery write/read, NO training)
if ! gcloud iam service-accounts describe "${API_SA_EMAIL}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${API_SA_NAME}" \
    --display-name="Cloud Run ROI Prediction API SA (Least Privilege)"
fi

for ROLE in \
  "roles/aiplatform.user" \
  "roles/storage.objectViewer" \
  "roles/logging.logWriter"
do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${API_SA_EMAIL}" \
    --role="${ROLE}" \
    --quiet >/dev/null
done

echo ""
echo "========================================================================="
echo "GCP Foundation Ready!"
echo "  Project ID:        ${PROJECT_ID}"
echo "  Region:            ${REGION}"
echo "  GCS Bucket:        gs://${BUCKET_NAME}"
echo "  Pipeline SA:       ${PIPELINE_SA_EMAIL}"
echo "  API Runtime SA:    ${API_SA_EMAIL}"
echo "  Budget Alert:      \$5/mo gross spend (alerts start at \$1.00)"
echo "========================================================================="
