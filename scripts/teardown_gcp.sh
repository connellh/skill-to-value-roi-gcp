#!/usr/bin/env bash
# ------------------------------------------------------------------------------
# teardown_gcp.sh
# Cleans up billable/stored resources inside the project so idle cost = $0.00.
# Pass --nuke-project to schedule full GCP project deletion (permanent after 30d).
# ------------------------------------------------------------------------------
set -euo pipefail

if [[ ! -f .env ]]; then
  echo "ERROR: .env file not found."
  exit 1
fi
source .env

echo "==> Checking project: ${PROJECT_ID}"
gcloud config set project "${PROJECT_ID}"

echo "==> 1. Deleting Cloud Run service (if deployed)..."
gcloud run services delete "${SERVICE_NAME}" \
  --region="${REGION}" --quiet 2>/dev/null || echo "    No Cloud Run service found."

echo "==> 2. Checking for any accidental Vertex AI Endpoints (biggest cost risk!)..."
ENDPOINTS=$(gcloud ai endpoints list --region="${REGION}" --format="value(name)" 2>/dev/null || true)
if [[ -n "${ENDPOINTS}" ]]; then
  for EP in ${ENDPOINTS}; do
    echo "    Found endpoint ${EP} — undeploying models & deleting..."
    gcloud ai endpoints delete "${EP}" --region="${REGION}" --quiet || true
  done
else
  echo "    Good: zero Vertex AI Endpoints running."
fi

echo "==> 3. Deleting Artifact Registry repo (container images)..."
gcloud artifacts repositories delete "${AR_REPO}" \
  --location="${REGION}" --quiet 2>/dev/null || echo "    No Artifact Registry repo found."

echo "==> 4. Deleting BigQuery dataset (if created)..."
bq rm -r -f -d "${PROJECT_ID}:${BQ_DATASET}" 2>/dev/null || echo "    No BigQuery dataset found."

echo "==> 5. Deleting GCS bucket & all artifacts..."
gcloud storage rm -r "gs://${BUCKET_NAME}" 2>/dev/null || echo "    No GCS bucket found."

if [[ "${1:-}" == "--nuke-project" ]]; then
  echo "==> NUCLEAR OPTION: Deleting entire GCP project ${PROJECT_ID}..."
  gcloud projects delete "${PROJECT_ID}" --quiet
  echo "    Project scheduled for deletion. All billing stops immediately."
else
  echo ""
  echo "Teardown complete. Project '${PROJECT_ID}' remains empty (idle cost = $0)."
  echo "To permanently delete the entire project later, run:"
  echo "  ./scripts/teardown_gcp.sh --nuke-project"
fi
