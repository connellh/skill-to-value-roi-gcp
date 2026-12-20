#!/usr/bin/env bash
set -euo pipefail

source .env

echo "==> 1. Quarantine reconciliation (every rejected row accounted for)"
bq query --use_legacy_sql=false --location="$REGION" "
  SELECT source_dataset, quarantine_category, COUNT(*) AS row_count
  FROM \`${}.${}.scorecard_quarantine\`
  GROUP BY source_dataset, quarantine_category
  ORDER BY source_dataset, row_count DESC;
"

echo "==> 2. Split ratios, multi-campus rollups, \$0 debt preservation & soft anomaly flags"
bq query --use_legacy_sql=false --location="$REGION" "
  SELECT
    dataset_split,
    COUNT(DISTINCT opeid6) AS unique_institutions,
    COUNT(*) AS unique_programs,
    COUNTIF(campus_count > 1) AS multi_campus_programs,
    COUNTIF(debt_is_zero) AS zero_debt_programs,
    COUNTIF(has_anomaly_flag) AS soft_flagged_programs
  FROM \`${}.${}.scorecard_programs_clean\`
  GROUP BY dataset_split
  ORDER BY dataset_split;
"

echo "==> 2b. Hard zero-leakage check (UPPERCASE TRAIN vs EVAL)"
bq query --use_legacy_sql=false --location="$REGION" "
  SELECT COUNT(*) AS overlapping_opeid6
  FROM (
    SELECT DISTINCT opeid6 FROM \`${}.${}.scorecard_programs_clean\` WHERE dataset_split = 'TRAIN'
    INTERSECT DISTINCT
    SELECT DISTINCT opeid6 FROM \`${}.${}.scorecard_programs_clean\` WHERE dataset_split = 'EVAL'
  );
"

echo "==> 3. Synthetic cross-institution partner walkthrough (joined with sidecar manifest)"
bq query --use_legacy_sql=false --location="$REGION" "
  SELECT
    m.institution_id,
    COALESCE(CAST(p.has_anomaly_flag AS STRING), 'QUARANTINED') AS status_flag,
    COALESCE(p.anomaly_flags, q.quarantine_reason) AS pipeline_outcome,
    m.demo_scenario_note
  FROM \`${}.${}.synthetic_partner_manifest\` m
  LEFT JOIN \`${}.${}.synthetic_partner_demo\` p
    ON m.institution_id = p.institution_id
  LEFT JOIN \`${}.${}.scorecard_quarantine\` q
    ON m.institution_id = q.institution_id AND q.source_dataset = 'synthetic_partner_demo'
  ORDER BY m.institution_id;
"
