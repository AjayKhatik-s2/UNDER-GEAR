#!/usr/bin/env bash
# Copy finished results to a Cloud Storage bucket. Never deletes anything in the bucket.
# Usage: bash scripts/sync_to_gcs.sh TRAIN_001 gs://my-bucket/undergear
set -euo pipefail

TRAIN="${1:?train id}"
DEST="${2:?gs:// destination}"
SRC="${UNDERGEAR_DATA_ROOT:?source env.sh first}/output/$TRAIN"
[[ "$DEST" == gs://* ]] || { echo "destination must start with gs://" >&2; exit 1; }
[[ -f "$SRC/processing_manifest.json" ]] || { echo "no finished run in $SRC" >&2; exit 1; }
gcloud storage rsync --recursive --exclude='^intermediate/.*' "$SRC" "${DEST%/}/$TRAIN"
