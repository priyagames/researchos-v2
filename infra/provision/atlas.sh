#!/usr/bin/env bash
# Provision MongoDB Atlas for ResearchOS v2: project + M0 cluster `researchos-v2`, database `researchos_v2`,
# app user `researchos_v2_app`, IP access list. A NEW project, separate from the original researchoscv one.
# Idempotent: every step checks first and skips what already exists.
#
# Prerequisites (done by a human): `atlas auth login`; jq installed.
# Inputs (environment, never arguments, so they stay out of shell history):
#   MONGO_APP_PASSWORD  password for researchos_v2_app (generate one: openssl rand -base64 24 | tr -d '/+=')
#   DEV_IP              your workstation's public IP (e.g. "$(curl -s https://checkip.amazonaws.com)")
#   ALLOW_IPS           optional, space-separated extra IPs/CIDRs, e.g. Render's outbound IP ranges
#                       (Render Dashboard -> researchos-v2-api -> Connect -> Outbound). Never 0.0.0.0/0.
#   ATLAS_REGION        optional, default AP_SOUTH_1 (Mumbai); if M0 is not offered there, use the nearest M0 region
#   ATLAS_PROVIDER      optional, default AWS
#   ENV_FILE            optional, default ../../.env (git-ignored); MONGODB_URI is written there
set -euo pipefail

NAME=researchos-v2
DB=researchos_v2
APP_USER=researchos_v2_app
REGION="${ATLAS_REGION:-AP_SOUTH_1}"
PROVIDER="${ATLAS_PROVIDER:-AWS}"
ENV_FILE="${ENV_FILE:-$(cd "$(dirname "$0")/../.." && pwd)/.env}"

: "${MONGO_APP_PASSWORD:?set MONGO_APP_PASSWORD}"
: "${DEV_IP:?set DEV_IP}"
command -v atlas >/dev/null || { echo "Atlas CLI not found: https://www.mongodb.com/docs/atlas/cli/"; exit 1; }
command -v jq >/dev/null || { echo "jq not found"; exit 1; }

for ip in $DEV_IP ${ALLOW_IPS:-}; do
  if [[ "$ip" == "0.0.0.0/0" || "$ip" == "0.0.0.0" ]]; then echo "refusing to open the cluster to 0.0.0.0/0"; exit 1; fi
done

echo "== project"
PROJECT_ID=$(atlas projects list --output json | jq -r --arg n "$NAME" '.results[] | select(.name==$n) | .id')
if [[ -z "$PROJECT_ID" ]]; then
  atlas projects create "$NAME" --output json >/dev/null
  PROJECT_ID=$(atlas projects list --output json | jq -r --arg n "$NAME" '.results[] | select(.name==$n) | .id')
  echo "created project $NAME ($PROJECT_ID)"
else
  echo "project $NAME exists ($PROJECT_ID)"
fi

echo "== cluster"
if atlas clusters describe "$NAME" --projectId "$PROJECT_ID" >/dev/null 2>&1; then
  echo "cluster $NAME exists"
else
  atlas clusters create "$NAME" --projectId "$PROJECT_ID" --provider "$PROVIDER" --region "$REGION" --tier M0
  echo "waiting for cluster $NAME ..."
fi
atlas clusters watch "$NAME" --projectId "$PROJECT_ID"

echo "== database user (readWrite on $DB only)"
if atlas dbusers describe "$APP_USER" --projectId "$PROJECT_ID" >/dev/null 2>&1; then
  echo "user $APP_USER exists (password unchanged; rotate with: atlas dbusers update $APP_USER --password ...)"
else
  atlas dbusers create --username "$APP_USER" --password "$MONGO_APP_PASSWORD" \
    --role "readWrite@$DB" --projectId "$PROJECT_ID" >/dev/null
  echo "created $APP_USER"
fi

echo "== IP access list"
EXISTING=$(atlas accessLists list --projectId "$PROJECT_ID" --output json | jq -r '.results[] | (.ipAddress // .cidrBlock)')
for ip in $DEV_IP ${ALLOW_IPS:-}; do
  bare="${ip%/32}"
  if grep -qxF "$ip" <<<"$EXISTING" || grep -qxF "$bare" <<<"$EXISTING" || grep -qxF "$bare/32" <<<"$EXISTING"; then
    echo "  $ip already allowed"
  elif [[ "$ip" == */* ]]; then
    atlas accessLists create "$ip" --type cidrBlock --projectId "$PROJECT_ID" --comment "$NAME" >/dev/null && echo "  added $ip"
  else
    atlas accessLists create "$ip" --type ipAddress --projectId "$PROJECT_ID" --comment "$NAME" >/dev/null && echo "  added $ip"
  fi
done

echo "== connection string"
SRV=$(atlas clusters connectionStrings describe "$NAME" --projectId "$PROJECT_ID" --output json | jq -r '.standardSrv')
HOST="${SRV#mongodb+srv://}"
ENC_PW=$(jq -rn --arg v "$MONGO_APP_PASSWORD" '$v|@uri')
URI="mongodb+srv://${APP_USER}:${ENC_PW}@${HOST%/}/?retryWrites=true&w=majority&appName=${NAME}"

touch "$ENV_FILE" && chmod 600 "$ENV_FILE"
grep -q '^\.env$' "$(dirname "$ENV_FILE")/.gitignore" 2>/dev/null || echo "WARNING: make sure .env is git-ignored"
tmp=$(mktemp)
grep -v -E '^(MONGODB_URI|MONGODB_DB)=' "$ENV_FILE" > "$tmp" || true
{ cat "$tmp"; echo "MONGODB_URI=$URI"; echo "MONGODB_DB=$DB"; } > "$ENV_FILE"
rm -f "$tmp"
echo "wrote MONGODB_URI and MONGODB_DB to $ENV_FILE (password not printed)"
echo "next: cd backend && python -m app.db.bootstrap --wait"
