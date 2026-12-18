#!/usr/bin/env bash
# Optional: create the AuraDB Free instance `researchos-v2` with aura-cli and write its credentials to .env.
# Idempotent: skips creation when an instance with that name exists (its password cannot be read back).
# Needs: aura-cli (https://neo4j.com/docs/aura/aura-cli/), jq, and AURA_CLIENT_ID / AURA_CLIENT_SECRET /
# AURA_TENANT_ID in the environment. Optional: AURA_REGION (default asia-south1), AURA_CLOUD (default gcp).
set -euo pipefail
# Aura allows one Free instance per tenant: if the original researchoscv instance is Free in the same tenant,
# use a separate tenant/account for researchos-v2 (or a paid tier). Never point researchos-v2 at researchoscv.
NAME=researchos-v2
ENV_FILE="${ENV_FILE:-$(cd "$(dirname "$0")/../.." && pwd)/.env}"
: "${AURA_CLIENT_ID:?}" "${AURA_CLIENT_SECRET:?}" "${AURA_TENANT_ID:?}"
command -v aura-cli >/dev/null || { echo "aura-cli not found"; exit 1; }

aura-cli credential add --name "$NAME" --client-id "$AURA_CLIENT_ID" --client-secret "$AURA_CLIENT_SECRET" >/dev/null 2>&1 || true
aura-cli credential use "$NAME" >/dev/null

if aura-cli instance list --output json | jq -e --arg n "$NAME" '.[] | select(.name==$n)' >/dev/null; then
  echo "instance $NAME exists; credentials were shown only at creation. Use the values saved in .env."
  exit 0
fi

OUT=$(aura-cli instance create --name "$NAME" --type free-db --tenant-id "$AURA_TENANT_ID" \
  --cloud-provider "${AURA_CLOUD:-gcp}" --region "${AURA_REGION:-asia-south1}" --output json)
URI=$(jq -r '.connection_url' <<<"$OUT")
USER=$(jq -r '.username' <<<"$OUT")
PASS=$(jq -r '.password' <<<"$OUT")

touch "$ENV_FILE" && chmod 600 "$ENV_FILE"
tmp=$(mktemp)
grep -v -E '^(NEO4J_URI|NEO4J_USER|NEO4J_PASSWORD|NEO4J_DATABASE|NEO4J_INSTANCE_NAME)=' "$ENV_FILE" > "$tmp" || true
{ cat "$tmp"; echo "NEO4J_URI=$URI"; echo "NEO4J_USER=$USER"; echo "NEO4J_PASSWORD=$PASS";
  echo "NEO4J_DATABASE=neo4j"; echo "NEO4J_INSTANCE_NAME=$NAME"; } > "$ENV_FILE"
rm -f "$tmp"
unset PASS OUT
echo "created $NAME; credentials written to $ENV_FILE. Wait until the instance is running, then:"
echo "  cd backend && python -m app.db.bootstrap --neo4j"
