# Neo4j AuraDB: instance `researchos-v2`

AuraDB Free allows **one free instance per tenant** with a single database. If your original `researchoscv`
instance is a Free instance in the same tenant, create `researchos-v2` in a separate tenant/account (or use a paid
tier). Never reuse the `researchoscv` instance: the app refuses to start against it. Its name is fixed by Aura:
`neo4j` on older instances, the **instance ID** (e.g. `3a217b08`) on newer ones. Always copy `NEO4J_DATABASE`
(and `NEO4J_USERNAME`) from the downloaded credentials file. The instance name `researchos-v2` identifies it.

## Option A: console (recommended for the first instance)

1. Sign in at <https://console.neo4j.io>, then **New instance → AuraDB Free**.
2. Instance name: `researchos-v2`. Pick the region closest to the API (for Render Singapore or Atlas Mumbai,
   choose an Asia-Pacific region if offered).
3. **Download the credentials file now.** The generated password is shown only once.
4. Copy the values into the repository's git-ignored `.env` (never into `.env.example` or any committed file):

   ```
   NEO4J_URI=neo4j+s://<instance-id>.databases.neo4j.io
   NEO4J_USER=<NEO4J_USERNAME from the credentials file>
   NEO4J_PASSWORD=<generated password>
   NEO4J_DATABASE=<NEO4J_DATABASE from the credentials file: neo4j or the instance ID>
   NEO4J_INSTANCE_NAME=researchos-v2
   ```

   Then delete the downloaded credentials file, or move it into your password manager.

## Option B: `aura-cli` (optional, idempotent)

`infra/provision/aura.sh` does the same with the Aura CLI (`aura-cli`), using an Aura API client
(console → Account → API keys). It skips creation when an instance named `researchos-v2` already exists
and writes the new password straight into `.env`.

```bash
export AURA_CLIENT_ID=...  AURA_CLIENT_SECRET=...   # from the console; not stored in the repo
export AURA_TENANT_ID=...                            # aura-cli tenants list
infra/provision/aura.sh
```

## Bootstrap constraints and indexes

```bash
cd backend
python -m app.db.bootstrap --neo4j
```

Creates (idempotently) unique constraints on `Article.pmid`, `Chunk.chunk_id`, `Study.study_id` and
`id` on each entity label (Drug, Gene, Condition, Outcome, Biomarker, Population, Pathway), name indexes,
and the `entity_names` full-text index used to match question terms.

## Notes

- Only `neo4j+s://` (TLS) URIs are accepted for remote hosts; the app refuses plain `bolt://` except for
  local Docker hosts.
- AuraDB Free pauses after a period of inactivity. Resume it in the console before a demo; `/api/health`
  reports `neo4j: false` while it is paused, and retrieval falls back to hybrid search only.
- AuraDB Free node and relationship limits are ample for ~300 articles. The ingestion summary logs the
  node and relationship counts after each run.
