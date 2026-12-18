# Provisioning researchos-v2

researchos-v2 runs on **new** instances, separate from the original `researchoscv` ones. The app refuses to start
if any MongoDB or Neo4j setting contains `researchoscv`. Scripts read secrets from the environment and write them
only to the repository's git-ignored `.env`. Every step is idempotent: re-running skips what exists.

| Resource | Name | How |
|---|---|---|
| Atlas project / cluster | `researchos-v2` (M0, AWS AP_SOUTH_1) | `atlas.sh` |
| Atlas database | `researchos_v2` | `atlas.sh` |
| Atlas app user | `researchos_v2_app`, `readWrite` on `researchos_v2` only | `atlas.sh` |
| Neo4j AuraDB instance | `researchos-v2` | `neo4j.md` (console) or `aura.sh` |
| Render service | `researchos-v2-api` (one web service; no models service) | `render.yaml` Blueprint |

## 1. MongoDB Atlas

```bash
atlas auth login                                   # once, interactive
export MONGO_APP_PASSWORD="$(openssl rand -base64 24 | tr -d '/+=')"
export DEV_IP="$(curl -s https://checkip.amazonaws.com)"
infra/provision/atlas.sh                            # writes MONGODB_URI and MONGODB_DB to ./.env
```

Or in the Atlas UI: create a new project `researchos-v2`, an M0 cluster `researchos-v2`, a database user with
`readWrite` on `researchos_v2`, and add your IP. Put the connection string in `.env` as `MONGODB_URI` and set
`MONGODB_DB=researchos_v2`. If M0 is not offered in `AP_SOUTH_1`, set `ATLAS_REGION` to the nearest region that has it.

## 2. Neo4j AuraDB

Follow [neo4j.md](neo4j.md). Aura allows **one Free instance per tenant**: if the original `researchoscv` instance
is a Free instance in the same tenant, create researchos-v2 in another tenant/account or on a paid tier.
Save the password into `.env` straight away; it is shown only once.

## 3. Bootstrap collections, indexes and constraints

```bash
cd backend && pip install -e ".[pdf]"
python -m app.db.bootstrap --all --wait     # Atlas vector index `chunk_vec` with 768 dims (EMBED_DIM)
```

## 4. Render

1. Render Dashboard → **New → Blueprint** → this repository. Enter the `sync: false` values (Atlas URI,
   Neo4j URI/user/password/database, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `LANGSMITH_API_KEY`).
2. After the first deploy, copy the API service's **outbound IP ranges** (service → Connect → Outbound) and
   add them to Atlas: `ALLOW_IPS="<range1> <range2>" infra/provision/atlas.sh`.
3. Render Shell on `researchos-v2-api`: `python -m app.db.bootstrap --all --wait`.
4. Open `https://<api>.onrender.com/ingest` (password: `DASHBOARD_PASSWORD` in the Environment tab) and upload PDFs.

## Local development

Point `.env` at the instances above and run the app directly:

```bash
cd backend && uvicorn app.api.main:app --reload
```

There are no local models: the LLM, embeddings and reranking are API calls, so nothing else needs to be started.
