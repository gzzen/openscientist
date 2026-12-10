# OpenScientist REST API (`v1`)

Base URL (local Docker default): `http://localhost:8080/api/v1`

OpenAPI / Swagger UI is also served live by FastAPI at `/docs` (when enabled).

## Authentication

All endpoints except `/api/v1/health` require a Bearer API key in `name:secret` format:

```bash
export OPENSCIENTIST_URL="http://localhost:8080/api/v1"
export OPENSCIENTIST_API_KEY="my-key:0123456789abcdef..."
```

Send it in every request header:

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" "$OPENSCIENTIST_URL/jobs"
```

Create your first API key from the web UI under **Settings → API Keys**, or programmatically via [`POST /api/v1/keys`](keys-shares-skills.md#api-keys).

## Health Check

`GET /api/v1/health` (unauthenticated, rate-limited to `10/minute`)

```bash
curl "$OPENSCIENTIST_URL/health"
```

```json
{
  "status": "ok",
  "version": "v1",
  "api": "openscientist"
}
```

## Endpoint Index

| Area | Doc | Endpoints |
| --- | --- | --- |
| **Jobs** | [jobs.md](jobs.md) | `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/status`, `GET /jobs/{id}/knowledge`, `GET /jobs/{id}/actions`, `POST /jobs/{id}/feedback`, `POST /jobs/{id}/cancel`, `PUT /jobs/{id}/visibility`, `GET /jobs/{id}/report`, `GET /jobs/{id}/artifacts` |
| **Lifecycle Pipeline & SSE** *(new)* | [pipeline.md](pipeline.md) | `POST /jobs` (`pipeline_profile` / `pipeline_config`), `GET /jobs/{id}/events`, `GET /jobs/{id}/stages`, `GET /jobs/{id}/artifacts/{rel_path}` |
| **API Keys, Shares & Skills** | [keys-shares-skills.md](keys-shares-skills.md) | `/keys/*`, `/shares/*`, `/skills/*` |

## End-to-End Quickstart (Review → Revise → Diff)

```bash
# 1. Start a job with the strict_review pipeline profile
JOB_ID=$(curl -sS -X POST "$OPENSCIENTIST_URL/jobs" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "research_question": "Does pathway X regulate phenotype Y?",
    "max_iterations": 2,
    "pipeline_profile": "strict_review"
  }' | jq -r '.id')

# 2. Stream live lifecycle events (SSE) until completion
curl -N -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/events"

# 3. Inspect structured stage verdicts, revision rounds, and report versions
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/stages" | jq

# 4. Fetch pre-revision vs. post-revision reports and review critiques
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/reports/report_v0.md" -o report_v0.md
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/reports/report_v1.md" -o report_v1.md
diff -u report_v0.md report_v1.md
```

## Common Error Codes

| Status | Meaning |
| --- | --- |
| `400` | Validation/business rule error (e.g. invalid `pipeline_config`, invalid `Last-Event-ID`, report requested before completion) |
| `401` | Missing, malformed, or revoked Bearer API key |
| `403` | Authenticated user lacks permission (e.g. account pending approval, non-owner attempting cancel/share) |
| `404` | Resource not found, access denied by RLS, or disallowed/symlinked artifact path |
| `409` | Job state conflict (e.g. submitting feedback when the job is not `awaiting_feedback`) |
| `413` | Uploaded file or request exceeds size or file-count limits |
| `422` | JSON/form schema validation error |
