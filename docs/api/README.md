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
| **Lifecycle Pipeline & SSE** *(new)* | [pipeline.md](pipeline.md) | `GET /pipeline/profiles`, `GET /pipeline/profiles/{name}`, `GET /pipeline/plugins`, `GET /pipeline/plugins/{name}`, `GET /pipeline/schema`, `POST /jobs` (`pipeline_profile` / `pipeline_config`), `GET /jobs/{id}/events`, `GET /jobs/{id}/stages`, `GET /jobs/{id}/artifacts/{rel_path}` |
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

## Conversational Co-Investigation Quickstart (Summarize → Feedback → Continue / Finish)

```bash
# 1. Start a co-investigation job with per-iteration summaries (and optional peer review)
JOB_ID=$(curl -sS -X POST "$OPENSCIENTIST_URL/jobs" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "research_question": "Does treatment X reduce biomarker Y?",
    "investigation_mode": "coinvestigate",
    "max_iterations": 2,
    "pipeline_profile": "interactive_review"
  }' | jq -r '.id')

# 2. Stream SSE events (watch for knowledge_updated, stage_completed, and awaiting_feedback)
curl -N -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/events"

# 3. Once awaiting_feedback arrives, fetch the iteration summary and generated plots
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/iteration_summary/iter_1/summary.md"

# 4. Continue with feedback (auto-extends max_iterations up to admin cap when at horizon)
curl -sS -X POST "$OPENSCIENTIST_URL/jobs/$JOB_ID/feedback" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"action": "continue", "feedback": "Stratify by age > 60 and check confounders."}' | jq

# 5. When ready to wrap up after any iteration, conclude and write final_report.md
curl -sS -X POST "$OPENSCIENTIST_URL/jobs/$JOB_ID/feedback" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"action": "finish", "feedback": "Highlight the subgroup analysis in the summary."}' | jq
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
