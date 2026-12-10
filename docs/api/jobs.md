# Jobs API

All endpoints below are prefixed with `/api/v1/jobs` and require `Authorization: Bearer <name:secret>`.

---

## Create a Job

`POST /api/v1/jobs` → `201 Created`

Accepts either `application/json` (literature/computational jobs) or `multipart/form-data` (jobs with uploaded `data_files`).

### Request Fields

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `research_question` | `string` *(required)* | — | Primary scientific question driving discovery |
| `short_title` | `string \| null` | `null` | Display label (max 100 chars) |
| `description` | `string \| null` | `null` | Additional scientist context |
| `max_iterations` | `int \| null` | `min(5, admin_cap)` | Maximum primary discovery iterations (`>= 1`, capped by admin setting) |
| `use_hypotheses` | `bool` | `false` | Enable hypothesis tracking tools |
| `investigation_mode` | `"autonomous" \| "coinvestigate"` | `"autonomous"` | Pause for feedback between iterations when `"coinvestigate"` |
| `pdb_code` | `string \| null` | `null` | Optional PDB ID (max 10 chars) |
| `space_group` | `string \| null` | `null` | Optional crystal space group (max 50 chars) |
| `pipeline_profile` *(new)* | `"stock" \| "review" \| "strict_review" \| null` | `null` | Named lifecycle pipeline preset (see [pipeline.md](pipeline.md)) |
| `pipeline_config` *(new)* | `object \| null` | `null` | Validated pipeline/plugin overrides (JSON string in multipart forms) |
| `data_files` | `file[]` | `[]` | Uploaded files (multipart only; also accepts `data_files[]`) |

### Example: JSON with Pipeline Profile & Model Override

```bash
curl -X POST "$OPENSCIENTIST_URL/jobs" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "short_title": "Kinase pathway screen",
    "research_question": "Which kinases drive resistance in treated samples?",
    "max_iterations": 3,
    "use_hypotheses": true,
    "pipeline_profile": "strict_review",
    "pipeline_config": {
      "pipeline": {"max_revision_rounds": 2, "max_revision_iterations": 2},
      "plugins": [
        {
          "name": "review_agent",
          "config": {"model": "deepseek-v4-pro"}
        }
      ]
    }
  }'
```

### Example: Multipart Upload with Data Files

```bash
curl -X POST "$OPENSCIENTIST_URL/jobs" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -F "research_question=Analyze differential expression between treated and control" \
  -F "max_iterations=3" \
  -F "pipeline_profile=review" \
  -F 'pipeline_config={"pipeline":{"max_revision_rounds":1}}' \
  -F "data_files=@counts.csv" \
  -F "data_files=@metadata.tsv"
```

### Response (`201 Created`)

```json
{
  "id": "01933e34-8f6e-7890-abcd-ef1234567890",
  "research_question": "Which kinases drive resistance in treated samples?",
  "short_title": "Kinase pathway screen",
  "description": null,
  "status": "pending",
  "created_at": "2026-12-09T08:00:00Z",
  "updated_at": "2026-12-09T08:00:00Z",
  "max_iterations": 3,
  "current_iteration": 0,
  "pdb_code": null,
  "space_group": null,
  "queue_reason": null,
  "stop_note": null,
  "is_public": false
}
```

---

## List Jobs

`GET /api/v1/jobs`

Lists jobs owned by the authenticated user (newest first).

| Query Param | Type | Default | Description |
| --- | --- | --- | --- |
| `status` | `string` | `null` | Filter by status (`pending`, `queued`, `running`, `awaiting_feedback`, `generating_report`, `completed`, `failed`, `cancelled`) |
| `limit` | `int` | `100` | Page size (`1..1000`) |
| `offset` | `int` | `0` | Pagination offset (`>= 0`) |

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs?status=completed&limit=10&offset=0"
```

---

## Get Job Details

`GET /api/v1/jobs/{job_id}`

Returns full job metadata (`JobDetailResponse`), including `investigation_mode`, `result_summary`, `error_message`, and `version_info`. Accessible to the owner, shared recipients, or any signed-in user when `is_public=true`.

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID"
```

---

## Get Job Status

`GET /api/v1/jobs/{job_id}/status`

Lightweight polling response (`id`, `status`, `current_iteration`, `max_iterations`, `error_message`, `queue_reason`, `stop_note`).

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/status"
```

---

## Cancel a Job

`POST /api/v1/jobs/{job_id}/cancel` → `204 No Content`

Owner-only. Stops an active job at the next checkpoint. Returns `400` if the job is already terminal.

```bash
curl -X POST -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/cancel"
```

---

## Update Job Visibility

`PUT /api/v1/jobs/{job_id}/visibility`

Owner-only. Makes a job readable by any signed-in user (`is_public: true`) or private again (`is_public: false`). Public viewers do not receive uploaded `data/` files, `previews/`, or raw transcripts/logs.

```bash
curl -X PUT "$OPENSCIENTIST_URL/jobs/$JOB_ID/visibility" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"is_public": true}'
```

---

## Download Final Report

`GET /api/v1/jobs/{job_id}/report`

Downloads the latest compiled report (PDF if available, otherwise Markdown) for a `completed` job. When revision rounds ran, this always serves the latest post-revision report (`final_report.md` / `final_report.pdf`).

```bash
curl -L -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/report" -o final_report.pdf
```

---

## Download All Artifacts (ZIP)

`GET /api/v1/jobs/{job_id}/artifacts`

Streams a ZIP archive of job artifacts (including `final_report.md`, `events.jsonl`, `stages/reports/report_v*.md`, `stages/<plugin>/round_*/`, and plots). For non-owner public viewers, `data/`, `previews/`, and raw transcripts/logs are withheld.

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts" -o artifacts.zip
```

For fetching individual files (e.g. a single review `.md` file or `report_v0.md`), see [`GET /api/v1/jobs/{job_id}/artifacts/{rel_path}`](pipeline.md#get-single-artifact-file).
