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
| `pipeline_profile` *(new)* | `"stock" \| "review" \| "strict_review" \| "interactive" \| "interactive_review" \| null` | `null` | Named lifecycle pipeline preset (discoverable via `GET /api/v1/pipeline/profiles`; see [pipeline.md](pipeline.md)) |
| `pipeline_config` *(new)* | `object \| null` | `null` | Validated pipeline/plugin overrides (JSON string in multipart forms; schemas discoverable via `GET /api/v1/pipeline/schema` and `GET /api/v1/pipeline/plugins`) |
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

---

## Get Job Knowledge State

`GET /api/v1/jobs/{job_id}/knowledge`

Returns the structured discovery data shown in the web UI's iteration cards: per-iteration summaries, hypotheses, findings (with validated citations), retrieved literature, literature search queries, visualizations (with downloadable `artifact_url`s), feedback history, and per-iteration `action_counts`.

| Query parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `iteration` | integer (`>= 1`) | *(all)* | Filter all collections to a single iteration |
| `include_actions` | boolean | `false` | Embed analysis log actions directly in the response |
| `actions_limit` | integer (`1..500`) | `200` | Max actions embedded when `include_actions=true` |
| `output_chars` | integer (`0..50000`) | `2000` | Max characters per action output when `include_actions=true` (`0` omits output) |

```bash
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/knowledge" | jq
```

Filter to a single iteration with embedded actions:

```bash
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/knowledge?iteration=1&include_actions=true" | jq
```

Example response (`200 OK`):

```json
{
  "job_id": "7eae15c9-30f7-44b5-98f2-e95d340eac94",
  "status": "completed",
  "current_iteration": 2,
  "max_iterations": 2,
  "agent_status": "Completed analysis",
  "agent_status_updated_at": "2026-12-10T01:12:00+00:00",
  "consensus_answer": null,
  "data_summary": {
    "files": ["cohort.csv"],
    "file_type": "csv",
    "file_size_mb": 1.25
  },
  "iteration_summaries": [
    {
      "iteration": 1,
      "strapline": "Primary effect confirmed",
      "summary": "Tested baseline hypothesis and confirmed primary effect.",
      "created_at": "2026-12-10T01:05:12+00:00"
    }
  ],
  "hypotheses": [
    {
      "id": "H001",
      "iteration_proposed": 1,
      "statement": "Treatment X lowers Y by >20%",
      "status": "supported",
      "proposed_by": "agent",
      "tested_at_iteration": null,
      "test_code": null,
      "result": { "p_value": 0.002 },
      "spawned_hypotheses": []
    }
  ],
  "findings": [
    {
      "id": "F001",
      "iteration_discovered": 1,
      "title": "Significant reduction in Y",
      "evidence": "Mean difference -24.3% (p=0.002)",
      "supporting_hypotheses": ["H001"],
      "literature_support": ["12345678"],
      "plots": ["provenance/plot_iter1.png"],
      "biological_interpretation": "",
      "citations": [
        {
          "pmid": "12345678",
          "snippet": "lowers biomarker Y in clinical cohorts",
          "validation_status": "verified"
        }
      ]
    }
  ],
  "literature": [
    {
      "id": "L001",
      "pmid": "12345678",
      "title": "Biomarker Y modulation by X",
      "abstract": "Treatment X consistently lowers biomarker Y in clinical cohorts.",
      "relevance_to": [],
      "retrieved_at_iteration": 1,
      "search_query": "treatment X biomarker Y"
    }
  ],
  "literature_searches": [
    {
      "iteration": 1,
      "timestamp": "2026-12-10T01:02:10+00:00",
      "query": "treatment X biomarker Y",
      "results_count": 1,
      "description": "Searched PubMed for treatment X and biomarker Y"
    }
  ],
  "visualizations": [
    {
      "filename": "plot_iter1.png",
      "path": "provenance/plot_iter1.png",
      "title": "Plot Iter1",
      "iteration": 1,
      "description": "Distribution of biomarker Y by arm",
      "code": "plt.boxplot(df)",
      "artifact_url": "/api/v1/jobs/7eae15c9-30f7-44b5-98f2-e95d340eac94/artifacts/provenance/plot_iter1.png"
    }
  ],
  "feedback_history": [],
  "action_counts": {
    "1": { "execute_code": 3, "search_pubmed": 1 },
    "2": { "add_hypothesis": 1, "execute_code": 2 }
  },
  "actions": null
}
```

Download any visualization directly using its `artifact_url`:

```bash
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "http://localhost:8080/api/v1/jobs/$JOB_ID/artifacts/provenance/plot_iter1.png" \
  -o plot_iter1.png
```

---

## List Job Actions

`GET /api/v1/jobs/{job_id}/actions`

Returns paginated analysis log entries (`execute_code`, `search_pubmed`, `add_hypothesis`, `update_hypothesis`, `update_knowledge_state`, etc.) in chronological order. For public jobs viewed by non-owners without a direct share, PostgreSQL RLS automatically withholds raw execution `output` (returning `null`).

| Query parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `iteration` | integer (`>= 1`) | *(all)* | Filter to one iteration |
| `action_type` | string | *(all)* | Filter by action name (e.g. `execute_code`, `search_pubmed`) |
| `offset` | integer (`>= 0`) | `0` | Number of matching actions to skip |
| `limit` | integer (`1..200`) | `50` | Page size |
| `output_chars` | integer (`0..50000`) | `2000` | Max characters of `output` per action (`0` omits output) |

```bash
curl -sS -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/actions?action_type=execute_code&limit=20&offset=0" | jq
```

Example response (`200 OK`):

```json
{
  "job_id": "7eae15c9-30f7-44b5-98f2-e95d340eac94",
  "total": 5,
  "offset": 0,
  "limit": 20,
  "actions": [
    {
      "iteration": 1,
      "action": "execute_code",
      "timestamp": "2026-12-10T01:03:05+00:00",
      "description": "Baseline comparison",
      "success": true,
      "execution_time": 1.45,
      "code": "print('iter1 analysis')",
      "query": null,
      "results_count": null,
      "plots": ["provenance/plot_iter1.png"],
      "output": "mean_diff=-24.3, p=0.002",
      "output_truncated": false,
      "extra": {}
    }
  ]
}
```

---

## Submit Co-Investigation Feedback

`POST /api/v1/jobs/{job_id}/feedback`

Responds to a `coinvestigate` job currently paused in `awaiting_feedback`. Requires ownership or an `edit` share (`403` for read-only/public viewers, `404` for private jobs you cannot access, `409` if the job is not `awaiting_feedback`).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `action` | `"continue"` \| `"finish"` | `"continue"` | `"continue"` resumes discovery for another iteration; `"finish"` stops discovery and starts final report generation |
| `feedback` | string (max 10,000 chars) | `""` | Optional guidance injected into the next iteration (`continue`) or into the final report prompt (`finish`) |
| `extra_iterations` | integer (`1..20`) \| `null` | `null` | Optional number of iterations to extend `max_iterations` by when continuing (clamped to the administrator `max_iterations` cap) |

### Continue with guidance (auto-extends `max_iterations` when at the current horizon)

```bash
curl -sS -X POST "$OPENSCIENTIST_URL/jobs/$JOB_ID/feedback" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "action": "continue",
    "feedback": "Great finding — next, stratify by age > 60 and check confounders."
  }' | jq
```

Response (`200 OK`):

```json
{
  "job_id": "7eae15c9-30f7-44b5-98f2-e95d340eac94",
  "status": "running",
  "iteration": 1,
  "action": "continue",
  "max_iterations": 2,
  "feedback_recorded": true
}
```

### Finish early (or after the final iteration) and generate the final report

```bash
curl -sS -X POST "$OPENSCIENTIST_URL/jobs/$JOB_ID/feedback" \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "action": "finish",
    "feedback": "Emphasize H1 and include a limitations table in the final report."
  }' | jq
```

Response (`200 OK`):

```json
{
  "job_id": "7eae15c9-30f7-44b5-98f2-e95d340eac94",
  "status": "generating_report",
  "iteration": 2,
  "action": "finish",
  "max_iterations": 2,
  "feedback_recorded": true
}
```
