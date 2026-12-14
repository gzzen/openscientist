# Lifecycle Pipeline, SSE & Artifacts API

These endpoints form the headless seam backed directly by `jobs/<job_id>/events.jsonl` and `jobs/<job_id>/stages/`. All endpoints require `Authorization: Bearer <name:secret>` and enforce standard job RLS and public-viewer withholding.

---

## Discover Built-in Pipeline Profiles

`GET /api/v1/pipeline/profiles` and `GET /api/v1/pipeline/profiles/{profile_name}`

Returns the server's built-in lifecycle pipeline presets, including human-readable labels, descriptions, and API-safe resolved `config` objects (omitting host-only `target` fields). Any returned `profile.config` can be passed directly as `pipeline_config` to `POST /api/v1/jobs` or used to pre-populate a job-creation UI.

```bash
# List all built-in profiles
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/pipeline/profiles" | jq

# Fetch a single profile (returns 404 if unknown)
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/pipeline/profiles/review" | jq
```

### Example Response (`GET /api/v1/pipeline/profiles`)

```json
{
  "profiles": [
    {
      "name": "stock",
      "label": "Stock",
      "description": "Baseline OpenScientist discovery with no lifecycle plugins enabled.",
      "config": {
        "pipeline": {
          "max_revision_rounds": 2,
          "max_revision_iterations": 3,
          "default_timeout_seconds": 300.0,
          "feedback_timeout_seconds": 900,
          "on_feedback_timeout": "continue"
        },
        "plugins": []
      }
    },
    {
      "name": "review",
      "label": "Review",
      "description": "Runs an independent standard-rubric peer review after report generation (up to 1 revision round).",
      "config": {
        "pipeline": {
          "max_revision_rounds": 1,
          "max_revision_iterations": 2,
          "default_timeout_seconds": 300.0,
          "feedback_timeout_seconds": 900,
          "on_feedback_timeout": "continue"
        },
        "plugins": [
          {
            "name": "review_agent",
            "enabled": true,
            "hooks": ["after_report"],
            "on_error": "warn",
            "timeout_seconds": 180.0,
            "config": {"rubric": "standard"}
          }
        ]
      }
    }
  ],
  "total": 5
}
```

---

## Discover Built-in Plugins & Config Schemas

`GET /api/v1/pipeline/plugins` and `GET /api/v1/pipeline/plugins/{plugin_name}`

Returns all API-allowed built-in lifecycle plugins along with their default hooks and API-safe Pydantic JSON Schemas (`config_schema`). Host-only keys forbidden over the API (such as `base_url` and `api_key_env`) are stripped from `config_schema`, so frontends can render dynamic plugin config forms directly from this endpoint. Any new built-in plugin registered in `BUILTIN_PLUGINS` automatically appears here and is validated against its `config_model` in `POST /api/v1/jobs`.

```bash
# List all built-in plugins and their config schemas
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/pipeline/plugins" | jq

# Fetch a single built-in plugin descriptor (returns 404 if unknown)
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/pipeline/plugins/review_agent" | jq
```

### Example Response (`GET /api/v1/pipeline/plugins`)

```json
{
  "plugins": [
    {
      "name": "iteration_summary",
      "display_name": "Iteration Summary",
      "description": "Generates a scientist-facing Markdown briefing and completion readiness assessment after each iteration.",
      "hooks": ["after_iteration"],
      "config_schema": {
        "type": "object",
        "title": "IterationSummaryConfig",
        "additionalProperties": false,
        "properties": {
          "mode": {
            "type": "string",
            "enum": ["llm", "deterministic"],
            "default": "llm",
            "title": "Mode",
            "description": "Summary generation mode: 'llm' synthesis or zero-LLM 'deterministic' recap."
          }
        }
      }
    },
    {
      "name": "review_agent",
      "display_name": "Review Agent",
      "description": "Runs an independent LLM peer review of the compiled report, knowledge state, and execution logs.",
      "hooks": ["after_report"],
      "config_schema": {
        "type": "object",
        "title": "ReviewAgentConfig",
        "additionalProperties": false,
        "properties": {
          "rubric": {
            "type": "string",
            "enum": ["strict", "standard"],
            "default": "strict",
            "title": "Rubric",
            "description": "Built-in peer-review rubric strictness ('strict' or 'standard')."
          }
        }
      }
    }
  ],
  "total": 2
}
```

---

## Discover Pipeline Configuration Schemas

`GET /api/v1/pipeline/schema`

Returns API-enforced JSON Schemas for the top-level `pipeline_config.pipeline` guardrails (`pipeline_settings_schema`, with API maximum caps applied) and `pipeline_config.plugins[]` entry envelope (`plugin_entry_schema`, omitting host-only `target` and enumerating all currently registered built-in plugin names).

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/pipeline/schema" | jq
```

### Example Response (`200 OK`)

```json
{
  "pipeline_settings_schema": {
    "type": "object",
    "title": "PipelineSettings",
    "additionalProperties": false,
    "properties": {
      "max_revision_rounds": {
        "type": "integer",
        "minimum": 0,
        "maximum": 5,
        "default": 2,
        "title": "Max Revision Rounds",
        "description": "Maximum post-report review/revision rounds."
      },
      "max_revision_iterations": {
        "type": "integer",
        "minimum": 1,
        "maximum": 5,
        "default": 3,
        "title": "Max Revision Iterations",
        "description": "Maximum agent discovery iterations per revision round."
      },
      "default_timeout_seconds": {
        "type": "number",
        "exclusiveMinimum": 0,
        "default": 300.0,
        "title": "Default Timeout Seconds",
        "description": "Default execution timeout in seconds for plugins without an explicit timeout."
      },
      "feedback_timeout_seconds": {
        "type": "integer",
        "minimum": 10,
        "maximum": 7200,
        "default": 900,
        "title": "Feedback Timeout Seconds",
        "description": "Seconds to wait in awaiting_feedback before applying on_feedback_timeout."
      },
      "on_feedback_timeout": {
        "type": "string",
        "enum": ["continue", "finish", "cancel"],
        "default": "continue",
        "title": "On Feedback Timeout",
        "description": "Action taken when feedback times out ('continue', 'finish', or 'cancel')."
      }
    }
  },
  "plugin_entry_schema": {
    "type": "object",
    "title": "PluginEntryConfig",
    "additionalProperties": false,
    "required": ["name"],
    "properties": {
      "name": {
        "type": "string",
        "enum": ["iteration_summary", "review_agent"],
        "title": "Name",
        "description": "Registered plugin name."
      },
      "enabled": {"type": "boolean", "default": true, "title": "Enabled", "description": "Whether the plugin is active for this job."},
      "hooks": {"anyOf": [{"type": "array", "items": {"type": "string", "enum": ["on_job_start", "after_iteration", "before_report", "after_report", "on_job_complete"]}}, {"type": "null"}], "default": null, "title": "Hooks", "description": "Optional lifecycle hook override; defaults to the plugin's declared hooks."},
      "on_error": {"type": "string", "enum": ["warn", "abort"], "default": "warn", "title": "On Error", "description": "Failure policy when the plugin errors or times out ('warn' or 'abort')."},
      "timeout_seconds": {"anyOf": [{"type": "number", "exclusiveMinimum": 0}, {"type": "null"}], "default": null, "title": "Timeout Seconds", "description": "Optional per-plugin execution timeout in seconds."},
      "config": {"type": "object", "additionalProperties": true, "title": "Config", "description": "Plugin-specific configuration dictionary matching the plugin's config_schema."}
    }
  }
}
```

---

## Pipeline Profiles & Config Overrides (`POST /api/v1/jobs`)

When creating a job via `POST /api/v1/jobs`, pass `pipeline_profile` and/or `pipeline_config` to control lifecycle plugins (such as `review_agent`) for that job. If both are omitted, the deployment's root `pipeline.toml` is copied into the job directory.

### Built-in Profiles

| Profile | Plugins Enabled | `max_revision_rounds` | `max_revision_iterations` | Feedback Timeout | Notes |
| --- | --- | --- | --- | --- | --- |
| `stock` | None (zero-plugin stock OpenScientist) | `2` | `3` | `900s` (`continue`) | Baseline discovery |
| `review` | `review_agent` (`after_report`, `on_error="warn"`) | `1` | `2` | `900s` (`continue`) | `standard` review rubric |
| `strict_review` | `review_agent` (`after_report`, `on_error="warn"`) | `2` | `3` | `900s` (`continue`) | `strict` review rubric |
| `interactive` | `iteration_summary` (`after_iteration`, `on_error="warn"`) | `0` | `1` | `900s` (`continue`) | Pair with `investigation_mode="coinvestigate"` for conversational turns |
| `interactive_review` | `iteration_summary` (`after_iteration`) + `review_agent` (`after_report`) | `2` | `3` | `900s` (`continue`) | Conversational iterations + strict post-report peer review |

### Pipeline Settings & Built-in Plugin Options

Under `pipeline_config.pipeline`:
- `max_revision_rounds` (`0..5` via API), `max_revision_iterations` (`1..5` via API), `default_timeout_seconds` (`> 0`)
- `feedback_timeout_seconds` (`10..7200` via API, default `900`): seconds to wait in `awaiting_feedback` before applying `on_feedback_timeout`
- `on_feedback_timeout` (`"continue"` | `"finish"` | `"cancel"`, default `"continue"`): action taken if the user does not respond before timeout

Under `plugins[].config` for `iteration_summary` (`after_iteration`):
- `mode` (`"llm"` | `"deterministic"`, default `"llm"`): LLM-synthesized conversational briefing or zero-LLM deterministic summary
- `fallback_to_deterministic` (bool, default `true`): gracefully fall back to deterministic summary if the LLM call fails
- `model`, `temperature` (default `0.2`), `max_output_tokens` (default `8192`), `reasoning_effort` (`"low"` | `"medium"` | `"high"` | `"max"`), `request_timeout_seconds` (default `90.0`)

### API Override Security Rules

To keep the HTTP API safe for untrusted callers, `pipeline_config` overrides are strictly validated (violations return `400 Bad Request`):
- Only built-in plugins (`iteration_summary`, `review_agent`) are allowed; custom Python `target` import paths are rejected.
- `base_url` and `api_key_env` cannot be set over the API on either `review_agent` or `iteration_summary` (host-admin `pipeline.toml` only).
- Server-side caps enforce `max_revision_rounds <= 5`, `max_revision_iterations <= 5`, and `feedback_timeout_seconds <= 7200`.

---

## Stream Job Events (SSE)

`GET /api/v1/jobs/{job_id}/events`

Streams `events.jsonl` entries as Server-Sent Events (`text/event-stream`). Supports automatic reconnect via the standard `Last-Event-ID` header.

### Parameters & Headers

| Name | Location | Default | Description |
| --- | --- | --- | --- |
| `Last-Event-ID` | Header | — | Resume strictly after this event `seq` (non-negative integer; returns `400` if invalid) |
| `after_seq` | Query | `0` | Only emit events with `seq > after_seq` (combined with `Last-Event-ID` via `max`) |
| `follow` | Query | `true` | Keep streaming until the job reaches a terminal state (`completed`/`failed`/`cancelled`); `false` flushes current backlog and closes immediately |

### Example: Live Tail

```bash
curl -N -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/events"
```

### Example: Reconnect After Event `4`

```bash
curl -N \
  -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  -H "Last-Event-ID: 4" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/events"
```

### Example: Backlog Snapshot (Non-Blocking)

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/events?follow=false"
```

### Stream Format

```text
id: 1
event: job_started
data: {"seq":1,"ts":"2026-12-09T08:00:01Z","job_id":"01933e34-...","event":"job_started","hook":null,"plugin":null,"revision_round":null,"data":{"max_iterations":2,"investigation_mode":"autonomous"}}

id: 4
event: report_archived
data: {"seq":4,"ts":"2026-12-09T08:04:12Z","job_id":"01933e34-...","event":"report_archived","hook":null,"plugin":null,"revision_round":0,"data":{"version":0,"artifact":{"path":"stages/reports/report_v0.md","kind":"report_version","label":"Report v0","mime_type":"text/markdown","metadata":{}}}}

id: 6
event: stage_completed
data: {"seq":6,"ts":"2026-12-09T08:04:29Z","job_id":"01933e34-...","event":"stage_completed","hook":"after_report","plugin":"review_agent","revision_round":0,"data":{"status":"revise","duration_ms":16840,"summary":"Hypothesis H2 lacks a negative control.","target_hypotheses":["H2"],"artifacts":[{"path":"stages/review_agent/round_0/review_methodology.md","kind":"markdown_review","label":"Methodology Review","mime_type":"text/markdown","metadata":{"hypothesis_ids":["H2"]}}],"result_path":"stages/review_agent/round_0/result.json"}}
```

Idle active streams emit `: keepalive` comment frames every 15 seconds and close automatically once the job finishes.

### Live `knowledge_updated` Events (Mid-Iteration Progress)

While `follow=true` on an active job, the SSE stream also checks the job's database snapshot and `provenance/` plot directory every 2 seconds (the same RLS-enforced probe used by the web UI). Whenever `KnowledgeState` or plot files change mid-iteration, the stream emits an **ephemeral** `knowledge_updated` frame (intentionally omitting `id:` so `Last-Event-ID` stays anchored to durable `events.jsonl` sequence numbers):

```text
event: knowledge_updated
data: {"job_id":"01933e34-...","ts":"2026-12-10T01:42:10Z","status":"running","current_iteration":1,"agent_status":"Running Python analysis","changed":["findings","actions","visualizations"],"counts":{"hypotheses":2,"findings":1,"literature":3,"iteration_summaries":0,"visualizations":1,"actions":5}}
```

Clients can listen for `knowledge_updated` and refetch [`GET /api/v1/jobs/{job_id}/knowledge`](jobs.md#get-job-knowledge-state) or [`GET /api/v1/jobs/{job_id}/actions`](jobs.md#list-job-actions) only when the sections they display appear in `changed`.

### Co-Investigation Pause Events (`awaiting_feedback` & `feedback_received`)

When `investigation_mode = "coinvestigate"`, the orchestrator pauses after every iteration (after `after_iteration` hooks complete) and emits durable `awaiting_feedback` and `feedback_received` events on `events.jsonl` / SSE:

```text
id: 5
event: awaiting_feedback
data: {"seq":5,"ts":"2026-12-10T01:45:00Z","job_id":"01933e34-...","event":"awaiting_feedback","hook":null,"plugin":null,"revision_round":0,"data":{"iteration":1,"max_iterations":1,"summary":"Drug X lowers biomarker Y by 24%","summary_artifact":"stages/iteration_summary/iter_1/summary.md","visualizations":["provenance/volcano_iter1.png"],"ready_to_conclude":false,"completion_confidence":"low","completion_reason":"Confounders have not been checked yet.","suggested_next_steps":["Stratify by age group"],"timeout_seconds":900,"on_feedback_timeout":"continue"}}

id: 6
event: feedback_received
data: {"seq":6,"ts":"2026-12-10T01:46:12Z","job_id":"01933e34-...","event":"feedback_received","hook":null,"plugin":null,"revision_round":0,"data":{"iteration":1,"outcome":"feedback","raw_outcome":"feedback","has_feedback":true}}
```

Respond to `awaiting_feedback` via [`POST /api/v1/jobs/{job_id}/feedback`](jobs.md#submit-co-investigation-feedback) with `action: "continue"` or `action: "finish"`.

---

## Get Stage Runs & Artifact Manifests

`GET /api/v1/jobs/{job_id}/stages`

Returns archived report versions, stage runs (both `round_*` post-report stages and `iter_*` per-iteration stages with `iteration` set), revision rounds, verdicts, `target_hypotheses`, and typed `ArtifactRef` entries (`markdown_review`, `iteration_summary`, `report_version`, `structured_json`, `plot`, `approval_gate`).

```bash
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/stages" | jq
```

### Response (`200 OK`)

```json
{
  "job_id": "01933e34-8f6e-7890-abcd-ef1234567890",
  "status": "completed",
  "live_report_path": "final_report.md",
  "report_versions": [
    {
      "version": 0,
      "path": "stages/reports/report_v0.md",
      "artifact": {
        "path": "stages/reports/report_v0.md",
        "kind": "report_version",
        "label": "Report v0",
        "mime_type": "text/markdown",
        "metadata": {}
      }
    },
    {
      "version": 1,
      "path": "stages/reports/report_v1.md",
      "artifact": {
        "path": "stages/reports/report_v1.md",
        "kind": "report_version",
        "label": "Report v1",
        "mime_type": "text/markdown",
        "metadata": {}
      }
    }
  ],
  "rounds": [
    {
      "revision_round": 0,
      "stages": [
        {
          "plugin_name": "review_agent",
          "hook": "after_report",
          "revision_round": 0,
          "status": "revise",
          "summary": "Hypothesis H2 lacks a negative control.",
          "target_hypotheses": ["H2"],
          "artifacts": [
            {
              "path": "stages/review_agent/round_0/review_methodology.md",
              "kind": "markdown_review",
              "label": "Methodology Review",
              "mime_type": "text/markdown",
              "metadata": {"hypothesis_ids": ["H2"]}
            }
          ],
          "duration_ms": 16840,
          "error": null,
          "metadata": {
            "rubric": "strict",
            "model": "deepseek-flash",
            "major_issues": ["Missing negative control for H2"],
            "minor_issues": []
          }
        }
      ]
    },
    {
      "revision_round": 1,
      "stages": [
        {
          "plugin_name": "review_agent",
          "hook": "after_report",
          "revision_round": 1,
          "status": "pass",
          "summary": "All previous major issues resolved.",
          "target_hypotheses": [],
          "artifacts": [
            {
              "path": "stages/review_agent/round_1/review_final.md",
              "kind": "markdown_review",
              "label": "Final Review",
              "mime_type": "text/markdown",
              "metadata": {"hypothesis_ids": []}
            }
          ],
          "duration_ms": 11200,
          "error": null,
          "metadata": {"rubric": "strict", "major_issues": [], "minor_issues": []}
        }
      ]
    }
  ],
  "stages": ["...same StageResult items flattened and sorted by (revision_round, plugin_name)..."]
}
```

---

## Get Single Artifact File

`GET /api/v1/jobs/{job_id}/artifacts/{rel_path}`

Serves a single file from the job workspace using symlink-safe `O_NOFOLLOW` descriptor walks. Returns `404` for missing files, path-traversal attempts (`..`), symlinks, internal agent directories (`.git`, `.codex`, `.omp`), files over 50 MB, and files withheld from public readers (`data/`, `previews/`, transcripts, logs).

### Examples

```bash
# Markdown summary written by iteration_summary after iteration 1
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/iteration_summary/iter_1/summary.md"

# Markdown critique written by review_agent
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/review_agent/round_0/review_methodology.md"

# Pre-revision report v0 vs. post-revision report v1
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/reports/report_v0.md"
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/stages/reports/report_v1.md"

# Plot image
curl -H "Authorization: Bearer $OPENSCIENTIST_API_KEY" \
  "$OPENSCIENTIST_URL/jobs/$JOB_ID/artifacts/plots/volcano.png" -o volcano.png
```
