"""Tests for openscientist.plugins.builtin.review_agent."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from openscientist.orchestrator.discovery import run_discovery_async
from openscientist.plugins import (
    EventSink,
    PluginConfigError,
    PluginRegistry,
    PluginRunner,
    ReviewAgentConfig,
    ReviewAgentPlugin,
    StageResult,
    WorkspaceLayout,
    build_job_context,
    load_pipeline_config,
    read_events,
)
from openscientist.plugins.builtin.review_agent import (
    _extract_response_text,
    _parse_review_verdict,
    _sanitize_review_filename,
)
from openscientist.settings import clear_settings_cache
from tests.plugins.conftest import (
    FakeDiscoveryExecutor,
    JobTestEnv,
    patch_orchestrator_io,
)


def _sample_revise_verdict_dict() -> dict[str, Any]:
    return {
        "status": "revise",
        "summary": "Hypothesis H2 lacks a negative control and has a citation mismatch.",
        "target_hypotheses": ["H2"],
        "major_issues": [
            "Missing negative control for H2",
            "PMID:999999 snippet does not match abstract",
        ],
        "minor_issues": ["Clarify axis labels on Figure 1"],
        "reviews": [
            {
                "filename": "review_methodology.md",
                "title": "Methodology Critique",
                "content_markdown": "# Methodology Critique\n\nAdd a negative control for H2.",
                "hypothesis_ids": ["H2"],
            },
            {
                "filename": "review_hypothesis_H2.md",
                "title": "Hypothesis H2 Verification",
                "content_markdown": "# Hypothesis H2\n\nRe-verify PMID:999999 and effect size.",
                "hypothesis_ids": ["H2", "H3"],
            },
        ],
    }


def _sample_pass_verdict_dict() -> dict[str, Any]:
    return {
        "status": "pass",
        "summary": "All previous major issues have been resolved with valid statistics.",
        "target_hypotheses": [],
        "major_issues": [],
        "minor_issues": ["Optional stylistic polish in Discussion"],
        "reviews": [
            {
                "filename": "review_final.md",
                "title": "Final Peer Review",
                "content_markdown": "# Final Peer Review\n\nAll claims are well supported.",
                "hypothesis_ids": [],
            }
        ],
    }


def test_parse_review_verdict_handles_plain_fenced_preamble_and_errors() -> None:
    payload = _sample_revise_verdict_dict()
    raw = json.dumps(payload)

    assert _parse_review_verdict(raw).status == "revise"
    assert _parse_review_verdict(f"```json\n{raw}\n```").target_hypotheses == ["H2"]
    assert _parse_review_verdict(f"Here is my review:\n{raw}\nThanks!").status == "revise"

    with pytest.raises(ValueError, match="did not contain a JSON object"):
        _parse_review_verdict("no json here")

    with pytest.raises(ValueError, match="invalid JSON"):
        _parse_review_verdict("{broken json}")

    with pytest.raises(ValueError, match="ReviewVerdict schema"):
        _parse_review_verdict(json.dumps({"status": "maybe", "summary": "bad"}))


def test_parse_review_verdict_handles_braces_in_prose_and_nested_code_fences() -> None:
    payload = _sample_revise_verdict_dict()
    payload["reviews"][0]["content_markdown"] = (
        "# Critique\n\nRe-run this check:\n```python\nd = {'a': 1}\nprint(d)\n```\n"
    )
    raw = json.dumps(payload)
    wrapped = (
        "Checking hypothesis {H2} and formula \\alpha_{i} first.\n\n"
        f"```json\n{raw}\n```\n\n"
        "End of review {done}."
    )
    verdict = _parse_review_verdict(wrapped)
    assert verdict.status == "revise"
    assert verdict.target_hypotheses == ["H2"]
    assert "```python" in verdict.reviews[0].content_markdown

    # Also verify unfenced JSON surrounded by prose with {braces}
    unfenced = f"Reviewing {{H2}} first:\n{raw}\nDone {{ok}}."
    verdict2 = _parse_review_verdict(unfenced)
    assert verdict2.status == "revise"
    assert verdict2.target_hypotheses == ["H2"]


def test_extract_response_text_ignores_reasoning_items_in_openai_responses() -> None:
    verdict_json = json.dumps(_sample_pass_verdict_dict())
    payload = {
        "output": [
            {
                "type": "reasoning",
                "content": [
                    {
                        "type": "reasoning_text",
                        "text": "Let me inspect {H1} and {H2} carefully before outputting JSON.",
                    }
                ],
            },
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": verdict_json},
                ],
            },
        ]
    }
    extracted = _extract_response_text("openai_responses", payload)
    assert extracted == verdict_json
    assert _parse_review_verdict(extracted).status == "pass"


def test_sanitize_review_filename_prevents_traversal_and_deduplicates() -> None:
    used: set[str] = set()
    assert (
        _sanitize_review_filename("../../Evil Review!.txt", fallback_index=1, used=used)
        == "evil_review.md"
    )
    assert (
        _sanitize_review_filename("evil_review.md", fallback_index=2, used=used)
        == "evil_review_2.md"
    )
    assert _sanitize_review_filename("...", fallback_index=3, used=used) == "review_3.md"


@pytest.mark.asyncio
async def test_review_agent_gathers_inputs_truncates_and_writes_fallback_critique(
    tmp_path: Path,
) -> None:
    (tmp_path / "final_report.md").write_text("# Report\n\n" + ("x" * 2000), encoding="utf-8")
    ks_path = tmp_path / "knowledge_state.json"
    ks_path.write_text(
        json.dumps(
            {
                "consensus_answer": "X activates Y",
                "hypotheses": [
                    {
                        "id": "H2",
                        "status": "supported",
                        "statement": "Gene X activates Y",
                        "result": "p=0.04",
                    }
                ],
                "findings": [
                    {
                        "id": "F001",
                        "title": "X-Y correlation",
                        "evidence": "r=0.81",
                        "supporting_hypotheses": ["H2"],
                        "citations": [{"pmid": "12345", "validation_status": "mismatch"}],
                    }
                ],
                "literature": [{"id": "L001", "pmid": "12345", "title": "Paper A"}],
                "analysis_log": [
                    {
                        "description": "Compute correlation",
                        "code": "import scipy\nprint(0.81)",
                        "output": "r=0.81, p=0.04",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "claude_iterations.log").write_text(
        "=== Iteration 1 ===\nOutput: Ran regression\n", encoding="utf-8"
    )

    # Seed round 0 result so round 1 sees prior-round context.
    layout = WorkspaceLayout(tmp_path)
    layout.write_stage_result(
        StageResult(
            plugin_name="review_agent",
            hook="after_report",
            revision_round=0,
            status="revise",
            summary="Round 0 found missing controls.",
            target_hypotheses=["H2"],
            metadata={"major_issues": ["No negative control"]},
        )
    )

    seen_prompts: list[tuple[str, str]] = []

    async def fake_eval(system_prompt: str, user_prompt: str) -> str:
        seen_prompts.append((system_prompt, user_prompt))
        # Return empty reviews list to exercise fallback review_critique.md synthesis.
        return json.dumps(
            {
                "status": "revise",
                "summary": "Still missing negative control.",
                "target_hypotheses": ["H2"],
                "major_issues": ["No negative control for H2"],
                "minor_issues": [],
                "reviews": [],
            }
        )

    plugin = ReviewAgentPlugin(
        ReviewAgentConfig(
            max_report_chars=1200,
            custom_rubric="Check multiple-testing corrections.",
        ),
        evaluator=fake_eval,
    )
    ctx = build_job_context(
        "job-inputs",
        tmp_path,
        revision_round=1,
        knowledge_state_path=ks_path,
        research_question="Does X activate Y?",
    )
    result = await plugin.run("after_report", ctx)

    assert len(seen_prompts) == 1
    sys_prompt, user_prompt = seen_prompts[0]
    assert "STRICT scientific peer-review rubric" in sys_prompt
    assert "Check multiple-testing corrections." in sys_prompt
    assert "[truncated; original length" in user_prompt
    assert "PMID:12345 (mismatch)" in user_prompt
    assert "Compute correlation" in user_prompt
    assert "Ran regression" in user_prompt
    assert "Previous review (round 0)" in user_prompt
    assert "No negative control" in user_prompt

    assert result.status == "revise"
    assert result.target_hypotheses == ["H2"]
    assert len(result.artifacts) == 1
    assert result.artifacts[0].path == "stages/review_agent/round_1/review_critique.md"
    assert result.artifacts[0].kind == "markdown_review"
    critique = (tmp_path / result.artifacts[0].path).read_text("utf-8")
    assert "Still missing negative control." in critique


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "default_model", "expected_path", "env_vars", "response_factory"),
    [
        (
            "anthropic",
            "claude-sonnet-4-6",
            "/v1/messages",
            {
                "ANTHROPIC_BASE_URL": "http://llm-proxy.test",
                "ANTHROPIC_API_KEY": "placeholder-key",
            },
            lambda verdict: {"content": [{"type": "text", "text": json.dumps(verdict)}]},
        ),
        (
            "deepseek",
            "deepseek-flash",
            "/responses",
            {
                "OPENSCIENTIST_LLM_PROXY_URL": "http://llm-proxy.test",
                "DEEPSEEK_API_KEY": "placeholder-deepseek",
            },
            lambda verdict: {
                "output": [{"type": "message", "content": [{"text": json.dumps(verdict)}]}]
            },
        ),
        (
            "ollama",
            "llama3.1",
            "/chat/completions",
            {
                "OPENSCIENTIST_LLM_PROXY_URL": "http://llm-proxy.test",
                "OPENAI_API_KEY": "placeholder-ollama",
            },
            lambda verdict: {"choices": [{"message": {"content": json.dumps(verdict)}}]},
        ),
    ],
)
async def test_review_agent_http_wire_formats_against_asgi_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    default_model: str,
    expected_path: str,
    env_vars: dict[str, str],
    response_factory: Any,
) -> None:
    monkeypatch.setenv("OPENSCIENTIST_PROVIDER", provider_id)
    monkeypatch.setenv("OPENSCIENTIST_MODEL", default_model)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    clear_settings_cache()

    captured: list[dict[str, Any]] = []
    verdict_payload = _sample_revise_verdict_dict()

    async def handle_llm(request: Request) -> JSONResponse:
        body = await request.json()
        captured.append(
            {
                "path": request.url.path,
                "headers": dict(request.headers),
                "body": body,
            }
        )
        return JSONResponse(response_factory(verdict_payload))

    app = Starlette(routes=[Route("/{path:path}", handle_llm, methods=["POST"])])
    transport = httpx.ASGITransport(app=app)

    (tmp_path / "final_report.md").write_text("# Draft Report\n", encoding="utf-8")
    ks_path = tmp_path / "ks.json"
    ks_path.write_text("{}", encoding="utf-8")

    plugin = ReviewAgentPlugin(
        ReviewAgentConfig(model="reviewer-model-v2"),
        http_transport=transport,
    )
    runner = PluginRunner(
        registry=PluginRegistry(),
        event_sink=EventSink(tmp_path, job_id="job-http"),
    )
    runner.registry.register(plugin)

    ctx = build_job_context("job-http", tmp_path, revision_round=0, knowledge_state_path=ks_path)
    results = await runner.run_hook("after_report", ctx)

    assert len(captured) == 1
    assert captured[0]["path"] == expected_path
    assert captured[0]["body"]["model"] == "reviewer-model-v2"
    if provider_id == "anthropic":
        assert captured[0]["headers"]["x-api-key"] == "placeholder-key"
        assert captured[0]["headers"]["anthropic-version"] == "2023-06-01"
    else:
        assert captured[0]["headers"]["authorization"].startswith("Bearer placeholder-")

    assert len(results) == 1
    res = results[0]
    assert res.status == "revise"
    assert res.target_hypotheses == ["H2", "H3"]
    assert [a.path for a in res.artifacts] == [
        "stages/review_agent/round_0/review_methodology.md",
        "stages/review_agent/round_0/review_hypothesis_h2.md",
    ]
    assert (tmp_path / res.artifacts[0].path).is_file()
    assert (tmp_path / res.artifacts[1].path).is_file()
    assert res.metadata["model"] == "reviewer-model-v2"
    assert res.metadata["provider"] == provider_id

    clear_settings_cache()


@pytest.mark.asyncio
async def test_review_agent_http_error_surfaces_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENSCIENTIST_PROVIDER", "openai")
    monkeypatch.setenv("OPENSCIENTIST_LLM_PROXY_URL", "http://llm-proxy.test")
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    clear_settings_cache()

    async def fail_llm(request: Request) -> JSONResponse:
        return JSONResponse({"error": "upstream overloaded"}, status_code=503)

    app = Starlette(routes=[Route("/{path:path}", fail_llm, methods=["POST"])])
    (tmp_path / "final_report.md").write_text("# Report\n", encoding="utf-8")
    ks_path = tmp_path / "ks.json"
    ks_path.write_text("{}", encoding="utf-8")

    plugin = ReviewAgentPlugin(http_transport=httpx.ASGITransport(app=app))
    ctx = build_job_context("job-503", tmp_path, knowledge_state_path=ks_path)
    with pytest.raises(RuntimeError, match="503"):
        await plugin.run("after_report", ctx)

    clear_settings_cache()


def test_builtin_registry_resolves_review_agent_from_pipeline_toml(tmp_path: Path) -> None:
    toml_path = tmp_path / "pipeline.toml"
    toml_path.write_text(
        """
[pipeline]
max_revision_rounds = 2
max_revision_iterations = 3

[[plugins]]
name = "review_agent"
hooks = ["after_report"]
on_error = "warn"

[plugins.config]
model = "deepseek-v4-pro"
rubric = "strict"
temperature = 0.0
""",
        encoding="utf-8",
    )
    cfg = load_pipeline_config(path=toml_path)
    registry = PluginRegistry.from_config(cfg)
    bindings = registry.plugins_for_hook("after_report")
    assert len(bindings) == 1
    assert isinstance(bindings[0].plugin, ReviewAgentPlugin)
    assert bindings[0].plugin.config.model == "deepseek-v4-pro"
    assert bindings[0].plugin.config.temperature == 0.0

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        '[[plugins]]\nname = "review_agent"\n[plugins.config]\nunknown_opt = true\n',
        encoding="utf-8",
    )
    with pytest.raises(PluginConfigError, match="invalid review_agent config"):
        PluginRegistry.from_config(load_pipeline_config(path=bad_toml))


@pytest.mark.asyncio
async def test_end_to_end_discovery_with_builtin_review_agent_over_http(
    make_job_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full M2 + M3 integration: real run_discovery_async + real DB + real HTTP review server."""
    env: JobTestEnv = await make_job_env(max_iterations=1)

    requests_seen: list[dict[str, Any]] = []
    verdicts = [_sample_revise_verdict_dict(), _sample_pass_verdict_dict()]

    class _ReviewHTTPHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            idx = min(len(requests_seen), len(verdicts) - 1)
            requests_seen.append({"path": self.path, "body": body})
            reply = json.dumps({"output_text": json.dumps(verdicts[idx])}).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ReviewHTTPHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        (env.job_dir / "pipeline.toml").write_text(
            f"""
[pipeline]
max_revision_rounds = 2
max_revision_iterations = 1

[[plugins]]
name = "review_agent"
hooks = ["after_report"]
on_error = "abort"

[plugins.config]
model = "independent-critic-v1"
api_format = "openai_responses"
base_url = "http://127.0.0.1:{port}"
rubric = "strict"
""",
            encoding="utf-8",
        )

        executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
        patch_orchestrator_io(monkeypatch, executor)

        result = await run_discovery_async(env.job_dir)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["status"] == "completed"
    status, _, current_iteration = await env.db_status()
    assert status == "completed"
    assert current_iteration == 1
    assert len(requests_seen) == 2
    assert requests_seen[0]["path"] == "/responses"
    assert requests_seen[1]["path"] == "/responses"
    # Round 1 request carries round 0's prior review context.
    assert "Previous review (round 0)" in requests_seen[1]["body"]["input"]

    # Revision turn received both markdown critique file paths and flagged hypotheses.
    rev_prompts = [p for p, _ in executor.turns if "# Revision Round 1" in p]
    assert len(rev_prompts) == 1
    assert "stages/review_agent/round_0/review_methodology.md" in rev_prompts[0]
    assert "stages/review_agent/round_0/review_hypothesis_h2.md" in rev_prompts[0]
    assert "`H2`" in rev_prompts[0]
    assert "`H3`" in rev_prompts[0]

    # Both report versions and all review artifacts persisted cleanly.
    assert "Discovery Report v0" in (env.job_dir / "stages" / "reports" / "report_v0.md").read_text(
        "utf-8"
    )
    assert "Discovery Report v1" in (env.job_dir / "stages" / "reports" / "report_v1.md").read_text(
        "utf-8"
    )
    assert (env.job_dir / "final_report.md").read_text("utf-8") == (
        env.job_dir / "stages" / "reports" / "report_v1.md"
    ).read_text("utf-8")

    stage_results = WorkspaceLayout(env.job_dir).load_stage_results()
    assert [(r.plugin_name, r.revision_round, r.status) for r in stage_results] == [
        ("review_agent", 0, "revise"),
        ("review_agent", 1, "pass"),
    ]
    assert [e.event for e in read_events(env.job_dir)] == [
        "job_started",
        "iteration_completed",
        "report_archived",
        "stage_started",
        "stage_completed",
        "revision_started",
        "revision_iteration_completed",
        "report_archived",
        "stage_started",
        "stage_completed",
        "job_completed",
    ]


@pytest.mark.asyncio
async def test_default_max_output_tokens_and_reasoning_effort_forwarding(
    tmp_path: Path,
) -> None:
    """Reasoning models share max_output_tokens across thinking + JSON output."""
    assert ReviewAgentConfig().max_output_tokens >= 16_384

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"output_text": json.dumps(_sample_pass_verdict_dict())})

    job_dir = tmp_path / "job-reasoning-effort"
    job_dir.mkdir()
    (job_dir / "final_report.md").write_text("# Report\n\nSome findings.\n", encoding="utf-8")

    plugin = ReviewAgentPlugin(
        config={
            "model": "deepseek-flash",
            "api_format": "openai_responses",
            "base_url": "https://api.example.test",
            "reasoning_effort": "low",
        },
        http_transport=httpx.MockTransport(handler),
    )
    ctx = build_job_context("job-reasoning-effort", job_dir, research_question="Q")
    result = await plugin.run("after_report", ctx)

    assert result.status == "pass"
    assert len(captured) == 1
    assert captured[0]["max_output_tokens"] >= 16_384
    assert captured[0]["reasoning"] == {"effort": "low"}


@pytest.mark.asyncio
async def test_incomplete_reasoning_only_response_reports_details_and_saves_raw_payload(
    tmp_path: Path,
) -> None:
    """When reasoning exhausts max_output_tokens with no message item, surface reason + dump JSON."""
    incomplete_payload = {
        "id": "resp_incomplete_1",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {
            "input_tokens": 2500,
            "output_tokens": 4096,
            "output_tokens_details": {"reasoning_tokens": 4096},
        },
        "output": [
            {
                "id": "rs_1",
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "Long chain of thought..."}],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=incomplete_payload)

    job_dir = tmp_path / "job-incomplete"
    job_dir.mkdir()
    (job_dir / "final_report.md").write_text("# Report\n\nSome findings.\n", encoding="utf-8")

    plugin = ReviewAgentPlugin(
        config={
            "model": "deepseek-flash",
            "api_format": "openai_responses",
            "base_url": "https://api.example.test",
            "max_output_tokens": 4096,
        },
        http_transport=httpx.MockTransport(handler),
    )
    ctx = build_job_context("job-incomplete", job_dir, research_question="Q")

    with pytest.raises(ValueError, match=r"status=incomplete.*max_output_tokens"):
        await plugin.run("after_report", ctx)

    raw_payload_path = job_dir / "stages" / "review_agent" / "round_0" / "raw_payload.json"
    assert raw_payload_path.is_file()
    saved = json.loads(raw_payload_path.read_text(encoding="utf-8"))
    assert saved["id"] == "resp_incomplete_1"
    assert saved["incomplete_details"] == {"reason": "max_output_tokens"}


def test_extract_response_text_handles_string_message_content_and_top_level_output_text() -> None:
    verdict_json = json.dumps(_sample_pass_verdict_dict())

    # OpenAI-compatible proxy returning string message content
    payload_str = {"output": [{"type": "message", "role": "assistant", "content": verdict_json}]}
    assert _extract_response_text("openai_responses", payload_str) == verdict_json

    # Compat payload with top-level output_text item inside output[]
    payload_item = {"output": [{"type": "output_text", "text": verdict_json}]}
    assert _extract_response_text("openai_responses", payload_item) == verdict_json
