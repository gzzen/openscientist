"""Tests for the built-in after_iteration iteration_summary plugin."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest

from openscientist.job_container.identity import JOB_FILE_MODE
from openscientist.plugins import (
    EventSink,
    IterationSummaryPlugin,
    PluginConfigError,
    PluginRegistry,
    PluginRunner,
    build_job_context,
    load_pipeline_config,
)

_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _seed_workspace(tmp_path: Path) -> tuple[Path, Path]:
    job_dir = tmp_path / "job-iter-summary"
    prov = job_dir / "provenance"
    prov.mkdir(parents=True)

    # Plots across two iterations + an outside symlink that must be ignored
    (prov / "volcano_iter1.png").write_bytes(_PNG_BYTES)
    (prov / "volcano_iter1.json").write_text(
        json.dumps({"iteration": 1, "description": "Volcano plot of fold changes"}),
        encoding="utf-8",
    )
    (prov / "subgroup_iter2.png").write_bytes(_PNG_BYTES)
    (prov / "subgroup_iter2.json").write_text(
        json.dumps({"iteration": 2, "description": "Age subgroup comparison"}),
        encoding="utf-8",
    )
    outside = tmp_path / "outside.png"
    outside.write_bytes(_PNG_BYTES)
    (prov / "evil_link.png").symlink_to(outside)

    ks_path = job_dir / "ks_snapshot.json"
    ks_path.write_text(
        json.dumps(
            {
                "config": {"research_question": "Does drug X lower biomarker Y?"},
                "iteration": 1,
                "hypotheses": [
                    {
                        "id": "H001",
                        "iteration_proposed": 1,
                        "statement": "Drug X reduces biomarker Y by >20%",
                        "status": "supported",
                    }
                ],
                "findings": [
                    {
                        "id": "F001",
                        "iteration_discovered": 1,
                        "title": "24% reduction in biomarker Y",
                        "evidence": "Welch t-test p=0.002 across n=80 patients",
                    }
                ],
                "literature": [
                    {
                        "id": "L001",
                        "pmid": "12345678",
                        "title": "Prior trial of X on Y",
                        "retrieved_at_iteration": 1,
                    }
                ],
                "iteration_summaries": [
                    {
                        "iteration": 1,
                        "strapline": "Primary reduction confirmed",
                        "summary": "Verified primary treatment effect on biomarker Y.",
                    }
                ],
                "analysis_log": [
                    {
                        "iteration": 1,
                        "action": "execute_code",
                        "description": "Primary group comparison",
                        "success": True,
                        "output": "mean_diff=-24.3, p=0.002",
                    }
                ],
                "feedback_history": [],
            }
        ),
        encoding="utf-8",
    )
    return job_dir, ks_path


@pytest.mark.asyncio
async def test_iteration_summary_llm_mode_writes_summary_embeds_plots_and_returns_hint(
    tmp_path: Path,
) -> None:
    job_dir, ks_path = _seed_workspace(tmp_path)
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        briefing = {
            "headline": "Drug X lowers biomarker Y by 24%",
            "summary_markdown": (
                "# Iteration 1 Recap\n\n"
                "We tested H001 and observed a statistically significant 24% drop in biomarker Y "
                "(p = 0.002, n = 80)."
            ),
            "ready_to_conclude": False,
            "completion_confidence": "low",
            "completion_reason": "Primary effect is clear, but confounders and subgroups are untested.",
            "suggested_next_steps": [
                "Stratify effect by age and sex",
                "Check baseline covariate balance",
            ],
        }
        return httpx.Response(200, json={"output_text": json.dumps(briefing)})

    plugin = IterationSummaryPlugin(
        config={
            "mode": "llm",
            "model": "deepseek-flash",
            "api_format": "openai_responses",
            "base_url": "https://api.example.test",
            "reasoning_effort": "low",
        },
        http_transport=httpx.MockTransport(handler),
    )

    registry = PluginRegistry()
    registry.register(plugin)
    sink = EventSink(job_dir, job_id="job-iter-summary")
    runner = PluginRunner(registry=registry, event_sink=sink)

    ctx = build_job_context(
        "job-iter-summary",
        job_dir,
        revision_round=0,
        knowledge_state_path=ks_path,
        research_question="Does drug X lower biomarker Y?",
        metadata={"iteration": 1, "max_iterations": 5},
    )
    results = await runner.run_hook("after_iteration", ctx)
    assert len(results) == 1
    res = results[0]

    assert res.status == "pass"
    assert res.iteration == 1
    assert res.summary == "Drug X lowers biomarker Y by 24%"
    assert res.metadata["mode_used"] == "llm"
    assert res.metadata["fallback_used"] is False
    assert res.metadata["ready_to_conclude"] is False
    assert res.metadata["completion_confidence"] == "low"
    assert len(res.metadata["suggested_next_steps"]) == 2
    assert [a.path for a in res.artifacts] == [
        "stages/iteration_summary/iter_1/summary.md",
        "provenance/volcano_iter1.png",
    ]
    assert [a.kind for a in res.artifacts] == ["iteration_summary", "plot"]

    summary_file = job_dir / "stages" / "iteration_summary" / "iter_1" / "summary.md"
    assert summary_file.is_file()
    assert stat.S_IMODE(summary_file.stat().st_mode) == JOB_FILE_MODE
    md = summary_file.read_text(encoding="utf-8")
    # Plot from iter 1 is embedded (and iter 2 plot + symlink are excluded)
    assert "![Volcano Iter1](provenance/volcano_iter1.png)" in md
    assert "subgroup_iter2.png" not in md
    assert "evil_link.png" not in md
    assert "## Completion Readiness" in md
    assert "## Suggested Next Steps" in md

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["reasoning"] == {"effort": "low"}
    assert "volcano_iter1.png" in captured_bodies[0]["input"]


@pytest.mark.asyncio
async def test_iteration_summary_deterministic_mode_and_llm_fallback(tmp_path: Path) -> None:
    job_dir, ks_path = _seed_workspace(tmp_path)

    # Explicit deterministic mode makes zero LLM calls
    det_plugin = IterationSummaryPlugin(config={"mode": "deterministic"})
    ctx1 = build_job_context(
        "job-iter-summary",
        job_dir,
        knowledge_state_path=ks_path,
        metadata={"iteration": 1},
    )
    res1 = await det_plugin.run("after_iteration", ctx1)
    assert res1.status == "pass"
    assert res1.metadata["mode_used"] == "deterministic"
    assert res1.metadata["fallback_used"] is False
    assert res1.summary == "Primary reduction confirmed"
    assert [a.path for a in res1.artifacts] == [
        "stages/iteration_summary/iter_1/summary.md",
        "provenance/volcano_iter1.png",
    ]

    # LLM mode with fallback_to_deterministic=True degrades gracefully on invalid JSON
    async def broken_eval(_sys: str, _usr: str) -> str:
        return "not json at all"

    fb_plugin = IterationSummaryPlugin(
        config={"mode": "llm", "fallback_to_deterministic": True},
        evaluator=broken_eval,
    )
    ctx2 = build_job_context(
        "job-iter-summary",
        job_dir,
        knowledge_state_path=ks_path,
        metadata={"iteration": 2},
    )
    res2 = await fb_plugin.run("after_iteration", ctx2)
    assert res2.status == "pass"
    assert res2.iteration == 2
    assert res2.metadata["mode_used"] == "deterministic"
    assert res2.metadata["fallback_used"] is True
    assert [a.path for a in res2.artifacts] == [
        "stages/iteration_summary/iter_2/summary.md",
        "provenance/subgroup_iter2.png",
    ]
    # Both iteration directories coexist without overwriting
    assert (job_dir / "stages" / "iteration_summary" / "iter_1" / "summary.md").is_file()
    assert (job_dir / "stages" / "iteration_summary" / "iter_2" / "summary.md").is_file()

    # With fallback_to_deterministic=False, parse errors propagate
    strict_plugin = IterationSummaryPlugin(
        config={"mode": "llm", "fallback_to_deterministic": False},
        evaluator=broken_eval,
    )
    with pytest.raises(ValueError, match="did not contain a JSON object"):
        await strict_plugin.run("after_iteration", ctx1)


def test_iteration_summary_loads_from_pipeline_toml_and_validates_config(tmp_path: Path) -> None:
    toml_path = tmp_path / "pipeline.toml"
    toml_path.write_text(
        """
[pipeline]
feedback_timeout_seconds = 1200
on_feedback_timeout = "continue"

[[plugins]]
name = "iteration_summary"
hooks = ["after_iteration"]
on_error = "warn"

[plugins.config]
mode = "deterministic"
""",
        encoding="utf-8",
    )
    cfg = load_pipeline_config(path=toml_path)
    registry = PluginRegistry.from_config(cfg)
    bindings = registry.plugins_for_hook("after_iteration")
    assert len(bindings) == 1
    assert isinstance(bindings[0].plugin, IterationSummaryPlugin)
    assert bindings[0].plugin.config.mode == "deterministic"

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        '[[plugins]]\nname = "iteration_summary"\n[plugins.config]\nunknown_key = 1\n',
        encoding="utf-8",
    )
    with pytest.raises(PluginConfigError, match="invalid iteration_summary config"):
        PluginRegistry.from_config(load_pipeline_config(path=bad_toml))
