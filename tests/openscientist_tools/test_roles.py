from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path


def _names(
    tmp_path: Path,
    role: str,
    server_env: Callable[..., dict[str, str]],
) -> set[str]:
    env = server_env(
        tmp_path,
        OPENSCIENTIST_TOOL_ROLE=role,
        OPENSCIENTIST_USE_HYPOTHESES="1",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from openscientist_tools.server import mcp; "
            "print(','.join(sorted(mcp._tool_manager._tools)))",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return set(result.stdout.strip().split(","))


def test_review_role_is_read_only_for_analysis_state(
    tmp_path: Path,
    server_env: Callable[..., dict[str, str]],
) -> None:
    names = _names(tmp_path, "review", server_env)
    assert {"execute_code", "search_pubmed", "submit_review_result"} <= names
    assert (
        not {
            "update_knowledge_state",
            "add_hypothesis",
            "update_hypothesis",
            "save_iteration_summary",
            "set_consensus_answer",
            "set_status",
            "set_job_title",
        }
        & names
    )


def test_revision_role_cannot_create_hypotheses(
    tmp_path: Path,
    server_env: Callable[..., dict[str, str]],
) -> None:
    names = _names(tmp_path, "revision", server_env)
    assert {
        "update_knowledge_state",
        "update_hypothesis",
        "record_review_issue_finding",
        "close_review_issue",
    } <= names
    assert "add_hypothesis" not in names
    assert (
        not {
            "save_iteration_summary",
            "set_consensus_answer",
            "set_status",
            "set_job_title",
        }
        & names
    )
