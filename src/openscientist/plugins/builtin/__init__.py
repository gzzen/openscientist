"""Built-in lifecycle hook plugins."""

from __future__ import annotations

from typing import Any

from openscientist.plugins.builtin.iteration_summary import (
    IterationBriefing,
    IterationSummaryConfig,
    IterationSummaryPlugin,
)
from openscientist.plugins.builtin.review_agent import (
    ReviewAgentConfig,
    ReviewAgentPlugin,
    ReviewDocument,
    ReviewVerdict,
)

# Maps short plugin name -> plugin class or factory callable.
BUILTIN_PLUGINS: dict[str, Any] = {
    IterationSummaryPlugin.name: IterationSummaryPlugin,
    ReviewAgentPlugin.name: ReviewAgentPlugin,
}

__all__ = [
    "BUILTIN_PLUGINS",
    "IterationBriefing",
    "IterationSummaryConfig",
    "IterationSummaryPlugin",
    "ReviewAgentConfig",
    "ReviewAgentPlugin",
    "ReviewDocument",
    "ReviewVerdict",
]
