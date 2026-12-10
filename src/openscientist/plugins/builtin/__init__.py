"""Built-in lifecycle hook plugins."""

from __future__ import annotations

from typing import Any

from openscientist.plugins.builtin.review_agent import (
    ReviewAgentConfig,
    ReviewAgentPlugin,
    ReviewDocument,
    ReviewVerdict,
)

# Maps short plugin name -> plugin class or factory callable.
BUILTIN_PLUGINS: dict[str, Any] = {
    ReviewAgentPlugin.name: ReviewAgentPlugin,
}

__all__ = [
    "BUILTIN_PLUGINS",
    "ReviewAgentConfig",
    "ReviewAgentPlugin",
    "ReviewDocument",
    "ReviewVerdict",
]
