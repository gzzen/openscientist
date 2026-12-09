"""Built-in lifecycle hook plugins."""

from __future__ import annotations

from typing import Any

# Maps short plugin name -> plugin class or factory callable.
# Built-in plugins (such as review_agent in Milestone 3) register here.
BUILTIN_PLUGINS: dict[str, Any] = {}

__all__ = ["BUILTIN_PLUGINS"]
