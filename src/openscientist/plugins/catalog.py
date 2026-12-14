"""Built-in plugin catalog and API-safe JSON Schema introspection."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Collection, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from openscientist.plugins.builtin import BUILTIN_PLUGINS
from openscientist.plugins.builtin._llm_client import LLM_API_FORBIDDEN_CONFIG_KEYS
from openscientist.plugins.contracts import HookName
from openscientist.plugins.registry import PluginEntryConfig

DEFAULT_API_FORBIDDEN_PLUGIN_CONFIG_KEYS: frozenset[str] = LLM_API_FORBIDDEN_CONFIG_KEYS


class BuiltinPluginDescriptor(BaseModel):
    """Discovery metadata and API-safe config JSON Schema for one built-in plugin."""

    model_config = ConfigDict(extra="forbid")

    name: str
    display_name: str
    description: str
    hooks: list[HookName] = Field(default_factory=list)
    config_schema: dict[str, Any] = Field(default_factory=dict)


def get_plugin_config_model(target: Any) -> type[BaseModel] | None:
    """Return the Pydantic config model declared on ``target``, if any."""
    candidate = getattr(target, "config_model", None)
    if isinstance(candidate, type) and issubclass(candidate, BaseModel):
        return candidate
    return None


def get_plugin_forbidden_api_keys(target: Any) -> frozenset[str]:
    """Return config keys forbidden over the HTTP API for ``target``."""
    raw_extra = getattr(target, "api_forbidden_config_keys", ())
    extra = frozenset(str(key) for key in raw_extra)
    return DEFAULT_API_FORBIDDEN_PLUGIN_CONFIG_KEYS | extra


def build_api_config_schema(
    model_cls: type[BaseModel] | None,
    *,
    forbidden_keys: Collection[str] = (),
) -> dict[str, Any]:
    """Build an API-safe JSON Schema for a plugin's ``config`` dictionary."""
    if model_cls is None:
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    schema: dict[str, Any] = copy.deepcopy(model_cls.model_json_schema())
    blocked = set(forbidden_keys)
    if not blocked:
        return schema

    properties = schema.get("properties")
    if isinstance(properties, dict):
        for key in blocked:
            properties.pop(key, None)

    required = schema.get("required")
    if isinstance(required, list):
        filtered = [key for key in required if key not in blocked]
        if filtered:
            schema["required"] = filtered
        else:
            schema.pop("required", None)

    return schema


def build_api_plugin_entry_schema(
    builtins: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an API-safe JSON Schema for a ``pipeline_config.plugins[]`` entry."""
    builtin_map = BUILTIN_PLUGINS if builtins is None else builtins
    schema = build_api_config_schema(PluginEntryConfig, forbidden_keys=("target",))
    properties = schema.get("properties")
    if isinstance(properties, dict):
        name_prop = properties.get("name")
        if isinstance(name_prop, dict):
            name_prop["enum"] = sorted(builtin_map)
    return schema


def _build_plugin_descriptor(name: str, target: Any) -> BuiltinPluginDescriptor:
    raw_display = getattr(target, "display_name", None)
    display_name = (
        raw_display.strip()
        if isinstance(raw_display, str) and raw_display.strip()
        else name.replace("_", " ").title()
    )

    raw_desc = getattr(target, "description", None)
    if isinstance(raw_desc, str) and raw_desc.strip():
        description = raw_desc.strip()
    else:
        doc = inspect.getdoc(target) or ""
        description = doc.splitlines()[0].strip() if doc else ""

    raw_hooks = getattr(target, "hooks", ())
    hooks: list[HookName] = list(raw_hooks) if raw_hooks else []

    config_model = get_plugin_config_model(target)
    forbidden_keys = get_plugin_forbidden_api_keys(target)
    config_schema = build_api_config_schema(config_model, forbidden_keys=forbidden_keys)

    return BuiltinPluginDescriptor(
        name=name,
        display_name=display_name,
        description=description,
        hooks=hooks,
        config_schema=config_schema,
    )


def get_builtin_plugin_descriptor(
    name: str,
    *,
    builtins: Mapping[str, Any] | None = None,
) -> BuiltinPluginDescriptor | None:
    """Return the descriptor for a single built-in plugin, or ``None`` if unknown."""
    builtin_map = BUILTIN_PLUGINS if builtins is None else builtins
    key = name.strip()
    target = builtin_map.get(key)
    if target is None:
        return None
    return _build_plugin_descriptor(key, target)


def list_builtin_plugin_descriptors(
    builtins: Mapping[str, Any] | None = None,
) -> list[BuiltinPluginDescriptor]:
    """Return descriptors for all registered built-in plugins sorted by name."""
    builtin_map = BUILTIN_PLUGINS if builtins is None else builtins
    return [_build_plugin_descriptor(name, builtin_map[name]) for name in sorted(builtin_map)]
