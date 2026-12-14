"""Built-in pipeline profiles, API override hardening, and TOML serialization."""

from __future__ import annotations

import copy
import inspect
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openscientist.plugins.builtin import BUILTIN_PLUGINS
from openscientist.plugins.catalog import (
    get_plugin_config_model,
    get_plugin_forbidden_api_keys,
)
from openscientist.plugins.contracts import HookName, OnErrorPolicy, PluginConfigError
from openscientist.plugins.registry import (
    PipelineConfig,
    PipelineSettings,
    PluginEntryConfig,
)

API_MAX_REVISION_ROUNDS = 5
API_MAX_REVISION_ITERATIONS = 5
API_MAX_FEEDBACK_TIMEOUT_SECONDS = 7200

_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _stock_profile() -> PipelineConfig:
    return PipelineConfig()


def _review_profile() -> PipelineConfig:
    return PipelineConfig(
        pipeline=PipelineSettings(
            max_revision_rounds=1,
            max_revision_iterations=2,
            default_timeout_seconds=300.0,
        ),
        plugins=[
            PluginEntryConfig(
                name="review_agent",
                enabled=True,
                hooks=["after_report"],
                on_error="warn",
                timeout_seconds=180.0,
                config={"rubric": "standard"},
            )
        ],
    )


def _strict_review_profile() -> PipelineConfig:
    return PipelineConfig(
        pipeline=PipelineSettings(
            max_revision_rounds=2,
            max_revision_iterations=3,
            default_timeout_seconds=300.0,
        ),
        plugins=[
            PluginEntryConfig(
                name="review_agent",
                enabled=True,
                hooks=["after_report"],
                on_error="warn",
                timeout_seconds=180.0,
                config={"rubric": "strict"},
            )
        ],
    )


def _interactive_profile() -> PipelineConfig:
    return PipelineConfig(
        pipeline=PipelineSettings(
            max_revision_rounds=0,
            max_revision_iterations=1,
            default_timeout_seconds=300.0,
            feedback_timeout_seconds=900,
            on_feedback_timeout="continue",
        ),
        plugins=[
            PluginEntryConfig(
                name="iteration_summary",
                enabled=True,
                hooks=["after_iteration"],
                on_error="warn",
                timeout_seconds=120.0,
                config={"mode": "llm"},
            )
        ],
    )


def _interactive_review_profile() -> PipelineConfig:
    return PipelineConfig(
        pipeline=PipelineSettings(
            max_revision_rounds=2,
            max_revision_iterations=3,
            default_timeout_seconds=300.0,
            feedback_timeout_seconds=900,
            on_feedback_timeout="continue",
        ),
        plugins=[
            PluginEntryConfig(
                name="iteration_summary",
                enabled=True,
                hooks=["after_iteration"],
                on_error="warn",
                timeout_seconds=120.0,
                config={"mode": "llm"},
            ),
            PluginEntryConfig(
                name="review_agent",
                enabled=True,
                hooks=["after_report"],
                on_error="warn",
                timeout_seconds=180.0,
                config={"rubric": "strict"},
            ),
        ],
    )


BUILTIN_PROFILES: dict[str, Callable[[], PipelineConfig]] = {
    "stock": _stock_profile,
    "review": _review_profile,
    "strict_review": _strict_review_profile,
    "interactive": _interactive_profile,
    "interactive_review": _interactive_review_profile,
}


@dataclass(frozen=True)
class BuiltinProfileMetadata:
    """Display metadata for a built-in pipeline profile."""

    label: str
    description: str


BUILTIN_PROFILE_METADATA: dict[str, BuiltinProfileMetadata] = {
    "stock": BuiltinProfileMetadata(
        label="Stock",
        description="Baseline OpenScientist discovery with no lifecycle plugins enabled.",
    ),
    "review": BuiltinProfileMetadata(
        label="Review",
        description=(
            "Runs an independent standard-rubric peer review after report generation "
            "(up to 1 revision round)."
        ),
    ),
    "strict_review": BuiltinProfileMetadata(
        label="Strict Review",
        description=(
            "Runs an independent strict-rubric peer review after report generation "
            "(up to 2 revision rounds)."
        ),
    ),
    "interactive": BuiltinProfileMetadata(
        label="Interactive",
        description=(
            "Generates per-iteration scientist briefings after each iteration; "
            "pair with co-investigate mode."
        ),
    ),
    "interactive_review": BuiltinProfileMetadata(
        label="Interactive + Review",
        description=(
            "Combines per-iteration scientist briefings with strict post-report peer review."
        ),
    ),
}


class ApiPluginEntry(BaseModel):
    """API-safe view of a plugin entry (omits host-only ``target``)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    enabled: bool = True
    hooks: list[HookName] | None = None
    on_error: OnErrorPolicy = "warn"
    timeout_seconds: float | None = Field(default=None, gt=0)
    config: dict[str, Any] = Field(default_factory=dict)


class ApiPipelineConfig(BaseModel):
    """API-safe view of a resolved pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    plugins: list[ApiPluginEntry] = Field(default_factory=list)


class BuiltinProfileDescriptor(BaseModel):
    """Metadata and API-safe resolved configuration for one built-in profile."""

    model_config = ConfigDict(extra="forbid")

    name: str
    label: str
    description: str
    config: ApiPipelineConfig


def _build_profile_descriptor(
    name: str,
    factory: Callable[[], PipelineConfig],
) -> BuiltinProfileDescriptor:
    meta = BUILTIN_PROFILE_METADATA.get(name)
    if meta is not None:
        label = meta.label
        description = meta.description
    else:
        label = name.replace("_", " ").title()
        doc = inspect.getdoc(factory) or ""
        description = doc.splitlines()[0].strip() if doc else ""

    resolved = factory()
    api_config = ApiPipelineConfig(
        pipeline=resolved.pipeline,
        plugins=[
            ApiPluginEntry(
                name=entry.name,
                enabled=entry.enabled,
                hooks=list(entry.hooks) if entry.hooks is not None else None,
                on_error=entry.on_error,
                timeout_seconds=entry.timeout_seconds,
                config=dict(entry.config),
            )
            for entry in resolved.plugins
        ],
    )
    return BuiltinProfileDescriptor(
        name=name,
        label=label,
        description=description,
        config=api_config,
    )


def get_builtin_profile_descriptor(
    name: str,
    *,
    profiles: Mapping[str, Callable[[], PipelineConfig]] | None = None,
) -> BuiltinProfileDescriptor | None:
    """Return the descriptor for a single built-in profile, or ``None`` if unknown."""
    profile_map = BUILTIN_PROFILES if profiles is None else profiles
    key = name.strip().lower()
    factory = profile_map.get(key)
    if factory is None:
        return None
    return _build_profile_descriptor(key, factory)


def list_builtin_profile_descriptors(
    profiles: Mapping[str, Callable[[], PipelineConfig]] | None = None,
) -> list[BuiltinProfileDescriptor]:
    """Return descriptors for all registered built-in profiles in declaration order."""
    profile_map = BUILTIN_PROFILES if profiles is None else profiles
    return [_build_profile_descriptor(name, factory) for name, factory in profile_map.items()]


def build_api_pipeline_settings_schema() -> dict[str, Any]:
    """Build an API-safe JSON Schema for ``pipeline_config.pipeline`` with API caps applied."""
    schema: dict[str, Any] = copy.deepcopy(PipelineSettings.model_json_schema())
    properties = schema.get("properties")
    if isinstance(properties, dict):
        caps = {
            "max_revision_rounds": API_MAX_REVISION_ROUNDS,
            "max_revision_iterations": API_MAX_REVISION_ITERATIONS,
            "feedback_timeout_seconds": API_MAX_FEEDBACK_TIMEOUT_SECONDS,
        }
        for field_name, cap in caps.items():
            field_schema = properties.get(field_name)
            if isinstance(field_schema, dict):
                field_schema["maximum"] = cap
    return schema


def _validate_api_config(config: PipelineConfig) -> PipelineConfig:
    """Enforce API security boundaries on a resolved ``PipelineConfig``."""
    if config.pipeline.max_revision_rounds > API_MAX_REVISION_ROUNDS:
        raise PluginConfigError(
            f"max_revision_rounds may not exceed {API_MAX_REVISION_ROUNDS} via the API"
        )
    if config.pipeline.max_revision_iterations > API_MAX_REVISION_ITERATIONS:
        raise PluginConfigError(
            f"max_revision_iterations may not exceed {API_MAX_REVISION_ITERATIONS} via the API"
        )
    if config.pipeline.feedback_timeout_seconds > API_MAX_FEEDBACK_TIMEOUT_SECONDS:
        raise PluginConfigError(
            f"feedback_timeout_seconds may not exceed {API_MAX_FEEDBACK_TIMEOUT_SECONDS} via the API"
        )

    for entry in config.plugins:
        if entry.target is not None:
            raise PluginConfigError(
                f"plugin {entry.name!r} may not specify a custom 'target' via the API"
            )
        target = BUILTIN_PLUGINS.get(entry.name)
        if target is None:
            raise PluginConfigError(
                f"plugin {entry.name!r} is not an allowed built-in plugin "
                f"(allowed: {sorted(BUILTIN_PLUGINS)})"
            )
        forbidden = sorted(get_plugin_forbidden_api_keys(target).intersection(entry.config))
        if forbidden:
            raise PluginConfigError(
                f"{entry.name} config key(s) {forbidden} cannot be set via the API"
            )
        config_model = get_plugin_config_model(target)
        if config_model is not None:
            try:
                config_model.model_validate(entry.config)
            except ValidationError as exc:
                raise PluginConfigError(f"invalid {entry.name} config: {exc}") from exc
        elif entry.config:
            raise PluginConfigError(
                f"{entry.name} does not accept config overrides via the API "
                f"(got keys: {sorted(entry.config)})"
            )

    return config


def _merge_plugin_entries(
    base_plugins: list[PluginEntryConfig],
    override_plugins: list[PluginEntryConfig],
) -> list[PluginEntryConfig]:
    merged: list[PluginEntryConfig] = list(base_plugins)
    index_by_name = {entry.name: idx for idx, entry in enumerate(merged)}
    for override in override_plugins:
        if override.name in index_by_name:
            idx = index_by_name[override.name]
            existing = merged[idx]
            combined_cfg = {**existing.config, **override.config}
            merged[idx] = override.model_copy(update={"config": combined_cfg})
        else:
            index_by_name[override.name] = len(merged)
            merged.append(override)
    return merged


def resolve_api_pipeline_config(
    *,
    profile: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> PipelineConfig | None:
    """Resolve and validate API-supplied ``pipeline_profile`` and ``pipeline_config`` overrides.

    Returns ``None`` when neither is specified so job creation falls back to the
    deployment's default ``pipeline.toml``.
    """
    if profile is None and overrides is None:
        return None

    if profile is not None:
        key = profile.strip().lower()
        factory = BUILTIN_PROFILES.get(key)
        if factory is None:
            raise PluginConfigError(
                f"unknown pipeline_profile {profile!r}; "
                f"choose one of: {', '.join(sorted(BUILTIN_PROFILES))}"
            )
        base = factory()
    else:
        base = PipelineConfig()

    if overrides is None:
        return _validate_api_config(base)

    try:
        parsed_overrides = PipelineConfig.model_validate(dict(overrides))
    except ValidationError as exc:
        raise PluginConfigError(f"invalid pipeline_config override: {exc}") from exc

    pipeline_raw = overrides.get("pipeline")
    if isinstance(pipeline_raw, Mapping):
        merged_settings = PipelineSettings.model_validate(
            {**base.pipeline.model_dump(), **dict(pipeline_raw)}
        )
    else:
        merged_settings = base.pipeline

    plugins_raw = overrides.get("plugins")
    if plugins_raw is not None:
        merged_plugins = _merge_plugin_entries(base.plugins, parsed_overrides.plugins)
    else:
        merged_plugins = list(base.plugins)

    resolved = PipelineConfig(pipeline=merged_settings, plugins=merged_plugins)
    return _validate_api_config(resolved)


def _toml_key(key: str) -> str:
    return key if _BARE_TOML_KEY_RE.fullmatch(key) else json.dumps(key)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PluginConfigError(f"non-finite float cannot be serialized to TOML: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items = [
            f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items() if v is not None
        ]
        return "{ " + ", ".join(items) + " }"
    raise PluginConfigError(
        f"unsupported value type for TOML serialization: {type(value).__name__}"
    )


def dump_pipeline_toml(config: PipelineConfig) -> str:
    """Serialize a ``PipelineConfig`` to canonical TOML."""
    lines: list[str] = [
        "[pipeline]",
        f"max_revision_rounds = {_toml_value(config.pipeline.max_revision_rounds)}",
        f"max_revision_iterations = {_toml_value(config.pipeline.max_revision_iterations)}",
        f"default_timeout_seconds = {_toml_value(config.pipeline.default_timeout_seconds)}",
        f"feedback_timeout_seconds = {_toml_value(config.pipeline.feedback_timeout_seconds)}",
        f"on_feedback_timeout = {_toml_value(config.pipeline.on_feedback_timeout)}",
    ]

    for entry in config.plugins:
        lines.extend(
            [
                "",
                "[[plugins]]",
                f"name = {_toml_value(entry.name)}",
                f"enabled = {_toml_value(entry.enabled)}",
            ]
        )
        if entry.target is not None:
            lines.append(f"target = {_toml_value(entry.target)}")
        if entry.hooks is not None:
            lines.append(f"hooks = {_toml_value(entry.hooks)}")
        lines.append(f"on_error = {_toml_value(entry.on_error)}")
        if entry.timeout_seconds is not None:
            lines.append(f"timeout_seconds = {_toml_value(entry.timeout_seconds)}")

        cfg_items = [(k, v) for k, v in entry.config.items() if v is not None]
        if cfg_items:
            lines.extend(["", "[plugins.config]"])
            for key, val in cfg_items:
                lines.append(f"{_toml_key(key)} = {_toml_value(val)}")

    return "\n".join(lines) + "\n"
