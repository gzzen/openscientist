"""Built-in pipeline profiles, API override hardening, and TOML serialization."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import ValidationError

from openscientist.plugins.builtin import (
    BUILTIN_PLUGINS,
    IterationSummaryConfig,
    ReviewAgentConfig,
)
from openscientist.plugins.contracts import PluginConfigError
from openscientist.plugins.registry import (
    PipelineConfig,
    PipelineSettings,
    PluginEntryConfig,
)

API_MAX_REVISION_ROUNDS = 5
API_MAX_REVISION_ITERATIONS = 5
API_MAX_FEEDBACK_TIMEOUT_SECONDS = 7200

_FORBIDDEN_REVIEW_API_KEYS: frozenset[str] = frozenset({"base_url", "api_key_env"})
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
        if entry.name not in BUILTIN_PLUGINS:
            raise PluginConfigError(
                f"plugin {entry.name!r} is not an allowed built-in plugin "
                f"(allowed: {sorted(BUILTIN_PLUGINS)})"
            )
        if entry.name == "review_agent":
            forbidden = sorted(_FORBIDDEN_REVIEW_API_KEYS.intersection(entry.config))
            if forbidden:
                raise PluginConfigError(
                    f"review_agent config key(s) {forbidden} cannot be set via the API"
                )
            try:
                ReviewAgentConfig.model_validate(entry.config)
            except ValidationError as exc:
                raise PluginConfigError(f"invalid review_agent config: {exc}") from exc
        elif entry.name == "iteration_summary":
            forbidden = sorted(_FORBIDDEN_REVIEW_API_KEYS.intersection(entry.config))
            if forbidden:
                raise PluginConfigError(
                    f"iteration_summary config key(s) {forbidden} cannot be set via the API"
                )
            try:
                IterationSummaryConfig.model_validate(entry.config)
            except ValidationError as exc:
                raise PluginConfigError(f"invalid iteration_summary config: {exc}") from exc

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
