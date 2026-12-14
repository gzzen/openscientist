"""TOML pipeline configuration and lifecycle plugin registry."""

from __future__ import annotations

import importlib
import inspect
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from openscientist.plugins.builtin import BUILTIN_PLUGINS
from openscientist.plugins.contracts import (
    HookName,
    OnErrorPolicy,
    PluginConfigError,
    StagePlugin,
)
from openscientist.plugins.workspace import _atomic_write_bytes, validate_plugin_name

PIPELINE_CONFIG_ENV = "OPENSCIENTIST_PIPELINE_CONFIG"
PIPELINE_CONFIG_FILENAME = "pipeline.toml"

_VALID_HOOK_NAMES: frozenset[str] = frozenset(
    {
        "on_job_start",
        "after_iteration",
        "before_report",
        "after_report",
        "on_job_complete",
    }
)


FeedbackTimeoutPolicy = Literal["continue", "finish", "cancel"]


class PipelineSettings(BaseModel):
    """Pipeline-wide guardrails loaded from the ``[pipeline]`` section of ``pipeline.toml``."""

    model_config = ConfigDict(extra="forbid")

    max_revision_rounds: int = Field(
        default=2,
        ge=0,
        description="Maximum post-report review/revision rounds.",
    )
    max_revision_iterations: int = Field(
        default=3,
        ge=1,
        description="Maximum agent discovery iterations per revision round.",
    )
    default_timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        description="Default execution timeout in seconds for plugins without an explicit timeout.",
    )
    feedback_timeout_seconds: int = Field(
        default=900,
        ge=10,
        description="Seconds to wait in awaiting_feedback before applying on_feedback_timeout.",
    )
    on_feedback_timeout: FeedbackTimeoutPolicy = Field(
        default="continue",
        description="Action taken when feedback times out ('continue', 'finish', or 'cancel').",
    )


class PluginEntryConfig(BaseModel):
    """Single ``[[plugins]]`` entry in ``pipeline.toml``."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Registered plugin name.")
    enabled: bool = Field(default=True, description="Whether the plugin is active for this job.")
    target: str | None = Field(
        default=None,
        description="Host-side Python import path ('module.path:Attribute'); disallowed via API.",
    )
    hooks: list[HookName] | None = Field(
        default=None,
        description="Optional lifecycle hook override; defaults to the plugin's declared hooks.",
    )
    on_error: OnErrorPolicy = Field(
        default="warn",
        description="Failure policy when the plugin errors or times out ('warn' or 'abort').",
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Optional per-plugin execution timeout in seconds.",
    )
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Plugin-specific configuration dictionary matching the plugin's config_schema.",
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return validate_plugin_name(value)


class PipelineConfig(BaseModel):
    """Root schema for ``pipeline.toml``."""

    model_config = ConfigDict(extra="forbid")

    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    plugins: list[PluginEntryConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_unique_plugin_names(self) -> PipelineConfig:
        seen: set[str] = set()
        for entry in self.plugins:
            if entry.name in seen:
                raise ValueError(f"duplicate plugin name in pipeline config: {entry.name!r}")
            seen.add(entry.name)
        return self


def _resolve_config_path(
    path: Path | None,
    workspace_dir: Path | None,
) -> Path | None:
    if path is not None:
        return Path(path)
    if workspace_dir is not None:
        candidate = Path(workspace_dir) / PIPELINE_CONFIG_FILENAME
        if candidate.exists():
            return candidate
    env_path = os.environ.get(PIPELINE_CONFIG_ENV)  # env-ok
    if env_path:
        return Path(env_path)
    return None


def load_pipeline_config(
    path: Path | None = None,
    *,
    workspace_dir: Path | None = None,
    missing_ok: bool = True,
) -> PipelineConfig:
    """Load and validate ``pipeline.toml``.

    Resolution order: explicit ``path``, then ``workspace_dir/pipeline.toml`` if
    present, then the ``OPENSCIENTIST_PIPELINE_CONFIG`` environment variable.
    When no file is found and ``missing_ok`` is True, returns an empty default
    :class:`PipelineConfig`.
    """
    resolved = _resolve_config_path(path, workspace_dir)
    if resolved is None or not resolved.exists():
        if missing_ok:
            return PipelineConfig()
        target_label = str(resolved) if resolved is not None else PIPELINE_CONFIG_FILENAME
        raise PluginConfigError(f"pipeline configuration file not found: {target_label}")

    if resolved.is_symlink() or not resolved.is_file():
        raise PluginConfigError(f"invalid pipeline configuration file: {resolved}")

    try:
        raw_text = resolved.read_text(encoding="utf-8")
        raw_data = tomllib.loads(raw_text)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PluginConfigError(f"failed to read pipeline config {resolved}: {exc}") from exc

    try:
        return PipelineConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise PluginConfigError(f"invalid pipeline config {resolved}: {exc}") from exc


def install_job_pipeline_config(
    job_dir: Path,
    *,
    source: Path | None = None,
    config: PipelineConfig | None = None,
) -> Path | None:
    """Write a validated ``pipeline.toml`` into ``job_dir/pipeline.toml``.

    Resolution order: explicit ``config`` model, then explicit ``source`` path,
    then ``OPENSCIENTIST_PIPELINE_CONFIG``, then ``Path.cwd() / "pipeline.toml"``.
    Returns the destination path when installed, or ``None`` when none is configured.
    """
    dest = Path(job_dir) / PIPELINE_CONFIG_FILENAME
    if config is not None:
        from openscientist.plugins.profiles import dump_pipeline_toml

        toml_text = dump_pipeline_toml(config)
        _atomic_write_bytes(dest, toml_text.encode("utf-8"))
        # Confirm serialized file round-trips cleanly.
        load_pipeline_config(dest, missing_ok=False)
        return dest

    resolved: Path | None = None
    if source is not None:
        resolved = Path(source)
        if not resolved.exists():
            raise PluginConfigError(f"pipeline configuration file not found: {resolved}")
    else:
        env_path = os.environ.get(PIPELINE_CONFIG_ENV)  # env-ok
        if env_path:
            resolved = Path(env_path)
            if not resolved.exists():
                raise PluginConfigError(f"pipeline configuration file not found: {resolved}")
        else:
            default_path = Path.cwd() / PIPELINE_CONFIG_FILENAME
            if default_path.is_file() and not default_path.is_symlink():
                resolved = default_path

    if resolved is None:
        return None

    # Validate before copying so syntax/schema errors surface at job creation time.
    load_pipeline_config(resolved, missing_ok=False)
    _atomic_write_bytes(dest, resolved.read_bytes())
    return dest


@dataclass(frozen=True)
class BoundPlugin:
    """An instantiated plugin bound with its hooks, timeout, and failure policy."""

    name: str
    plugin: StagePlugin
    hooks: tuple[HookName, ...]
    on_error: OnErrorPolicy
    timeout_seconds: float
    config: dict[str, Any]


def _resolve_target(entry: PluginEntryConfig, builtins: Mapping[str, Any]) -> Any:
    if entry.target is None:
        if entry.name not in builtins:
            raise PluginConfigError(
                f"plugin {entry.name!r} has no target and is not a registered built-in plugin"
            )
        return builtins[entry.name]

    module_name, sep, attr_path = entry.target.partition(":")
    if not sep or not module_name or not attr_path:
        raise PluginConfigError(
            f"invalid plugin target {entry.target!r} for {entry.name!r}: "
            "expected 'module.path:Attribute'"
        )
    try:
        obj: Any = importlib.import_module(module_name)
        for attr in attr_path.split("."):
            obj = getattr(obj, attr)
    except (ImportError, AttributeError) as exc:
        raise PluginConfigError(
            f"failed to import target {entry.target!r} for plugin {entry.name!r}: {exc}"
        ) from exc
    return obj


def _instantiate_plugin(target_obj: Any, entry: PluginEntryConfig) -> StagePlugin:
    cfg = dict(entry.config)
    try:
        if hasattr(target_obj, "from_config") and callable(target_obj.from_config):
            instance: Any = target_obj.from_config(cfg)
        elif callable(target_obj):
            sig = inspect.signature(target_obj)
            params = list(sig.parameters.values())
            accepts_config_kw = any(
                p.name == "config"
                and p.kind
                in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                for p in params
            )
            accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
            positional = [
                p
                for p in params
                if p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]

            if accepts_config_kw or accepts_var_kw:
                instance = target_obj(config=cfg)
            elif not params:
                if cfg:
                    raise PluginConfigError(
                        f"plugin {entry.name!r} accepts no config parameters, "
                        f"but config keys were provided: {sorted(cfg)}"
                    )
                instance = target_obj()
            elif len(positional) == 1:
                instance = target_obj(cfg)
            else:
                raise PluginConfigError(
                    f"plugin target for {entry.name!r} has unsupported signature {sig}; "
                    "define from_config(cls, config), __init__(self, config=...), or a zero-arg constructor"
                )
        elif isinstance(target_obj, StagePlugin):
            if cfg:
                raise PluginConfigError(
                    f"plugin {entry.name!r} resolved to an already-instantiated object "
                    "and cannot accept [plugins.config] overrides"
                )
            instance = target_obj
        else:
            raise PluginConfigError(
                f"target for plugin {entry.name!r} is neither callable nor a StagePlugin"
            )
    except PluginConfigError:
        raise
    except Exception as exc:
        raise PluginConfigError(
            f"failed to instantiate plugin {entry.name!r}: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(instance, StagePlugin):
        raise PluginConfigError(
            f"plugin {entry.name!r} instantiated as {type(instance).__name__}, "
            "which does not satisfy the StagePlugin protocol"
        )
    return instance


class PluginRegistry:
    """Holds instantiated, validated plugins ordered by declaration."""

    def __init__(self, *, default_timeout_seconds: float = 300.0) -> None:
        if default_timeout_seconds <= 0:
            raise PluginConfigError("default_timeout_seconds must be > 0")
        self._default_timeout_seconds = default_timeout_seconds
        self._bindings: list[BoundPlugin] = []
        self._names: set[str] = set()

    def register(
        self,
        plugin: StagePlugin,
        *,
        name: str | None = None,
        hooks: Sequence[HookName] | None = None,
        on_error: OnErrorPolicy = "warn",
        timeout_seconds: float | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> BoundPlugin:
        """Register an instantiated ``StagePlugin``."""
        if not isinstance(plugin, StagePlugin):
            raise PluginConfigError(f"expected StagePlugin instance, got {type(plugin).__name__}")
        resolved_name = name if name is not None else plugin.name
        try:
            validate_plugin_name(resolved_name)
        except ValueError as exc:
            raise PluginConfigError(str(exc)) from exc
        if resolved_name in self._names:
            raise PluginConfigError(f"duplicate plugin registration: {resolved_name!r}")

        resolved_hooks = tuple(hooks) if hooks is not None else tuple(plugin.hooks)
        if not resolved_hooks:
            raise PluginConfigError(f"plugin {resolved_name!r} must subscribe to at least one hook")
        invalid_hooks = [hook for hook in resolved_hooks if hook not in _VALID_HOOK_NAMES]
        if invalid_hooks:
            raise PluginConfigError(
                f"plugin {resolved_name!r} declared unknown hook(s): {invalid_hooks}"
            )

        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self._default_timeout_seconds
        )
        if effective_timeout <= 0:
            raise PluginConfigError(
                f"timeout_seconds for plugin {resolved_name!r} must be > 0, got {effective_timeout}"
            )

        binding = BoundPlugin(
            name=resolved_name,
            plugin=plugin,
            hooks=resolved_hooks,
            on_error=on_error,
            timeout_seconds=effective_timeout,
            config=dict(config) if config is not None else {},
        )
        self._bindings.append(binding)
        self._names.add(resolved_name)
        return binding

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig,
        *,
        builtins: Mapping[str, Any] | None = None,
    ) -> PluginRegistry:
        """Instantiate and register all enabled plugins from a ``PipelineConfig``."""
        builtin_map = BUILTIN_PLUGINS if builtins is None else builtins
        registry = cls(default_timeout_seconds=config.pipeline.default_timeout_seconds)
        for entry in config.plugins:
            if not entry.enabled:
                continue
            target_obj = _resolve_target(entry, builtin_map)
            instance = _instantiate_plugin(target_obj, entry)
            registry.register(
                instance,
                name=entry.name,
                hooks=entry.hooks,
                on_error=entry.on_error,
                timeout_seconds=entry.timeout_seconds,
                config=entry.config,
            )
        return registry

    def plugins_for_hook(self, hook: HookName) -> list[BoundPlugin]:
        """Return enabled plugins subscribed to ``hook`` in registration order."""
        return [binding for binding in self._bindings if hook in binding.hooks]

    def all_plugins(self) -> tuple[BoundPlugin, ...]:
        """Return all registered plugins in registration order."""
        return tuple(self._bindings)
