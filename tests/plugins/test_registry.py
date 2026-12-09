"""Tests for openscientist.plugins.registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from openscientist.plugins.contracts import (
    HookName,
    JobContext,
    PluginConfigError,
    StageResult,
)
from openscientist.plugins.registry import (
    PIPELINE_CONFIG_ENV,
    PipelineConfig,
    PluginRegistry,
    install_job_pipeline_config,
    load_pipeline_config,
)


class SampleConfigPlugin:
    """Plugin using a ``config`` keyword constructor."""

    name = "sample_config"
    hooks: tuple[HookName, ...] = ("after_report",)

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        return StageResult(status="pass", summary=str(self.config.get("note", "")))


class SampleFromConfigPlugin:
    """Plugin using a ``from_config`` classmethod."""

    name = "sample_from_config"
    hooks: tuple[HookName, ...] = ("after_report", "on_job_complete")

    def __init__(self, model: str) -> None:
        self.model = model

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> SampleFromConfigPlugin:
        return cls(model=str(config.get("model", "default-model")))

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        return StageResult(status="pass", metadata={"model": self.model})


class SampleZeroArgPlugin:
    """Plugin with a zero-arg constructor."""

    name = "sample_zero_arg"
    hooks: tuple[HookName, ...] = ("on_job_complete",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        return StageResult(status="pass")


class NotAPlugin:
    """Object that does not satisfy the StagePlugin protocol."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config


def test_load_pipeline_config_defaults_when_missing_or_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PIPELINE_CONFIG_ENV, raising=False)

    cfg = load_pipeline_config(workspace_dir=tmp_path)
    assert cfg == PipelineConfig()
    assert cfg.pipeline.max_revision_rounds == 2
    assert cfg.pipeline.max_revision_iterations == 3
    assert cfg.pipeline.default_timeout_seconds == 300.0
    assert cfg.plugins == []

    with pytest.raises(PluginConfigError, match="not found"):
        load_pipeline_config(workspace_dir=tmp_path, missing_ok=False)

    empty_toml = tmp_path / "pipeline.toml"
    empty_toml.write_text("", encoding="utf-8")
    assert load_pipeline_config(workspace_dir=tmp_path) == PipelineConfig()


def test_load_pipeline_config_precedence_explicit_workspace_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / "env_pipeline.toml"
    env_file.write_text("[pipeline]\nmax_revision_rounds = 5\n", encoding="utf-8")
    monkeypatch.setenv(PIPELINE_CONFIG_ENV, str(env_file))

    workspace = tmp_path / "job-1"
    workspace.mkdir()
    assert load_pipeline_config(workspace_dir=workspace).pipeline.max_revision_rounds == 5

    ws_file = workspace / "pipeline.toml"
    ws_file.write_text("[pipeline]\nmax_revision_rounds = 4\n", encoding="utf-8")
    assert load_pipeline_config(workspace_dir=workspace).pipeline.max_revision_rounds == 4

    explicit_file = tmp_path / "explicit.toml"
    explicit_file.write_text("[pipeline]\nmax_revision_rounds = 1\n", encoding="utf-8")
    assert (
        load_pipeline_config(
            path=explicit_file, workspace_dir=workspace
        ).pipeline.max_revision_rounds
        == 1
    )


def test_load_pipeline_config_rejects_invalid_toml_unknown_keys_and_duplicates(
    tmp_path: Path,
) -> None:
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[pipeline\nbroken", encoding="utf-8")
    with pytest.raises(PluginConfigError, match="failed to read pipeline config"):
        load_pipeline_config(path=bad_toml)

    unknown_key = tmp_path / "unknown.toml"
    unknown_key.write_text("[pipeline]\nnot_a_real_setting = 1\n", encoding="utf-8")
    with pytest.raises(PluginConfigError, match="invalid pipeline config"):
        load_pipeline_config(path=unknown_key)

    dup_toml = tmp_path / "dup.toml"
    dup_toml.write_text(
        '[[plugins]]\nname = "dup"\n[[plugins]]\nname = "dup"\n',
        encoding="utf-8",
    )
    with pytest.raises(PluginConfigError, match="duplicate plugin name"):
        load_pipeline_config(path=dup_toml)


def test_registry_from_config_loads_targets_builtins_and_skips_disabled(tmp_path: Path) -> None:
    toml_path = tmp_path / "pipeline.toml"
    toml_path.write_text(
        f"""
[pipeline]
max_revision_rounds = 3
max_revision_iterations = 4
default_timeout_seconds = 120.0

[[plugins]]
name = "first_plugin"
target = "{__name__}:SampleConfigPlugin"
on_error = "abort"
timeout_seconds = 45.0

[plugins.config]
note = "hello"

[[plugins]]
name = "disabled_plugin"
enabled = false
target = "does.not.exist:NeverImported"

[[plugins]]
name = "from_cfg_builtin"
hooks = ["on_job_complete"]

[plugins.config]
model = "critic-v1"

[[plugins]]
name = "zero_arg"
target = "{__name__}:SampleZeroArgPlugin"
""",
        encoding="utf-8",
    )

    cfg = load_pipeline_config(path=toml_path)
    registry = PluginRegistry.from_config(
        cfg,
        builtins={"from_cfg_builtin": SampleFromConfigPlugin},
    )

    assert [b.name for b in registry.all_plugins()] == [
        "first_plugin",
        "from_cfg_builtin",
        "zero_arg",
    ]

    after_report = registry.plugins_for_hook("after_report")
    assert len(after_report) == 1
    assert after_report[0].name == "first_plugin"
    assert after_report[0].on_error == "abort"
    assert after_report[0].timeout_seconds == 45.0
    assert isinstance(after_report[0].plugin, SampleConfigPlugin)
    assert after_report[0].plugin.config == {"note": "hello"}

    on_complete = registry.plugins_for_hook("on_job_complete")
    assert [b.name for b in on_complete] == ["from_cfg_builtin", "zero_arg"]
    assert on_complete[0].timeout_seconds == 120.0
    assert isinstance(on_complete[0].plugin, SampleFromConfigPlugin)
    assert on_complete[0].plugin.model == "critic-v1"


def test_registry_rejects_bad_targets_and_invalid_plugins(tmp_path: Path) -> None:
    missing_builtin = tmp_path / "missing_builtin.toml"
    missing_builtin.write_text('[[plugins]]\nname = "unknown_builtin"\n', encoding="utf-8")
    with pytest.raises(PluginConfigError, match="not a registered built-in"):
        PluginRegistry.from_config(load_pipeline_config(path=missing_builtin))

    bad_target_fmt = tmp_path / "bad_fmt.toml"
    bad_target_fmt.write_text(
        '[[plugins]]\nname = "p1"\ntarget = "no_colon_here"\n', encoding="utf-8"
    )
    with pytest.raises(PluginConfigError, match="expected 'module.path:Attribute'"):
        PluginRegistry.from_config(load_pipeline_config(path=bad_target_fmt))

    missing_import = tmp_path / "missing_import.toml"
    missing_import.write_text(
        '[[plugins]]\nname = "p1"\ntarget = "openscientist.plugins.nope:Missing"\n',
        encoding="utf-8",
    )
    with pytest.raises(PluginConfigError, match="failed to import target"):
        PluginRegistry.from_config(load_pipeline_config(path=missing_import))

    not_a_plugin = tmp_path / "not_a_plugin.toml"
    not_a_plugin.write_text(
        f'[[plugins]]\nname = "p1"\ntarget = "{__name__}:NotAPlugin"\n',
        encoding="utf-8",
    )
    with pytest.raises(PluginConfigError, match="StagePlugin protocol"):
        PluginRegistry.from_config(load_pipeline_config(path=not_a_plugin))

    zero_arg_with_cfg = tmp_path / "zero_arg_cfg.toml"
    zero_arg_with_cfg.write_text(
        f'[[plugins]]\nname = "p1"\ntarget = "{__name__}:SampleZeroArgPlugin"\n'
        "[plugins.config]\nextra = 1\n",
        encoding="utf-8",
    )
    with pytest.raises(PluginConfigError, match="accepts no config parameters"):
        PluginRegistry.from_config(load_pipeline_config(path=zero_arg_with_cfg))


def test_registry_programmatic_registration_guards() -> None:
    registry = PluginRegistry(default_timeout_seconds=60.0)
    plugin = SampleZeroArgPlugin()
    bound = registry.register(plugin)
    assert bound.name == "sample_zero_arg"
    assert bound.timeout_seconds == 60.0

    with pytest.raises(PluginConfigError, match="duplicate plugin registration"):
        registry.register(plugin)

    with pytest.raises(PluginConfigError, match="at least one hook"):
        registry.register(plugin, name="no_hooks", hooks=())

    with pytest.raises(PluginConfigError, match="timeout_seconds"):
        registry.register(plugin, name="bad_timeout", timeout_seconds=0)


def test_repo_root_pipeline_toml_is_valid_and_disabled_by_default() -> None:
    repo_toml = Path(__file__).resolve().parents[2] / "pipeline.toml"
    cfg = load_pipeline_config(path=repo_toml, missing_ok=False)
    assert cfg.pipeline.max_revision_rounds == 2
    assert cfg.pipeline.max_revision_iterations == 3
    assert [p.name for p in cfg.plugins] == ["review_agent"]
    assert cfg.plugins[0].enabled is False
    # Zero enabled plugins by default preserves stock OpenScientist behavior.
    assert PluginRegistry.from_config(cfg).all_plugins() == ()


def test_install_job_pipeline_config_resolution_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PIPELINE_CONFIG_ENV, raising=False)
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    job_dir = tmp_path / "job-1"
    job_dir.mkdir()
    assert install_job_pipeline_config(job_dir) is None
    assert not (job_dir / "pipeline.toml").exists()

    # Falls back to cwd/pipeline.toml when present.
    cwd_toml = empty_cwd / "pipeline.toml"
    cwd_toml.write_text("[pipeline]\nmax_revision_rounds = 1\n", encoding="utf-8")
    installed = install_job_pipeline_config(job_dir)
    assert installed == job_dir / "pipeline.toml"
    assert load_pipeline_config(workspace_dir=job_dir).pipeline.max_revision_rounds == 1

    # Explicit OPENSCIENTIST_PIPELINE_CONFIG overrides cwd/pipeline.toml.
    env_toml = tmp_path / "custom.toml"
    env_toml.write_text("[pipeline]\nmax_revision_rounds = 4\n", encoding="utf-8")
    monkeypatch.setenv(PIPELINE_CONFIG_ENV, str(env_toml))
    install_job_pipeline_config(job_dir)
    assert load_pipeline_config(workspace_dir=job_dir).pipeline.max_revision_rounds == 4

    # Invalid TOML raises PluginConfigError before writing.
    broken = tmp_path / "broken.toml"
    broken.write_text("[pipeline\nbroken", encoding="utf-8")
    with pytest.raises(PluginConfigError):
        install_job_pipeline_config(job_dir, source=broken)
