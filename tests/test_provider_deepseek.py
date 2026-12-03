"""Tests for DeepSeek's hosted Responses API provider."""

from __future__ import annotations

import json
import tomllib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openscientist.providers.base import (
    AirgapEgress,
    CodexCompatible,
    LlmUpstream,
    StaticHeadersSigning,
)
from openscientist.providers.deepseek import MODEL_CATALOG_PATH, DeepSeekProvider


def _settings(
    *,
    key: str | None = "sk-deepseek",
    model: str | None = None,
    harness: str = "auto",
) -> SimpleNamespace:
    return SimpleNamespace(
        provider=SimpleNamespace(
            deepseek_api_key=key,
            model=model,
            harness=harness,
        )
    )


def _provider(
    *,
    key: str | None = "sk-deepseek",
    model: str | None = None,
    harness: str = "auto",
) -> DeepSeekProvider:
    with patch(
        "openscientist.providers.deepseek.get_settings",
        return_value=_settings(key=key, model=model, harness=harness),
    ):
        return DeepSeekProvider()


def test_identity_and_family() -> None:
    provider = _provider()
    assert provider.id == "deepseek"
    assert provider.display_name == "DeepSeek API"
    assert isinstance(provider, CodexCompatible)


def test_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    settings = _settings(key=None).provider
    assert DeepSeekProvider.required_config_errors(settings) == [
        "DEEPSEEK_API_KEY is required for the DeepSeek provider."
    ]


def test_default_and_configured_models() -> None:
    with patch("openscientist.providers.deepseek.get_settings", return_value=_settings()):
        assert DeepSeekProvider().codex_model_name() == "deepseek-flash"
    with patch(
        "openscientist.providers.deepseek.get_settings",
        return_value=_settings(model="deepseek-v4-pro"),
    ):
        assert DeepSeekProvider().codex_model_name() == "deepseek-v4-pro"


def test_accepts_only_current_deepseek_models() -> None:
    assert DeepSeekProvider.validate_model_format(None) is None
    assert DeepSeekProvider.validate_model_format("deepseek-flash") is None
    assert DeepSeekProvider.validate_model_format("deepseek-v4-pro") is None
    assert DeepSeekProvider.validate_model_format("deepseek-chat")
    assert DeepSeekProvider.validate_model_format("gpt-4o")


def test_container_environment_carries_the_key_for_the_proxy_to_replace() -> None:
    assert DeepSeekProvider.container_env(_settings().provider) == {
        "DEEPSEEK_API_KEY": "sk-deepseek"
    }


def test_codex_config_uses_the_direct_endpoint_without_a_proxy(monkeypatch) -> None:
    monkeypatch.delenv("OPENSCIENTIST_LLM_PROXY_URL", raising=False)
    with patch("openscientist.providers.deepseek.get_settings", return_value=_settings()):
        config = tomllib.loads("\n".join(DeepSeekProvider().codex_config_overrides()))

    provider = config["model_providers"]["deepseek"]
    assert config["model_catalog_json"] == MODEL_CATALOG_PATH.as_posix()
    assert provider == {
        "name": "DeepSeek API",
        "base_url": "https://api.deepseek.com",
        "env_key": "DEEPSEEK_API_KEY",
        "wire_api": "responses",
    }


def test_codex_config_uses_the_proxy_when_routed(monkeypatch) -> None:
    monkeypatch.setenv("OPENSCIENTIST_LLM_PROXY_URL", "http://openscientist:8081")
    with patch("openscientist.providers.deepseek.get_settings", return_value=_settings()):
        config = tomllib.loads("\n".join(DeepSeekProvider().codex_config_overrides()))

    assert config["model_providers"]["deepseek"]["base_url"] == "http://openscientist:8081"


def test_model_catalog_declares_both_supported_models() -> None:
    catalog = json.loads(MODEL_CATALOG_PATH.read_text("utf-8"))
    models = catalog["models"]
    assert isinstance(models, list)
    assert [model["slug"] for model in models] == ["deepseek-flash", "deepseek-v4-pro"]
    assert all(model["base_instructions"] for model in models)
    assert models[0]["input_modalities"] == ["text", "image"]
    assert models[1]["input_modalities"] == ["text"]


def test_upstream_and_proxy_use_the_real_key_only_in_the_web(monkeypatch) -> None:
    with patch("openscientist.providers.deepseek.get_settings", return_value=_settings()):
        provider = DeepSeekProvider()
        assert provider.llm_upstream() == LlmUpstream(
            "https://api.deepseek.com",
            StaticHeadersSigning({"authorization": "Bearer sk-deepseek"}),
        )
        env = provider.proxied_container_env(
            proxy_base_url="http://openscientist:8081", placeholder="job-1.tok"
        )
    assert env["DEEPSEEK_API_KEY"] == "job-1.tok"
    assert env["OPENSCIENTIST_LLM_PROXY_URL"] == "http://openscientist:8081"
    assert "sk-deepseek" not in env.values()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "job-1.tok")
    with patch("openscientist.providers.deepseek.get_settings", return_value=_settings()):
        assert DeepSeekProvider().codex_sdk_env() == {"DEEPSEEK_API_KEY": "job-1.tok"}


def test_air_gap_proxies_and_the_omp_harness_is_refused() -> None:
    with patch("openscientist.providers.deepseek.get_settings", return_value=_settings()):
        provider = DeepSeekProvider()
        assert provider.airgap_egress().mode is AirgapEgress.PROXY
        assert provider.harness_routing_error() is None

    with patch(
        "openscientist.providers.deepseek.get_settings",
        return_value=_settings(harness="omp"),
    ):
        assert "Codex harness" in (DeepSeekProvider().harness_routing_error() or "")


def test_live_check_reads_the_model_listing_without_echoing_the_key(monkeypatch) -> None:
    seen: dict[str, object] = {}

    class _Response:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"data": [{"id": "deepseek-flash"}, {"id": "deepseek-v4-pro"}]}

    def get(url: str, *, headers: dict[str, str], timeout: int) -> _Response:
        seen.update(url=url, headers=headers, timeout=timeout)
        return _Response()

    monkeypatch.setattr("requests.get", get)
    result = DeepSeekProvider.live_check("deepseek", {"DEEPSEEK_API_KEY": "sk-secret-deepseek"})
    assert result.ok
    assert "2 models" in result.detail
    assert seen["url"] == "https://api.deepseek.com/models"
    assert seen["headers"] == {"authorization": "Bearer sk-secret-deepseek"}
    assert "sk-secret-deepseek" not in result.detail


def test_cost_info_is_unavailable() -> None:
    info = _provider().get_cost_info()
    assert info.month_spend_usd is None
    assert info.recent_spend_usd is None


def test_get_provider_selects_deepseek(monkeypatch) -> None:
    from openscientist.providers import get_provider
    from openscientist.settings import clear_settings_cache

    monkeypatch.setenv("OPENSCIENTIST_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek")
    clear_settings_cache()
    try:
        assert isinstance(get_provider(), DeepSeekProvider)
    finally:
        clear_settings_cache()
