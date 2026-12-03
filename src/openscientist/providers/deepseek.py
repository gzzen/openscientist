"""DeepSeek API provider (drives the Codex agent over Responses).

DeepSeek serves the OpenAI Responses protocol at ``https://api.deepseek.com``.
Its public models need a custom Codex catalog, so each job writes the catalog
bundled here into its private ``CODEX_HOME``. The catalog follows DeepSeek's
official Codex integration guide at
https://api-docs.deepseek.com/quick_start/agent_integrations/codex/.
"""

from __future__ import annotations

import os
from pathlib import Path

from openscientist.providers.base import (
    LLM_PROXY_URL_ENV,
    AirgapEgress,
    AirgapPosture,
    CodexCompatible,
    CostInfo,
    LiveCheckResult,
    LlmUpstream,
    SetupQuestion,
    StaticHeadersSigning,
    _listing_live_check,
    env_from_pairs,
)
from openscientist.settings import ProviderSettings, get_settings

_BASE_URL = "https://api.deepseek.com"
_DEFAULT_MODEL = "deepseek-flash"
_SUPPORTED_MODELS = ("deepseek-flash", "deepseek-v4-pro")
MODEL_CATALOG_PATH = Path(__file__).with_name("deepseek_models.json").resolve()


class DeepSeekProvider(CodexCompatible):
    """DeepSeek's hosted API as a Codex backend."""

    @property
    def id(self) -> str:
        return "deepseek"

    display_name = "DeepSeek API"
    credential_env_keys = ("DEEPSEEK_API_KEY",)

    @classmethod
    def container_env(cls, provider: ProviderSettings) -> dict[str, str]:
        return env_from_pairs([("DEEPSEEK_API_KEY", provider.deepseek_api_key)])

    def validate_required_config(self) -> list[str]:
        return self.config_errors(get_settings().provider)

    @classmethod
    def required_config_errors(cls, provider: ProviderSettings) -> list[str]:
        if provider.deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY"):
            return []
        return ["DEEPSEEK_API_KEY is required for the DeepSeek provider."]

    @classmethod
    def setup_questions(cls) -> tuple[SetupQuestion, ...]:
        return (
            SetupQuestion("DEEPSEEK_API_KEY", kind="secret"),
            SetupQuestion(
                "OPENSCIENTIST_MODEL",
                help=("deepseek-flash (default, supports images) or deepseek-v4-pro"),
            ),
        )

    @classmethod
    def validate_model_format(cls, model: str | None) -> str | None:
        if model is None or model in _SUPPORTED_MODELS:
            return None
        return cls.model_format_error(
            model,
            r"^deepseek-(?:flash|v4-pro)$",
            "a supported DeepSeek model id (deepseek-flash or deepseek-v4-pro)",
        )

    @classmethod
    def _live_check(cls, p: ProviderSettings) -> LiveCheckResult:
        if not p.deepseek_api_key:
            return LiveCheckResult(ok=False, detail="DEEPSEEK_API_KEY is required.")
        return _listing_live_check(
            f"{_BASE_URL}/models",
            {"authorization": f"Bearer {p.deepseek_api_key}"},
            cls.display_name,
        )

    def get_cost_info(self, lookback_hours: int = 24) -> CostInfo:
        return CostInfo.unavailable(
            self.display_name,
            "DeepSeek per-key cost tracking is not available.",
            lookback_hours,
        )

    def harness_env(self, *, proxy: str | None) -> dict[str, str]:
        raise ValueError(
            "DeepSeek uses the Responses API and must run under the Codex harness; "
            "use OPENSCIENTIST_HARNESS=codex or auto."
        )

    def harness_routing_error(self) -> str | None:
        if get_settings().provider.harness != "omp":
            return None
        return (
            "DeepSeek uses the Responses API and must run under the Codex harness; "
            "use OPENSCIENTIST_HARNESS=codex or auto."
        )

    def llm_upstream(self) -> LlmUpstream | None:
        key = get_settings().provider.deepseek_api_key
        if not key:
            return None
        return LlmUpstream(_BASE_URL, StaticHeadersSigning({"authorization": f"Bearer {key}"}))

    def proxy_env_overrides(self, *, proxy_base_url: str, placeholder: str) -> dict[str, str]:
        return {
            "DEEPSEEK_API_KEY": placeholder,
            LLM_PROXY_URL_ENV: proxy_base_url,
        }

    @classmethod
    def airgap_posture(cls, provider: ProviderSettings) -> AirgapPosture:
        return AirgapPosture(AirgapEgress.PROXY)

    def codex_config_overrides(self) -> list[str]:
        base_url = os.environ.get(LLM_PROXY_URL_ENV) or _BASE_URL
        return [
            f'model_catalog_json = "{MODEL_CATALOG_PATH.as_posix()}"',
            "[model_providers.deepseek]",
            'name = "DeepSeek API"',
            f'base_url = "{base_url}"',
            'env_key = "DEEPSEEK_API_KEY"',
            'wire_api = "responses"',
        ]

    def codex_model_name(self) -> str:
        return get_settings().provider.model or _DEFAULT_MODEL

    def codex_model_provider_id(self) -> str:
        return "deepseek"

    def codex_sdk_env(self) -> dict[str, str]:
        key = os.environ.get("DEEPSEEK_API_KEY")
        return {"DEEPSEEK_API_KEY": key} if key else {}
