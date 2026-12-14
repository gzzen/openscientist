"""Shared direct-HTTP LLM client for built-in lifecycle hook plugins."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from openscientist.plugins.contracts import PluginConfigError
from openscientist.plugins.workspace import _atomic_write_bytes

logger = logging.getLogger(__name__)

ApiFormat = Literal["auto", "anthropic_messages", "openai_responses", "openai_chat"]
ResolvedApiFormat = Literal["anthropic_messages", "openai_responses", "openai_chat"]
ReasoningEffort = Literal["low", "medium", "high", "max"]
TextEvaluator = Callable[[str, str], Awaitable[str]]

_LLM_PROXY_URL_ENV = "OPENSCIENTIST_LLM_PROXY_URL"
_ANTHROPIC_VERSION = "2023-06-01"
LLM_API_FORBIDDEN_CONFIG_KEYS: frozenset[str] = frozenset({"base_url", "api_key_env"})

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-4-6",
    "cborg": "claude-sonnet-4-6",
    "foundry": "claude-sonnet-4-6",
    "openai": "gpt-4.1",
    "azure-openai": "gpt-4.1",
    "deepseek": "deepseek-flash",
}


class LLMClientConfig(Protocol):
    """Minimal configuration interface required by :func:`resolve_llm_endpoint` and :func:`call_llm`."""

    model: str | None
    api_format: ApiFormat
    base_url: str | None
    api_key_env: str | None
    temperature: float | None
    max_output_tokens: int
    reasoning_effort: ReasoningEffort | None
    request_timeout_seconds: float


@dataclass(frozen=True)
class ResolvedEndpoint:
    """Resolved HTTP wire format, target URL, headers, and model id."""

    api_format: ResolvedApiFormat
    url: str
    headers: dict[str, str]
    model: str
    provider_id: str


def iter_json_candidates(raw_text: str) -> list[dict[str, Any]]:
    """Extract all top-level JSON objects embedded in ``raw_text`` via ``raw_decode``.

    Handles bare JSON, markdown-fenced JSON (even when string fields contain nested
    code fences), and surrounding prose containing ``{braces}``.
    """
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    length = len(raw_text)
    while pos < length:
        brace = raw_text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw_text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        pos = end
    return candidates


def resolve_llm_endpoint(
    config: LLMClientConfig,
    *,
    plugin_name: str = "review_agent",
) -> ResolvedEndpoint:
    from openscientist.settings import get_settings

    provider_settings = get_settings().provider
    provider_id = provider_settings.provider_id.strip().lower()
    proxy_url = os.environ.get(_LLM_PROXY_URL_ENV)  # env-ok

    api_format: ResolvedApiFormat
    if config.api_format != "auto":
        api_format = config.api_format
    elif provider_id in {"anthropic", "cborg", "foundry"}:
        api_format = "anthropic_messages"
    elif provider_id in {"openai", "azure-openai", "deepseek"}:
        api_format = "openai_responses"
    elif provider_id in {"ollama", "vllm", "llamacpp", "github-copilot"}:
        api_format = "openai_chat"
    else:
        raise PluginConfigError(
            f"{plugin_name} cannot auto-detect HTTP wire format for provider {provider_id!r}; "
            "set [plugins.config] api_format and base_url explicitly"
        )

    model = config.model or provider_settings.model or DEFAULT_PROVIDER_MODELS.get(provider_id)
    if not model:
        raise PluginConfigError(
            f"{plugin_name} requires a model id for provider {provider_id!r}; "
            "set [plugins.config] model or OPENSCIENTIST_MODEL"
        )

    headers: dict[str, str] = {"content-type": "application/json"}

    if config.base_url:
        base = config.base_url.rstrip("/")
        if config.api_key_env:
            token = os.environ.get(config.api_key_env, "")  # env-ok
            if not token:
                raise PluginConfigError(
                    f"{plugin_name} api_key_env={config.api_key_env!r} is not set"
                )
            if api_format == "anthropic_messages":
                headers["x-api-key"] = token
                headers["anthropic-version"] = _ANTHROPIC_VERSION
            else:
                headers["authorization"] = f"Bearer {token}"
        elif api_format == "anthropic_messages":
            headers["anthropic-version"] = _ANTHROPIC_VERSION
    elif api_format == "anthropic_messages":
        headers["anthropic-version"] = _ANTHROPIC_VERSION
        if provider_id == "foundry":
            base = (
                os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")  # env-ok
                or provider_settings.anthropic_foundry_base_url
                or ""
            ).rstrip("/")
            key = (
                os.environ.get("ANTHROPIC_FOUNDRY_API_KEY")  # env-ok
                or provider_settings.anthropic_foundry_api_key
            )
            if key:
                headers["x-api-key"] = key
        else:
            base = (
                os.environ.get("ANTHROPIC_BASE_URL")  # env-ok
                or provider_settings.anthropic_base_url
                or "https://api.anthropic.com"
            ).rstrip("/")
            api_key = (
                os.environ.get("ANTHROPIC_API_KEY") or provider_settings.anthropic_api_key
            )  # env-ok
            oauth = (
                os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")  # env-ok
                or provider_settings.claude_code_oauth_token
            )
            auth_tok = (
                os.environ.get("ANTHROPIC_AUTH_TOKEN")  # env-ok
                or provider_settings.anthropic_auth_token
            )
            if api_key:
                headers["x-api-key"] = api_key
            elif oauth:
                headers["authorization"] = f"Bearer {oauth}"
            elif auth_tok:
                headers["authorization"] = f"Bearer {auth_tok}"
        if not base:
            raise PluginConfigError(f"no base URL resolved for provider {provider_id!r}")
    elif api_format == "openai_responses":
        if provider_id == "deepseek":
            base = (proxy_url or "https://api.deepseek.com").rstrip("/")
            key = os.environ.get("DEEPSEEK_API_KEY") or provider_settings.deepseek_api_key  # env-ok
        elif provider_id == "azure-openai":
            base = (proxy_url or "").rstrip("/")
            key = (
                os.environ.get("AZURE_OPENAI_API_KEY")  # env-ok
                or provider_settings.azure_openai_api_key
            )
        else:
            base = (proxy_url or "https://api.openai.com/v1").rstrip("/")
            key = (
                os.environ.get("CODEX_API_KEY")  # env-ok
                or os.environ.get("OPENAI_API_KEY")  # env-ok
                or provider_settings.openai_api_key
            )
        if not base:
            raise PluginConfigError(f"no base URL resolved for provider {provider_id!r}")
        if key:
            headers["authorization"] = f"Bearer {key}"
    else:
        if provider_id == "ollama":
            base = (proxy_url or f"{provider_settings.ollama_base_url.rstrip('/')}/v1").rstrip("/")
            key = os.environ.get("OPENAI_API_KEY")  # env-ok
        elif provider_id == "vllm":
            base = (proxy_url or f"{provider_settings.vllm_base_url.rstrip('/')}/v1").rstrip("/")
            key = os.environ.get("OPENAI_API_KEY") or provider_settings.vllm_api_key  # env-ok
        elif provider_id == "llamacpp":
            base = (proxy_url or f"{provider_settings.llamacpp_base_url.rstrip('/')}/v1").rstrip(
                "/"
            )
            key = os.environ.get("OPENAI_API_KEY") or provider_settings.llamacpp_api_key  # env-ok
        else:
            base = (proxy_url or "https://api.openai.com/v1").rstrip("/")
            key = os.environ.get("OPENAI_API_KEY") or provider_settings.openai_api_key  # env-ok
        if key:
            headers["authorization"] = f"Bearer {key}"

    suffix = {
        "anthropic_messages": "/v1/messages",
        "openai_responses": "/responses",
        "openai_chat": "/chat/completions",
    }[api_format]
    url = base if base.endswith(suffix) else f"{base}{suffix}"
    return ResolvedEndpoint(
        api_format=api_format,
        url=url,
        headers=headers,
        model=model,
        provider_id=provider_id or "custom",
    )


def _responses_payload_diagnostics(
    payload: Mapping[str, Any], *, plugin_name: str = "review_agent"
) -> str:
    parts: list[str] = []
    status = payload.get("status")
    if isinstance(status, str) and status:
        parts.append(f"status={status}")
    incomplete = payload.get("incomplete_details")
    reason: str | None = None
    if isinstance(incomplete, Mapping):
        raw_reason = incomplete.get("reason")
        if isinstance(raw_reason, str) and raw_reason:
            reason = raw_reason
            parts.append(f"reason={reason}")
    output = payload.get("output")
    if isinstance(output, list):
        item_types = [
            str(item.get("type"))
            for item in output
            if isinstance(item, Mapping) and item.get("type") is not None
        ]
        parts.append(f"output_types={item_types}")
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        out_tokens = usage.get("output_tokens")
        if out_tokens is not None:
            parts.append(f"output_tokens={out_tokens}")
        details = usage.get("output_tokens_details")
        if isinstance(details, Mapping) and details.get("reasoning_tokens") is not None:
            parts.append(f"reasoning_tokens={details['reasoning_tokens']}")
    if not parts:
        return ""
    hint = (
        f"; increase {plugin_name} max_output_tokens or lower reasoning_effort"
        if reason == "max_output_tokens"
        else ""
    )
    return f" ({', '.join(parts)}{hint})"


def extract_response_text(
    api_format: ResolvedApiFormat,
    payload: Mapping[str, Any],
    *,
    plugin_name: str = "review_agent",
) -> str:
    if api_format == "anthropic_messages":
        blocks = payload.get("content")
        if isinstance(blocks, list):
            texts = [
                str(block["text"])
                for block in blocks
                if isinstance(block, Mapping) and block.get("type") == "text" and "text" in block
            ]
            if texts:
                return "\n".join(texts)
        raise ValueError("Anthropic response contained no text content blocks")

    if api_format == "openai_responses":
        top_text = payload.get("output_text")
        if isinstance(top_text, str) and top_text.strip():
            return top_text
        output = payload.get("output")
        if isinstance(output, list):
            message_texts: list[str] = []
            fallback_texts: list[str] = []
            for item in output:
                if not isinstance(item, Mapping):
                    continue
                item_type = item.get("type")
                if item_type == "reasoning":
                    continue
                if item_type == "output_text" and isinstance(item.get("text"), str):
                    message_texts.append(str(item["text"]))
                    continue
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    if item_type == "message":
                        message_texts.append(content)
                    else:
                        fallback_texts.append(content)
                    continue
                if not isinstance(content, list):
                    continue
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    part_type = part.get("type")
                    if part_type == "reasoning_text":
                        continue
                    part_text = part.get("text")
                    if isinstance(part_text, str):
                        if item_type == "message" or part_type == "output_text":
                            message_texts.append(part_text)
                        else:
                            fallback_texts.append(part_text)
            if message_texts:
                return "\n".join(message_texts)
            if fallback_texts:
                return "\n".join(fallback_texts)
        raise ValueError(
            "OpenAI Responses payload contained no text output"
            f"{_responses_payload_diagnostics(payload, plugin_name=plugin_name)}"
        )

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            msg = first.get("message")
            if isinstance(msg, Mapping):
                msg_content = msg.get("content")
                if isinstance(msg_content, str):
                    return msg_content
    raise ValueError("OpenAI Chat Completions payload contained no message content")


async def call_llm(
    endpoint: ResolvedEndpoint,
    *,
    system_prompt: str,
    user_prompt: str,
    config: LLMClientConfig,
    plugin_name: str = "review_agent",
    transport: httpx.AsyncBaseTransport | None = None,
    debug_dir: Path | None = None,
) -> str:
    body: dict[str, Any]
    if endpoint.api_format == "anthropic_messages":
        body = {
            "model": endpoint.model,
            "max_tokens": config.max_output_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if config.temperature is not None:
            body["temperature"] = config.temperature
    elif endpoint.api_format == "openai_responses":
        body = {
            "model": endpoint.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": config.max_output_tokens,
        }
        if config.temperature is not None:
            body["temperature"] = config.temperature
        if config.reasoning_effort is not None:
            body["reasoning"] = {"effort": config.reasoning_effort}
    else:
        body = {
            "model": endpoint.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": config.max_output_tokens,
        }
        if config.temperature is not None:
            body["temperature"] = config.temperature

    async with httpx.AsyncClient(
        timeout=config.request_timeout_seconds,
        transport=transport,
    ) as client:
        response = await client.post(endpoint.url, headers=endpoint.headers, json=body)

    if response.status_code >= 400:
        detail = response.text[:400].strip()
        raise RuntimeError(
            f"{plugin_name} LLM call failed ({response.status_code} from {endpoint.url}): {detail}"
        )

    data = response.json()
    if not isinstance(data, Mapping):
        raise ValueError(f"expected JSON object from {endpoint.url}, got {type(data).__name__}")
    try:
        return extract_response_text(endpoint.api_format, data, plugin_name=plugin_name)
    except ValueError:
        if debug_dir is not None:
            _atomic_write_bytes(
                debug_dir / "raw_payload.json",
                json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8", errors="replace"),
            )
            logger.warning(
                "%s payload contained no usable text (saved raw_payload.json in %s)",
                plugin_name,
                debug_dir,
            )
        raise
