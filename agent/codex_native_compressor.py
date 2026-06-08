"""Codex Responses-native context compaction helpers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from agent.codex_responses_adapter import (
    RAW_RESPONSES_ITEMS_KEY,
    RAW_RESPONSES_PROVIDER_SCOPE_CODEX,
    RAW_RESPONSES_PROVIDER_SCOPE_KEY,
    _chat_messages_to_responses_input,
)
from agent.prompt_builder import DEFAULT_AGENT_IDENTITY

logger = logging.getLogger(__name__)

NATIVE_COMPACTION_MESSAGE_CONTENT = (
    "[REMOTE COMPACTION - CODEX NATIVE] Earlier turns were compacted into "
    "an opaque Codex Responses context item. This item is only interpretable "
    "by Codex/Responses-compatible backends."
)

_NATIVE_COMPACTION_TYPES = {
    "compaction",
    "compaction_summary",
    "remote_compaction",
}
_DEFAULT_TIMEOUT_SECONDS = 120
_COMPACT_ENDPOINT_MODES = {"compact_endpoint", "compact", "responses_compact"}
_REMOTE_COMPACTION_MODES = {"remote_compaction", "remote_compaction_v2"}


class CodexNativeCompactionError(RuntimeError):
    """Raised when native Codex compaction is unavailable or malformed."""

    def __init__(self, message: str, *, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class CodexNativeCompactionResult:
    """Opaque Responses items returned by Codex native compaction."""

    items: List[Dict[str, Any]]
    mode: str
    response_id: Optional[str] = None

    def to_message(self) -> Dict[str, Any]:
        return {
            "role": "assistant",
            "content": NATIVE_COMPACTION_MESSAGE_CONTENT,
            RAW_RESPONSES_PROVIDER_SCOPE_KEY: RAW_RESPONSES_PROVIDER_SCOPE_CODEX,
            RAW_RESPONSES_ITEMS_KEY: [dict(item) for item in self.items],
        }


def is_codex_native_compaction_supported(
    *,
    provider: str = "",
    api_mode: str = "",
    base_url: str = "",
) -> bool:
    """Return True when the runtime can replay native Responses items."""
    if str(api_mode or "").strip() != "codex_responses":
        return False

    provider_key = str(provider or "").strip().lower()
    base = resolve_codex_native_base_url(provider=provider, base_url=base_url)
    if provider_key in {
        "codex-custom",
        "openai-codex",
        "openai",
        "custom",
    }:
        return bool(base)
    if "codex" in provider_key:
        return bool(base)

    host = urlparse(base).hostname or ""
    if host in {"api.openai.com", "chatgpt.com"}:
        return True
    if "/backend-api/codex" in base.lower():
        return True

    # Named providers from config.yaml can use arbitrary slugs such as
    # "cliproxy-gpt". For native compaction, the transport contract is the
    # Responses wire mode plus a concrete endpoint, not the display slug.
    return bool(base and provider_key)


def resolve_codex_native_base_url(*, provider: str = "", base_url: str = "") -> str:
    base = str(base_url or "").strip().rstrip("/")
    if base:
        return base
    if str(provider or "").strip().lower() == "openai":
        return "https://api.openai.com/v1"
    return ""


def build_native_compaction_message(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return CodexNativeCompactionResult(items=items, mode="manual").to_message()


def normalize_codex_native_compaction_mode(mode: str = "compact_endpoint") -> str:
    request_mode = str(mode or "compact_endpoint").strip().lower()
    if request_mode in _COMPACT_ENDPOINT_MODES:
        return "compact_endpoint"
    if request_mode in _REMOTE_COMPACTION_MODES:
        return "remote_compaction_v2"
    raise CodexNativeCompactionError(f"unsupported Codex native compaction mode: {mode}")


def compact_with_codex_native(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    base_url: str,
    api_key: str = "",
    instructions: str = "",
    mode: str = "compact_endpoint",
    timeout: Optional[float] = None,
    reasoning: Optional[Dict[str, Any]] = None,
    prompt_cache_key: Optional[str] = None,
) -> CodexNativeCompactionResult:
    """Compact chat messages through Codex Responses-native endpoints.

    ``mode`` may be ``compact_endpoint`` or ``remote_compaction_v2``.  The
    returned items must be replayed as Responses input items on later calls.
    """
    resolved_model = str(model or "").strip()
    if not resolved_model:
        raise CodexNativeCompactionError("missing model for Codex native compaction")

    input_items = _chat_messages_to_responses_input(messages)
    if not input_items:
        raise CodexNativeCompactionError("no Responses input items to compact")

    request_mode = normalize_codex_native_compaction_mode(mode)
    timeout_s = float(timeout or _DEFAULT_TIMEOUT_SECONDS)
    payload = _build_common_payload(
        model=resolved_model,
        instructions=instructions,
        input_items=input_items,
        reasoning=reasoning,
        prompt_cache_key=prompt_cache_key,
    )

    if request_mode == "compact_endpoint":
        data = _post_json(
            base_url=base_url,
            path="responses/compact",
            api_key=api_key,
            payload=payload,
            timeout=timeout_s,
        )
        items = _extract_native_compaction_items(data)
        if not items:
            raise CodexNativeCompactionError(
                "Codex native compact response did not contain a compaction item"
            )
        return CodexNativeCompactionResult(
            items=items,
            mode="compact_endpoint",
            response_id=_extract_response_id(data),
        )

    if request_mode == "remote_compaction_v2":
        v2_payload = dict(payload)
        v2_payload["input"] = list(input_items) + [{"type": "compaction_trigger"}]
        v2_payload["store"] = False
        data = _post_json(
            base_url=base_url,
            path="responses",
            api_key=api_key,
            payload=v2_payload,
            timeout=timeout_s,
        )
        items = _extract_native_compaction_items(data)
        if not items:
            raise CodexNativeCompactionError(
                "Codex remote_compaction v2 response did not contain a compaction item"
            )
        return CodexNativeCompactionResult(
            items=items,
            mode="remote_compaction_v2",
            response_id=_extract_response_id(data),
        )

    raise AssertionError(f"unhandled Codex native compaction mode: {request_mode}")


def _build_common_payload(
    *,
    model: str,
    instructions: str,
    input_items: List[Dict[str, Any]],
    reasoning: Optional[Dict[str, Any]],
    prompt_cache_key: Optional[str],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "instructions": instructions or DEFAULT_AGENT_IDENTITY,
        "input": input_items,
        "tools": [],
        "parallel_tool_calls": True,
    }
    if reasoning is None:
        reasoning = {"effort": "medium", "summary": "auto"}
    if isinstance(reasoning, dict) and reasoning:
        payload["reasoning"] = reasoning
    if prompt_cache_key:
        payload["prompt_cache_key"] = str(prompt_cache_key)
    return payload


def _post_json(
    *,
    base_url: str,
    path: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: float,
) -> Any:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise CodexNativeCompactionError("missing base_url for Codex native compaction")
    url = f"{base}/{path.lstrip('/')}"

    headers = {
        "content-type": "application/json",
        "accept": "application/json",
    }
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise CodexNativeCompactionError(str(exc)) from exc

    if response.status_code >= 400:
        body = response.text.strip()
        if len(body) > 240:
            body = body[:237].rstrip() + "..."
        raise CodexNativeCompactionError(
            f"{url} returned HTTP {response.status_code}: {body}",
            status_code=response.status_code,
        )

    try:
        return response.json()
    except ValueError as exc:
        raise CodexNativeCompactionError("Codex native compaction returned non-JSON response") from exc


def _extract_native_compaction_items(data: Any) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    _collect_native_items(data, candidates)
    return candidates


def _collect_native_items(node: Any, output: List[Dict[str, Any]]) -> None:
    if isinstance(node, list):
        for item in node:
            _collect_native_items(item, output)
        return
    if not isinstance(node, dict):
        return

    item_type = node.get("type")
    if item_type in _NATIVE_COMPACTION_TYPES:
        encrypted = node.get("encrypted_content")
        if isinstance(encrypted, str) and encrypted:
            output.append({"type": item_type, "encrypted_content": encrypted})
        return

    for key in ("output", "items", "data", "response", "result"):
        if key in node:
            _collect_native_items(node.get(key), output)


def _extract_response_id(data: Any) -> Optional[str]:
    if isinstance(data, dict):
        value = data.get("id") or data.get("response_id")
        if isinstance(value, str) and value:
            return value
    return None
