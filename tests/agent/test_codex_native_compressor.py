from types import SimpleNamespace

import pytest

from agent.codex_native_compressor import (
    CodexNativeCompactionError,
    compact_with_codex_native,
    is_codex_native_compaction_supported,
    normalize_codex_native_compaction_mode,
)


def test_codex_native_compaction_support_requires_responses_mode():
    assert is_codex_native_compaction_supported(
        provider="custom",
        api_mode="codex_responses",
        base_url="http://127.0.0.1:8317/v1",
    )
    assert is_codex_native_compaction_supported(
        provider="openai",
        api_mode="codex_responses",
        base_url="",
    )
    assert is_codex_native_compaction_supported(
        provider="cliproxy-gpt",
        api_mode="codex_responses",
        base_url="http://127.0.0.1:8317/v1",
    )
    assert not is_codex_native_compaction_supported(
        provider="custom",
        api_mode="chat_completions",
        base_url="http://127.0.0.1:8317/v1",
    )


def test_compact_with_codex_native_posts_to_compact_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return SimpleNamespace(
            status_code=200,
            json=lambda: [
                {"type": "remote_compaction", "encrypted_content": "enc_123"}
            ],
            text="",
        )

    monkeypatch.setattr("agent.codex_native_compressor.requests.post", fake_post)

    result = compact_with_codex_native(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "summarize this"}],
        base_url="http://127.0.0.1:8317/v1",
        api_key="token",
        instructions="You are Hermes.",
        timeout=7,
    )

    assert captured["url"] == "http://127.0.0.1:8317/v1/responses/compact"
    assert captured["headers"]["authorization"] == "Bearer token"
    assert captured["json"]["model"] == "gpt-5.5"
    assert captured["json"]["instructions"] == "You are Hermes."
    assert captured["json"]["input"] == [{"role": "user", "content": "summarize this"}]
    assert captured["timeout"] == 7
    assert result.items == [{"type": "remote_compaction", "encrypted_content": "enc_123"}]


def test_compact_with_codex_native_posts_to_remote_compaction_v2(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "id": "resp_123",
                "output": [
                    {"type": "compaction", "encrypted_content": "enc_v2"}
                ],
            },
            text="",
        )

    monkeypatch.setattr("agent.codex_native_compressor.requests.post", fake_post)

    result = compact_with_codex_native(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "summarize this"}],
        base_url="http://127.0.0.1:8317/v1",
        api_key="token",
        instructions="You are Hermes.",
        mode="remote_compaction_v2",
        timeout=9,
    )

    assert captured["url"] == "http://127.0.0.1:8317/v1/responses"
    assert captured["headers"]["authorization"] == "Bearer token"
    assert captured["json"]["input"] == [
        {"role": "user", "content": "summarize this"},
        {"type": "compaction_trigger"},
    ]
    assert captured["json"]["store"] is False
    assert captured["timeout"] == 9
    assert result.mode == "remote_compaction_v2"
    assert result.response_id == "resp_123"
    assert result.items == [{"type": "compaction", "encrypted_content": "enc_v2"}]


def test_codex_native_compaction_mode_rejects_context_compaction_alias():
    assert normalize_codex_native_compaction_mode("remote_compaction_v2") == "remote_compaction_v2"

    with pytest.raises(CodexNativeCompactionError, match="unsupported"):
        normalize_codex_native_compaction_mode("context_compaction_v2")


def test_compact_with_codex_native_errors_without_compaction_item(monkeypatch):
    def fake_post(url, headers, json, timeout):
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"output": [{"type": "message", "content": []}]},
            text="",
        )

    monkeypatch.setattr("agent.codex_native_compressor.requests.post", fake_post)

    with pytest.raises(CodexNativeCompactionError, match="did not contain"):
        compact_with_codex_native(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "summarize this"}],
            base_url="http://127.0.0.1:8317/v1",
        )
