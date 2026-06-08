"""Regression tests: /yolo and /verbose dispatch mid-agent-run.

When an agent is running, the gateway's running-agent guard rejects most
slash commands with "⏳ Agent is running — /{cmd} can't run mid-turn"
(PR #12334). A small allowlist bypasses that and actually dispatches:

  * /yolo — toggles the session yolo flag; useful to pre-approve a
    pending approval prompt without waiting for the agent to finish.
  * /verbose — cycles the per-platform tool-progress display mode;
    affects the ongoing stream.

Commands whose handlers say "takes effect on next message" stay on the
catch-all by design:

  * /fast — writes config.yaml only
  * /reasoning — writes config.yaml only

These tests lock in both behaviors so the allowlist doesn't silently
grow or shrink.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_runner():
    """Minimal GatewayRunner with an active running agent for this session."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._service_tier = None
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._capture_gateway_honcho_if_configured = lambda *args, **kwargs: None
    runner._emit_gateway_run_progress = AsyncMock()

    # Simulate agent actively running for this session so the guard fires.
    # Note: the stale-eviction branch calls agent.get_activity_summary() and
    # compares seconds_since_activity against HERMES_AGENT_TIMEOUT. Return a
    # dict with recent activity so the eviction path doesn't clear our
    # fake running agent before the toggle guard runs.
    import time
    sk = build_session_key(_make_source())
    agent_mock = MagicMock()
    agent_mock.get_activity_summary.return_value = {
        "seconds_since_activity": 0.0,
        "last_activity_desc": "api_call",
        "api_call_count": 1,
        "max_iterations": 60,
    }
    runner._running_agents[sk] = agent_mock
    runner._running_agents_ts[sk] = time.time()
    return runner


@pytest.mark.asyncio
async def test_yolo_dispatches_mid_run(monkeypatch):
    """/yolo mid-run must dispatch to its handler, not hit the catch-all."""
    runner = _make_runner()
    runner._handle_yolo_command = AsyncMock(return_value="⚡ YOLO mode **ON** for this session")

    result = await runner._handle_message(_make_event("/yolo"))

    runner._handle_yolo_command.assert_awaited_once()
    assert result == "⚡ YOLO mode **ON** for this session"
    assert "can't run mid-turn" not in (result or "")


@pytest.mark.asyncio
async def test_verbose_dispatches_mid_run(monkeypatch):
    """/verbose mid-run must dispatch to its handler, not hit the catch-all."""
    runner = _make_runner()
    runner._handle_verbose_command = AsyncMock(return_value="tool progress: new")

    result = await runner._handle_message(_make_event("/verbose"))

    runner._handle_verbose_command.assert_awaited_once()
    assert result == "tool progress: new"
    assert "can't run mid-turn" not in (result or "")


@pytest.mark.asyncio
async def test_fast_rejected_mid_run():
    """/fast mid-run must hit the busy catch-all — config-only, next message."""
    runner = _make_runner()
    runner._handle_fast_command = AsyncMock(
        side_effect=AssertionError("/fast should not dispatch mid-run")
    )

    result = await runner._handle_message(_make_event("/fast"))

    runner._handle_fast_command.assert_not_awaited()
    assert result is not None
    assert "can't run mid-turn" in result
    assert "/fast" in result


@pytest.mark.asyncio
async def test_reasoning_rejected_mid_run():
    """/reasoning mid-run must hit the busy catch-all — config-only, next message."""
    runner = _make_runner()
    runner._handle_reasoning_command = AsyncMock(
        side_effect=AssertionError("/reasoning should not dispatch mid-run")
    )

    result = await runner._handle_message(_make_event("/reasoning high"))

    runner._handle_reasoning_command.assert_not_awaited()
    assert result is not None
    assert "can't run mid-turn" in result
    assert "/reasoning" in result


@pytest.mark.asyncio
async def test_bg_dispatches_mid_run():
    """/bg mid-run must dispatch to /background's handler, not hit the catch-all.

    /bg is an alias of /background (see hermes_cli/commands.py). Typing
    /bg mid-turn must spawn a parallel background task — that's the whole
    point of the command. Before the mid-turn bypass was added for
    /background, /bg fell through to the "Agent is running — wait or
    /stop first" catch-all, making it useless in exactly the scenario it
    was designed for. The alias and the bypass together make it work.
    """
    runner = _make_runner()
    runner._handle_background_command = AsyncMock(
        return_value='🚀 Background task started: "what module owns titles?"'
    )

    result = await runner._handle_message(_make_event("/bg what module owns titles?"))

    runner._handle_background_command.assert_awaited_once()
    assert result is not None
    assert "can't run mid-turn" not in result


@pytest.mark.asyncio
async def test_btw_dispatches_mid_run():
    """/btw mid-run must dispatch to its handler, not hit the catch-all.

    /btw is a read-only side question — it reads the transcript and makes an
    independent tool-less LLM call without touching the running agent. Asking
    while the agent works is the primary use, so the running-agent guard must
    bypass to _handle_btw_command instead of rejecting with "can't run
    mid-turn".
    """
    runner = _make_runner()
    runner._handle_btw_command = AsyncMock(
        return_value="🗨️ btw (not saved to history)\n\ntitle_generator.py owns it."
    )

    result = await runner._handle_message(_make_event("/btw what module owns titles?"))

    runner._handle_btw_command.assert_awaited_once()
    assert result is not None
    assert "can't run mid-turn" not in result


@pytest.mark.asyncio
async def test_btw_answer_not_saved_to_transcript(monkeypatch):
    """/btw must answer from context but never write back to the transcript.

    Locks in the defining property of the side question: full conversation
    visibility, no tools, and zero mutation of the session history.
    """
    runner = _make_runner()
    runner.session_store.load_transcript.return_value = [
        {"role": "user", "content": "read foo.py"},
        {"role": "assistant", "content": "calculate_metrics returns a dict"},
    ]
    runner._session_key_for_source = lambda source: "sk"
    runner._resolve_session_agent_runtime = lambda **kw: (
        "claude-sonnet-4",
        {"provider": "anthropic", "api_key": "sk-x", "base_url": "", "api_mode": "anthropic_messages"},
    )

    captured = {}

    def _fake_call_llm(**kwargs):
        captured["kwargs"] = kwargs
        msg = SimpleNamespace(content="It returns a dict.")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    import agent.auxiliary_client as aux
    monkeypatch.setattr(aux, "call_llm", _fake_call_llm)
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {})

    result = await runner._handle_btw_command(
        _make_event("/btw what does calculate_metrics return?")
    )

    # Answer surfaced with the ephemeral header.
    assert "It returns a dict." in result
    assert "not saved to history" in result
    # No tools were offered to the side call — it's read-only by construction.
    assert "tools" not in captured["kwargs"]
    # Defaults to the session model with no per-task override.
    assert captured["kwargs"]["model"] == "claude-sonnet-4"
    assert captured["kwargs"]["api_mode"] == "anthropic_messages"
    # The transcript was never mutated — the whole point of /btw.
    runner.session_store.append_to_transcript.assert_not_called()
    runner.session_store.rewrite_transcript.assert_not_called()


@pytest.mark.asyncio
async def test_btw_mid_run_uses_active_in_memory_context(monkeypatch):
    """/btw must see the running agent's in-flight messages, not stale storage."""
    runner = _make_runner()
    runner.session_store.load_transcript.return_value = [
        {"role": "user", "content": "persisted earlier request"},
        {"role": "assistant", "content": "persisted earlier answer"},
    ]
    runner._resolve_session_agent_runtime = lambda **kw: (
        "claude-sonnet-4",
        {"provider": "anthropic", "api_key": "sk-x", "base_url": "", "api_mode": "anthropic_messages"},
    )

    running_agent = runner._running_agents[build_session_key(_make_source())]
    running_agent._session_messages = [
        {"role": "user", "content": "persisted earlier request"},
        {"role": "assistant", "content": "persisted earlier answer"},
        {"role": "user", "content": "active turn that is not persisted yet"},
        {"role": "tool", "name": "read_file", "content": "ACTIVE TOOL RESULT"},
    ]

    captured = {}

    def _fake_call_llm(**kwargs):
        captured["kwargs"] = kwargs
        msg = SimpleNamespace(content="Use the active tool result.")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    import agent.auxiliary_client as aux
    monkeypatch.setattr(aux, "call_llm", _fake_call_llm)
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: {})

    result = await runner._handle_btw_command(
        _make_event("/btw what did the tool return?")
    )

    assert "Use the active tool result." in result
    rendered_prompt = captured["kwargs"]["messages"][1]["content"]
    assert "active turn that is not persisted yet" in rendered_prompt
    assert "ACTIVE TOOL RESULT" in rendered_prompt
    runner.session_store.append_to_transcript.assert_not_called()
    runner.session_store.rewrite_transcript.assert_not_called()
