"""Shared helpers for the ``/btw`` ephemeral side-question command.

``/btw`` ("by the way") forks a single-turn, tool-less LLM call that sees
the full conversation context but writes nothing back to history — the
read-only inverse of a subagent (full context, no tools). Both the CLI
(``cli.py``) and the gateway (``gateway/run.py``) build the request through
:func:`build_btw_messages` so the two surfaces behave identically.

The conversation is rendered into a compact text transcript rather than
forwarded as raw messages: a tool-less request that still carries
``tool_calls``/``tool`` role messages is rejected by several providers, and
flattening keeps the side question lightweight and provider-agnostic while
preserving what the agent read and decided.
"""

import copy
import json

BTW_SYSTEM_PROMPT = (
    "You are answering a quick SIDE question the user asked mid-session. "
    "Below is the conversation transcript so far, for context. "
    "Answer ONLY the side question, concisely. You have NO tools and cannot run "
    "commands, read files, or edit anything — answer from the transcript and your "
    "own knowledge. Do not resume or comment on the main task; this answer is "
    "ephemeral and will NOT be saved to the conversation."
)

_PER_MSG_CAP = 2000       # chars per rendered message
_ARGS_CAP = 400           # chars per tool-call argument blob
_TOTAL_CAP = 60000        # transcript budget, most-recent-biased


def _copy_message_history(history) -> list:
    """Return a defensive copy of OpenAI-style message dicts."""
    if not isinstance(history, list):
        return []
    copied = []
    for msg in history:
        if not isinstance(msg, dict):
            continue
        try:
            copied.append(copy.deepcopy(msg))
        except Exception:
            copied.append(dict(msg))
    return copied


def select_btw_history(
    persisted_history=None,
    *,
    running_agent=None,
    fallback_history=None,
) -> list:
    """Select the best read-only history snapshot for a ``/btw`` question.

    A running agent's in-memory ``_session_messages`` is the only place that
    can contain the current turn before it has been persisted. Prefer that
    live snapshot when present, then fall back to persisted transcript history
    and finally to any caller-provided local history.
    """
    active_history = _copy_message_history(
        getattr(running_agent, "_session_messages", None)
        if running_agent is not None else None
    )
    if active_history:
        return active_history

    persisted = _copy_message_history(persisted_history)
    if persisted:
        return persisted

    return _copy_message_history(fallback_history)


def _text_of(content) -> str:
    """Extract readable text from an OpenAI-style message ``content`` field.

    Handles plain strings and multimodal content lists (text parts kept,
    image parts collapsed to ``[image]``).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                parts.append(part.get("text", "") or "")
            elif ptype in ("image_url", "image", "input_image"):
                parts.append("[image]")
            else:
                parts.append(part.get("text", "") or "")
        return "\n".join(p for p in parts if p)
    return str(content or "")


def render_transcript(history) -> str:
    """Render a conversation history into a compact, tool-less transcript.

    Skips system messages, summarizes assistant tool calls and tool results
    in text form, and biases truncation toward the most recent turns.
    """
    lines: list = []
    for msg in (history or []):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role == "system":
            continue
        if role == "user":
            txt = _text_of(msg.get("content"))
            if txt.strip():
                lines.append(f"User: {txt[:_PER_MSG_CAP]}")
        elif role == "assistant":
            txt = _text_of(msg.get("content"))
            if txt.strip():
                lines.append(f"Assistant: {txt[:_PER_MSG_CAP]}")
            for tc in (msg.get("tool_calls") or []):
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                name = fn.get("name", "tool")
                args = fn.get("arguments", "")
                if not isinstance(args, str):
                    try:
                        args = json.dumps(args, ensure_ascii=False)
                    except Exception:
                        args = str(args)
                lines.append(f"Assistant [calls {name}]: {args[:_ARGS_CAP]}")
        elif role == "tool":
            txt = _text_of(msg.get("content"))
            name = msg.get("name", "")
            head = f"[tool result{(' ' + name) if name else ''}]: "
            lines.append(head + txt[:_PER_MSG_CAP])

    transcript = "\n".join(lines)
    if len(transcript) > _TOTAL_CAP:
        transcript = "…(earlier conversation truncated)…\n" + transcript[-_TOTAL_CAP:]
    return transcript


def build_btw_messages(history, question: str) -> list:
    """Build the ``[system, user]`` message list for a ``/btw`` side question.

    The user turn carries the rendered transcript plus the side question, so
    the answer has the same visibility the main agent has without dragging
    raw tool-call schema into a tool-less request.
    """
    transcript = render_transcript(history)
    if transcript.strip():
        user_content = f"Conversation so far:\n\n{transcript}\n\n---\nSide question: {question}"
    else:
        user_content = question
    return [
        {"role": "system", "content": BTW_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
