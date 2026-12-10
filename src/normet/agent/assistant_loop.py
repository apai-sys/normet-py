"""Unified pure-Python agentic conversation loop for normet desktop assistants.

Both the cross-platform Qt assistant (`normet.gui.assistant._ChatThread.run`) and
the native macOS bridge assistant (`native-mac/bridge/normet_assistant.Session._run_api`)
delegate to this single state machine with zero GUI (PySide6 / Swift) and zero
heavy ML imports so fixes to streaming, cancellation, parallel read-only tool
batches, argument validation, empty-reply handling, retry backoff, and
Full-Automatic chain nudging land once for every desktop surface.

Architecture aligned 1:1 with `cume.agent.assistant_loop`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .assistant_shared import (
    AUTO_NUDGES,
    AUTO_RETRIES,
    AUTO_RETRY_WAIT,
    AUTO_STALLS,
    DEFAULT_MAX_ROUNDS,
    UNPARSED,
    split_next,
)


def extract_finish_reason(reply: Any) -> str:
    """Extract provider finish/stop reason from an LLM Reply's raw payload."""
    raw = getattr(reply, "raw", None)
    if not isinstance(raw, dict):
        return ""
    choices = raw.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return str(choices[0].get("finish_reason") or "")
    return str(raw.get("stop_reason") or "")


@dataclass
class LoopCallbacks:
    """Surface-specific callbacks invoked by :func:`run_agentic_turn`.

    All callbacks are optional; omitting a callback makes that hook a no-op.
    """

    on_text_delta: Callable[[str], None] | None = None
    on_reasoning_delta: Callable[[str], None] | None = None
    on_reply: Callable[[Any, str, str, bool, bool], None] | None = None
    on_usage: Callable[[dict[str, Any]], None] | None = None
    on_call: Callable[[Any, dict[str, Any]], None] | None = None
    on_tool_result: Callable[[Any, str, bool], None] | None = None
    on_note: Callable[[str], None] | None = None
    on_error: Callable[[str], None] | None = None
    on_stopped: Callable[[Any | None], None] | None = None
    on_done: Callable[[str | None], None] | None = None
    on_empty_reply_fatal: Callable[[str, str], None] | None = None


@dataclass
class AgenticLoopConfig:
    """Configuration for a single turn of :func:`run_agentic_turn`."""

    model: Any
    system_prompt: Callable[[], str]
    messages: list[dict[str, Any]]
    prepare_payload: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
    get_tools: Callable[[], list[Any]]
    is_cancelled: Callable[[], bool]
    mend_messages: Callable[[str | None], None]
    check_arguments: Callable[[Any, dict[str, Any]], str | None]
    not_offered: Callable[[str, dict[str, Any]], str]
    pop_images: Callable[[], list[Any]]
    called: set[str]
    auto: bool = False
    chain_left: Callable[[], list[str]] | None = None
    build_nudge: Callable[[list[str]], str] | None = None
    build_empty_retry_prompt: Callable[[str], str] | None = None
    sleep_cancellable: Callable[[float], bool] | None = None
    wait_tool_names: frozenset[str] = field(default_factory=lambda: frozenset({"wait_for_run"}))
    read_only_tools: frozenset[str] = field(default_factory=frozenset)
    max_parallel_tools: int = 4
    max_rounds: int = DEFAULT_MAX_ROUNDS
    free_waits: int = 10
    retry_wait: float = AUTO_RETRY_WAIT
    strip_next_from_messages: bool = False
    cancel_tool_text: str = "stopped by the analyst"
    retry_note_template: str = (
        "The call to the model failed ({exc_type}: {exc}); full automatic tries again."
    )
    empty_retry_note_template: str = ""
    nudge_note_template: str = "Full automatic: continuing — {left} left."
    format_nudge_left: Callable[[list[str]], str] | None = None
    max_rounds_error_template: str = "Stopped after {max_rounds} rounds of tool calls."
    reraise_on_exception: bool = False
    mutate_call_arguments: bool = True
    reset_round_on_retry: bool = False


def run_agentic_turn(cfg: AgenticLoopConfig, cb: LoopCallbacks) -> str:
    """Execute a multi-round LLM + tool + Full-Automatic turn.

    Returns a short status string: ``"done"``, ``"stopped"``, ``"empty_error"``,
    ``"max_rounds"``, or ``"error"``.
    """
    rounds = 0
    failures = 0
    nudges = 0
    stalls = 0
    free_waits = int(cfg.free_waits)
    nudged: list[str] | None = None
    last_suggestion: str | None = None

    def _left() -> list[str]:
        if not cfg.auto or cfg.chain_left is None:
            return []
        try:
            return list(cfg.chain_left())
        except Exception:  # noqa: BLE001
            return []

    best = len([s for s in _left() if s != "wait"]) if cfg.auto else 0

    def _can_retry(wait_seconds: float) -> bool:
        if not cfg.auto or failures > AUTO_RETRIES or cfg.is_cancelled():
            return False
        if (
            wait_seconds > 0
            and cfg.sleep_cancellable is not None
            and cfg.sleep_cancellable(wait_seconds)
        ):
            return False
        return not cfg.is_cancelled()

    try:
        while rounds < cfg.max_rounds:
            if cfg.is_cancelled():
                cfg.mend_messages("(stopped by the analyst)")
                if cb.on_stopped is not None:
                    cb.on_stopped(None)
                return "stopped"

            cfg.mend_messages(None)
            tools = list(cfg.get_tools())
            by_name = {t.name: t for t in tools}

            streamed_text = False
            streamed_reasoning = False

            def _on_text(chunk: str) -> None:
                nonlocal streamed_text
                if chunk and not cfg.is_cancelled():
                    streamed_text = True
                    if cb.on_text_delta is not None:
                        cb.on_text_delta(chunk)

            def _on_reasoning(chunk: str) -> None:
                nonlocal streamed_reasoning
                if chunk and not cfg.is_cancelled():
                    streamed_reasoning = True
                    if cb.on_reasoning_delta is not None:
                        cb.on_reasoning_delta(chunk)

            try:
                sig = inspect.signature(cfg.model.chat).parameters
                payload = cfg.prepare_payload(cfg.messages)
                sys_prompt = cfg.system_prompt()
                if "on_text" in sig and "on_reasoning" in sig and "should_stop" in sig:
                    reply = cfg.model.chat(
                        sys_prompt,
                        payload,
                        tools,
                        on_text=_on_text,
                        on_reasoning=_on_reasoning,
                        should_stop=cfg.is_cancelled,
                    )
                elif "on_text" in sig:
                    reply = cfg.model.chat(
                        sys_prompt,
                        payload,
                        tools,
                        on_text=_on_text,
                    )
                else:
                    reply = cfg.model.chat(sys_prompt, payload, tools)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                if _can_retry(cfg.retry_wait):
                    if cb.on_note is not None:
                        cb.on_note(
                            cfg.retry_note_template.format(
                                exc_type=type(exc).__name__,
                                exc=exc,
                                failures=failures,
                                max_retries=AUTO_RETRIES,
                            )
                        )
                    continue
                if cfg.reraise_on_exception:
                    raise
                cfg.mend_messages("(no reply: the call failed)")
                if cb.on_error is not None:
                    cb.on_error(f"{type(exc).__name__}: {exc}")
                return "error"

            if cfg.is_cancelled():
                cfg.mend_messages(
                    reply.text
                    if (getattr(reply, "text", None) or "").strip()
                    else "(stopped by the analyst)"
                )
                if cb.on_stopped is not None:
                    cb.on_stopped(reply)
                return "stopped"

            rounds += 1
            usage = getattr(reply, "usage", None)
            if cb.on_usage is not None and usage is not None:
                cb.on_usage(dict(usage))

            raw_text = getattr(reply, "text", "") or ""
            clean_text, next_said = split_next(raw_text)
            if next_said:
                last_suggestion = next_said
            reasoning_text = str(getattr(reply, "reasoning", None) or "")
            calls = list(getattr(reply, "calls", None) or ())

            visible_text = clean_text if cfg.strip_next_from_messages else raw_text
            if not calls and not visible_text.strip():
                why = extract_finish_reason(reply) or "none given"
                failures += 1
                if _can_retry(0.0):
                    if cfg.empty_retry_note_template and cb.on_note is not None:
                        cb.on_note(
                            cfg.empty_retry_note_template.format(
                                reason=why, failures=failures, max_retries=AUTO_RETRIES
                            )
                        )
                    cfg.messages.append(
                        {
                            "role": "assistant",
                            "text": "" if cfg.strip_next_from_messages else "(empty reply)",
                            "calls": [],
                        }
                    )
                    retry_prompt = (
                        cfg.build_empty_retry_prompt(why)
                        if cfg.build_empty_retry_prompt is not None
                        else (
                            f"[Your reply was empty (finish reason: {why}). "
                            "Full automatic: go on with the analysis, a step at a time.]"
                        )
                    )
                    cfg.messages.append({"role": "user", "content": retry_prompt})
                    if cfg.reset_round_on_retry:
                        rounds -= 1
                    continue

                if cb.on_empty_reply_fatal is not None:
                    cb.on_empty_reply_fatal(why, reasoning_text)
                else:
                    cfg.messages.append({"role": "assistant", "text": "(empty reply)", "calls": []})
                    if cb.on_reply is not None:
                        cb.on_reply(reply, "", reasoning_text, streamed_text, streamed_reasoning)
                    if cb.on_error is not None:
                        tail = (
                            "; it reached its output limit while thinking. Ask again, "
                            "perhaps for less at a time."
                            if why in ("length", "max_tokens")
                            else ". Ask again."
                        )
                        cb.on_error(f"The model's reply was empty (finish reason: {why}){tail}")
                return "empty_error"

            stored_text = clean_text if cfg.strip_next_from_messages else raw_text
            cfg.messages.append(
                {
                    "role": "assistant",
                    "text": stored_text,
                    "calls": calls,
                    "reasoning": getattr(reply, "reasoning", None),
                }
            )
            if cb.on_reply is not None:
                cb.on_reply(reply, stored_text, reasoning_text, streamed_text, streamed_reasoning)

            if not calls:
                left = _left() if cfg.auto and nudges < AUTO_NUDGES else []
                if left:
                    stalls = stalls + 1 if left == nudged else 0
                    if stalls < AUTO_STALLS:
                        nudges += 1
                        nudged = left
                        nudge_msg = (
                            cfg.build_nudge(left)
                            if cfg.build_nudge is not None
                            else f"Continue: {', '.join(left)} left."
                        )
                        cfg.messages.append({"role": "user", "content": nudge_msg})
                        if cb.on_note is not None:
                            left_str = (
                                cfg.format_nudge_left(left)
                                if cfg.format_nudge_left is not None
                                else ", ".join(left)
                            )
                            cb.on_note(cfg.nudge_note_template.format(left=left_str))
                        continue
                if cb.on_done is not None:
                    cb.on_done(last_suggestion)
                return "done"

            results: list[dict[str, Any]] = []
            cancelled_mid_calls = False

            # Pre-validate and emit on_call in deterministic model order.
            prepared: list[tuple[Any, Any, Any, str | None]] = []
            for c in calls:
                t = by_name.get(c.name)
                if cfg.mutate_call_arguments and isinstance(c.arguments, dict):
                    call_args = c.arguments
                elif isinstance(c.arguments, dict):
                    call_args = dict(c.arguments)
                else:
                    call_args = c.arguments
                problem = (
                    cfg.check_arguments(t, call_args)
                    if t is not None and isinstance(call_args, dict) and "_unparsed" not in call_args
                    else None
                )
                prepared.append((c, t, call_args, problem))

            can_parallel = (
                len(prepared) > 1
                and bool(cfg.read_only_tools)
                and int(cfg.max_parallel_tools) > 1
                and not cfg.is_cancelled()
                and all(
                    t is not None
                    and c.name in cfg.read_only_tools
                    and isinstance(call_args, dict)
                    and "_unparsed" not in call_args
                    and problem is None
                    for c, t, call_args, problem in prepared
                )
            )

            if can_parallel:
                for c, _t, call_args, _problem in prepared:
                    if cb.on_call is not None:
                        cb.on_call(c, dict(call_args) if isinstance(call_args, dict) else {})

                def _run_ro(item: tuple[Any, Any, Any, str | None]) -> tuple[str, bool]:
                    _c, tool_obj, args_dict, _prob = item
                    if cfg.is_cancelled():
                        return cfg.cancel_tool_text, True
                    try:
                        return str(tool_obj.fn(**args_dict)), False
                    except Exception as exc:  # noqa: BLE001
                        return f"{type(exc).__name__}: {exc}", True

                workers = min(len(prepared), max(2, int(cfg.max_parallel_tools)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    outcomes = list(pool.map(_run_ro, prepared))

                for (c, _t, _args, _prob), (text, error) in zip(prepared, outcomes, strict=True):
                    if cfg.is_cancelled():
                        cancelled_mid_calls = True
                        entry_c: dict[str, Any] = {
                            "id": c.id,
                            "text": cfg.cancel_tool_text,
                            "error": True,
                        }
                        if not cfg.strip_next_from_messages:
                            entry_c["images"] = []
                        results.append(entry_c)
                        continue
                    if not error:
                        cfg.called.add(c.name)
                    if cb.on_tool_result is not None:
                        cb.on_tool_result(c, text, error)
                    entry: dict[str, Any] = {"id": c.id, "text": text, "error": error}
                    if not cfg.strip_next_from_messages:
                        entry["images"] = []
                    results.append(entry)
                ro_images = list(cfg.pop_images() or ())
                if ro_images and results and not cancelled_mid_calls:
                    results[-1]["images"] = ro_images
            else:
                for c, t, call_args, problem in prepared:
                    if cfg.is_cancelled():
                        cancelled_mid_calls = True
                        entry_c = {
                            "id": c.id,
                            "text": cfg.cancel_tool_text,
                            "error": True,
                        }
                        if not cfg.strip_next_from_messages:
                            entry_c["images"] = []
                        results.append(entry_c)
                        continue
                    if cb.on_call is not None:
                        cb.on_call(c, dict(call_args) if isinstance(call_args, dict) else {})

                    error = False
                    images: list[Any] = []
                    if t is None:
                        text, error = cfg.not_offered(c.name, by_name), True
                    elif isinstance(call_args, dict) and "_unparsed" in call_args:
                        text, error = UNPARSED, True
                    elif problem:
                        text, error = problem, True
                    else:
                        try:
                            text = str(t.fn(**call_args))
                            cfg.called.add(c.name)
                            images = list(cfg.pop_images() or ())
                        except Exception as exc:  # noqa: BLE001
                            text, error = f"{type(exc).__name__}: {exc}", True
                    if cb.on_tool_result is not None:
                        cb.on_tool_result(c, text, error)
                    entry = {"id": c.id, "text": text, "error": error}
                    if images or not cfg.strip_next_from_messages:
                        entry["images"] = images
                    results.append(entry)

            cfg.messages.append({"role": "tool", "results": results})
            if cancelled_mid_calls:
                return "stopped"
            if cfg.auto:
                if free_waits and all(c.name in cfg.wait_tool_names for c in calls):
                    free_waits -= 1
                    rounds -= 1
                now = len([s for s in _left() if s != "wait"])
                if now < best:
                    best, rounds = now, 0

        cfg.mend_messages("(stopped: too many rounds of tool calls)")
        if cb.on_error is not None and not cfg.is_cancelled():
            cb.on_error(cfg.max_rounds_error_template.format(max_rounds=cfg.max_rounds))
        return "max_rounds"
    except Exception as exc:  # noqa: BLE001
        if cfg.reraise_on_exception:
            raise
        cfg.mend_messages("(no reply: the call failed)")
        if cb.on_error is not None:
            cb.on_error(f"{type(exc).__name__}: {exc}")
        return "error"


__all__ = [
    "AgenticLoopConfig",
    "LoopCallbacks",
    "extract_finish_reason",
    "run_agentic_turn",
]
