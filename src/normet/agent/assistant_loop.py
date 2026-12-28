"""Unified pure-Python agentic conversation loop for normet desktop assistants (cume 1:1)."""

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
    CLAIM_RETRY_PROMPT,
    DEFAULT_MAX_ROUNDS,
    UNPARSED,
    split_next,
)


def extract_finish_reason(reply: Any) -> str:
    raw = getattr(reply, "raw", None)
    if not isinstance(raw, dict):
        return ""
    choices = raw.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return str(choices[0].get("finish_reason") or "")
    return str(raw.get("stop_reason") or "")


@dataclass
class LoopCallbacks:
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
    research_graph: Any = None
    autonomy_budget: Any = None
    claim_auditor: Callable[[str], dict[str, Any]] | None = None


def run_agentic_turn(cfg: AgenticLoopConfig, cb: LoopCallbacks) -> str:
    """Execute a multi-round LLM + tool + Full-Automatic turn."""
    rounds = failures = nudges = stalls = 0
    free_waits = int(cfg.free_waits)
    nudged: list[str] | None = None
    last_suggestion: str | None = None
    budget = cfg.autonomy_budget
    correction_attempts = 0
    max_corr = budget.max_correction_rounds if budget is not None else 1

    def _exhausted() -> str:
        cfg.mend_messages("(stopped: autonomy budget exceeded)")
        if cb.on_note is not None:
            cb.on_note("Autonomy budget exhausted or tool outside the allowlist.")
        return "budget_exceeded"

    def _left() -> list[str]:
        if cfg.auto and cfg.research_graph is not None:
            return [node.action for node in cfg.research_graph.ready_nodes()]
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

    def _res_entry(
        cid: Any, text: str, error: bool, images: list[Any] | None = None
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {"id": cid, "text": text, "error": error}
        if images or not cfg.strip_next_from_messages:
            entry["images"] = list(images or ())
        return entry

    try:
        while rounds < cfg.max_rounds:
            if cfg.is_cancelled():
                cfg.mend_messages("(stopped by the analyst)")
                if cb.on_stopped is not None:
                    cb.on_stopped(None)
                return "stopped"
            if budget is not None:
                if not budget.check_available():
                    return _exhausted()
                budget.consumed_rounds += 1
            cfg.mend_messages(None)
            tools = list(cfg.get_tools())
            if budget is not None and budget.allowed_tools is not None:
                tools = [t for t in tools if t.name in budget.allowed_tools]
            by_name = {t.name: t for t in tools}
            streamed_text = streamed_reasoning = False

            def _on_text(chunk: str) -> None:
                nonlocal streamed_text
                if chunk and not cfg.is_cancelled() and cfg.claim_auditor is None:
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
                payload, sys_prompt = cfg.prepare_payload(cfg.messages), cfg.system_prompt()
                if cfg.research_graph is not None:
                    sys_prompt += "\n" + cfg.research_graph.compact_status_text()
                if {"on_text", "on_reasoning", "should_stop"} <= set(sig):
                    reply = cfg.model.chat(
                        sys_prompt,
                        payload,
                        tools,
                        on_text=_on_text,
                        on_reasoning=_on_reasoning,
                        should_stop=cfg.is_cancelled,
                    )
                elif "on_text" in sig:
                    reply = cfg.model.chat(sys_prompt, payload, tools, on_text=_on_text)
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
            if cb.on_usage is not None and (usage := getattr(reply, "usage", None)) is not None:
                cb.on_usage(dict(usage))

            raw_text = getattr(reply, "text", "") or ""
            clean_text, next_said = split_next(raw_text)
            if next_said:
                last_suggestion = next_said
            reasoning_text = str(getattr(reply, "reasoning", None) or "")
            calls = list(getattr(reply, "calls", None) or ())
            stored_text = clean_text if cfg.strip_next_from_messages else raw_text
            if budget is not None and (
                budget.elapsed_seconds >= budget.max_wall_seconds
                or (
                    calls
                    and (
                        budget.consumed_jobs + len(calls) > budget.max_jobs
                        or any(not budget.check_available(c.name) for c in calls)
                    )
                )
            ):
                return _exhausted()
            if cfg.claim_auditor is not None and stored_text.strip():
                audit = cfg.claim_auditor(stored_text)
                if (
                    audit.get("blocking_violation")
                    or audit.get("blocking")
                    or audit.get("blocking_violations")
                ):
                    last_suggestion = None
                    if max_corr == 0:
                        return _exhausted() if budget is not None else "claim_blocked"
                    if correction_attempts >= max_corr or rounds >= cfg.max_rounds:
                        if cb.on_error is not None:
                            cb.on_error("Claim audit blocked the response.")
                        return "claim_blocked"
                    if budget is not None:
                        if not budget.check_available(correction=True):
                            return _exhausted()
                        budget.consumed_corrections += 1
                    correction_attempts += 1
                    cfg.messages.append({"role": "assistant", "text": stored_text, "calls": []})
                    cfg.messages.append(
                        {"role": "user", "content": CLAIM_RETRY_PROMPT + str(audit)}
                    )
                    continue

            if not calls and not stored_text.strip():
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
                    prompt = (
                        cfg.build_empty_retry_prompt(why)
                        if cfg.build_empty_retry_prompt is not None
                        else f"[Your reply was empty (finish reason: {why}). Full automatic: go on with the analysis, a step at a time.]"
                    )
                    cfg.messages.append({"role": "user", "content": prompt})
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
                            "; it reached its output limit while thinking. Ask again, perhaps for less at a time."
                            if why in ("length", "max_tokens")
                            else ". Ask again."
                        )
                        cb.on_error(f"The model's reply was empty (finish reason: {why}){tail}")
                return "empty_error"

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
                        cfg.messages.append(
                            {
                                "role": "user",
                                "content": cfg.build_nudge(left)
                                if cfg.build_nudge is not None
                                else f"Continue: {', '.join(left)} left.",
                            }
                        )
                        if cb.on_note is not None:
                            cb.on_note(
                                cfg.nudge_note_template.format(
                                    left=cfg.format_nudge_left(left)
                                    if cfg.format_nudge_left is not None
                                    else ", ".join(left)
                                )
                            )
                        continue
                if cb.on_done is not None:
                    cb.on_done(last_suggestion)
                return "done"

            results: list[dict[str, Any]] = []
            cancelled_mid = False
            prepared: list[tuple[Any, Any, Any, str | None]] = []
            for c in calls:
                t = by_name.get(c.name)
                call_args = (
                    c.arguments
                    if (cfg.mutate_call_arguments or not isinstance(c.arguments, dict))
                    else dict(c.arguments)
                )
                prob = (
                    cfg.check_arguments(t, call_args)
                    if (
                        t is not None
                        and isinstance(call_args, dict)
                        and "_unparsed" not in call_args
                    )
                    else None
                )
                prepared.append((c, t, call_args, prob))

            can_parallel = (
                len(prepared) > 1
                and bool(cfg.read_only_tools)
                and int(cfg.max_parallel_tools) > 1
                and not cfg.is_cancelled()
                and all(
                    t is not None
                    and c.name in cfg.read_only_tools
                    and isinstance(a, dict)
                    and "_unparsed" not in a
                    and p is None
                    for c, t, a, p in prepared
                )
            )
            if can_parallel:
                if budget is not None:
                    budget.consumed_jobs += len(prepared)
                for c, _t, call_args, _p in prepared:
                    if cb.on_call is not None:
                        cb.on_call(c, dict(call_args) if isinstance(call_args, dict) else {})

                def _run_ro(item: tuple[Any, Any, Any, str | None]) -> tuple[str, bool]:
                    if cfg.is_cancelled():
                        return cfg.cancel_tool_text, True
                    try:
                        return str(item[1].fn(**item[2])), False
                    except Exception as exc:  # noqa: BLE001
                        return f"{type(exc).__name__}: {exc}", True

                with ThreadPoolExecutor(
                    max_workers=min(len(prepared), max(2, int(cfg.max_parallel_tools)))
                ) as pool:
                    outcomes = list(pool.map(_run_ro, prepared))
                for (c, _t, _a, _p), (text, error) in zip(prepared, outcomes, strict=True):
                    if cfg.is_cancelled():
                        cancelled_mid = True
                        results.append(_res_entry(c.id, cfg.cancel_tool_text, True))
                        continue
                    if not error:
                        cfg.called.add(c.name)
                    if cb.on_tool_result is not None:
                        cb.on_tool_result(c, text, error)
                    results.append(_res_entry(c.id, text, error))
                ro_images = list(cfg.pop_images() or ())
                if ro_images and results and not cancelled_mid:
                    results[-1]["images"] = ro_images
            else:
                for c, t, call_args, problem in prepared:
                    if cfg.is_cancelled():
                        cancelled_mid = True
                        results.append(_res_entry(c.id, cfg.cancel_tool_text, True))
                        continue
                    if cb.on_call is not None:
                        cb.on_call(c, dict(call_args) if isinstance(call_args, dict) else {})
                    error, images = False, []
                    if t is None:
                        text, error = cfg.not_offered(c.name, by_name), True
                    elif isinstance(call_args, dict) and "_unparsed" in call_args:
                        text, error = UNPARSED, True
                    elif problem:
                        text, error = problem, True
                    else:
                        if budget is not None:
                            if not budget.check_available(c.name):
                                return _exhausted()
                            budget.consumed_jobs += 1
                        try:
                            text = str(t.fn(**call_args))
                            cfg.called.add(c.name)
                            images = list(cfg.pop_images() or ())
                        except Exception as exc:  # noqa: BLE001
                            text, error = f"{type(exc).__name__}: {exc}", True
                    if cb.on_tool_result is not None:
                        cb.on_tool_result(c, text, error)
                    results.append(_res_entry(c.id, text, error, images))

            cfg.messages.append({"role": "tool", "results": results})
            if cancelled_mid:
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


__all__ = ["AgenticLoopConfig", "LoopCallbacks", "extract_finish_reason", "run_agentic_turn"]
