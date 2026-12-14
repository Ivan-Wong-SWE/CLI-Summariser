"""Benchmark the CLI summariser pipeline against unconstrained direct llama.cpp chat.

Starts a single local llama-server via cli_summariser.llm.start_server() with
unbounded output tokens (n_predict="-1") and runs two arms per document:
  direct   - single streaming /v1/chat/completions call with only
             "summarise the following\\n\\n<text>" and no max_tokens limit
  pipeline - real cli_summariser.summariser.summarise() map-reduce path
             (extract -> chunk -> parallel chunk_summarise -> 4-ary reduce),
             instrumented at the HTTP session layer for per-call TTFT and tokens
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cli_summariser import chunking as chunking_module
from cli_summariser import llm
from cli_summariser import summariser as summariser_module
from cli_summariser.chunking import token_count
from cli_summariser.extract_text import extract_text
from cli_summariser.llm import (
    CHUNK_PROMPT_TEMPLATE,
    COMBINE_PROMPT_TEMPLATE,
    DEFAULT_MODEL_PATH,
    SYSTEM_ROLE_CONTENT_PROMPT,
    start_server,
    wait_for_server,
)
from cli_summariser.summariser import summarise

DIRECT_PROMPT_PREFIX = "summarise the following"


def parse_chat_response(payload: dict[str, Any]) -> str:
    """Extract message content, mirroring llm.chunk_summarise."""
    return str(payload["choices"][0]["message"]["content"])


def parse_sse_data_line(line: str) -> dict[str, Any] | None:
    """Return one parsed SSE data payload, or None for comments/DONE/blank."""
    stripped = line.strip()
    if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
        return None
    data = stripped[len("data:") :].strip()
    if data == "[DONE]":
        return None
    parsed = json.loads(data)
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected JSON object in SSE data line, got {type(parsed)}")
    return parsed


def extract_document_text(path: Path) -> str:
    text = extract_text(source=str(path))
    if not text or not text.strip():
        raise ValueError(f"No text extracted from {path}")
    return text


@dataclass
class StreamResult:
    text: str
    ttft_s: float
    total_s: float
    first_chunk_s: float
    usage: dict[str, Any] | None


def stream_chat(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 3600.0,
    clock: Callable[[], float] = time.perf_counter,
) -> StreamResult:
    """POST a streaming chat completion request and measure TTFT + total time."""
    started = clock()
    with session.post(url, json=payload, stream=True, timeout=timeout) as response:
        response.raise_for_status()

        parts: list[str] = []
        ttft: float | None = None
        first_chunk: float | None = None
        usage: dict[str, Any] | None = None

        for raw in response.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            chunk = parse_sse_data_line(line)
            if chunk is None:
                continue
            if chunk.get("error"):
                raise RuntimeError(f"Server error: {chunk['error']}")
            if first_chunk is None:
                first_chunk = clock() - started
            if chunk.get("usage"):
                usage = chunk["usage"]
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            content = delta.get("content") or ""
            if content:
                if ttft is None:
                    ttft = clock() - started
                parts.append(content)

    total = clock() - started
    return StreamResult(
        text="".join(parts),
        ttft_s=float("inf") if ttft is None else ttft,
        total_s=total,
        first_chunk_s=float("inf") if first_chunk is None else first_chunk,
        usage=usage,
    )


@dataclass
class _RecordingResponse:
    """Minimal non-streaming response adapter returned to cli_summariser callers."""

    text: str

    def json(self) -> dict[str, Any]:
        return {"choices": [{"message": {"content": self.text}}]}

    def raise_for_status(self) -> None:
        return None


class _InstrumentedSession:
    """Stream cli_summariser requests and record exact per-call TTFT + usage."""

    def __init__(
        self,
        session: requests.Session,
        baseline: float,
        observations: list[dict[str, Any]],
        *,
        timeout: float = 3600.0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._session = session
        self._baseline = baseline
        self._observations = observations
        self._timeout = timeout
        self._clock = clock

    def post(self, url: str, **kwargs: Any) -> _RecordingResponse:
        payload = kwargs.get("json")
        if isinstance(payload, dict):
            body = dict(payload)
            body["stream"] = True
            body["stream_options"] = {
                **(payload.get("stream_options") or {}),
                "include_usage": True,
            }
            kwargs["json"] = body
        kwargs["stream"] = True
        kwargs.setdefault("timeout", self._timeout)

        started = self._clock()
        with self._session.post(url, **kwargs) as response:
            response.raise_for_status()
            parts: list[str] = []
            ttft: float | None = None
            first_token_offset: float | None = None
            usage: dict[str, Any] | None = None

            for raw in response.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                chunk = parse_sse_data_line(line)
                if chunk is None:
                    continue
                if chunk.get("error"):
                    raise RuntimeError(f"Server error: {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    if ttft is None:
                        now = self._clock()
                        ttft = now - started
                        first_token_offset = now - self._baseline
                    parts.append(content)

            total = self._clock() - started
            text = "".join(parts)
            self._observations.append(
                {
                    "ttft_s": ttft,
                    "total_s": total,
                    "text": text,
                    "usage": usage,
                    "first_token_offset": first_token_offset,
                }
            )
            return _RecordingResponse(text)


@dataclass
class RunResult:
    pdf: str
    arm: str
    mode: str
    chunks: int
    llm_calls: int
    input_tokens: int
    output_tokens: int
    final_tokens: int
    ttft_s: float | None
    first_chunk_s: float | None
    total_s: float
    map_calls: int = 0
    reduce_calls: int = 0
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _usage_int(usage: dict[str, Any] | None, key: str) -> int | None:
    if not usage:
        return None
    value = usage.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _save_summary_file(
    save_dir: Path | None, pdf: Path, arm: str, summary: str
) -> None:
    if save_dir is None or not summary:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    target = save_dir / f"{pdf.stem}.{arm}.txt"
    target.write_text(summary, encoding="utf-8")


def run_direct(
    pdf: Path,
    *,
    base_url: str,
    session: requests.Session,
    context_tokens: int,
    max_tokens: int | None = None,
    timeout: float = 3600.0,
    save_dir: Path | None = None,
) -> RunResult:
    started = time.perf_counter()
    if max_tokens is not None:
        arm = "direct-max-tokens"
        mode = "whole-document-max"
    else:
        arm = "direct"
        mode = "whole-document"

    try:
        text = extract_document_text(pdf)
        user_content = f"{DIRECT_PROMPT_PREFIX}\n\n{text}"
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": user_content}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        input_tokens = token_count(user_content)
        if input_tokens + 64 >= context_tokens:
            return RunResult(
                pdf=pdf.name,
                arm=arm,
                mode=mode,
                chunks=1,
                llm_calls=0,
                input_tokens=input_tokens,
                output_tokens=0,
                final_tokens=0,
                ttft_s=None,
                first_chunk_s=None,
                total_s=time.perf_counter() - started,
                prompt_tokens=input_tokens,
                completion_tokens=0,
                error=(
                    f"Direct input is ~{input_tokens} tokens; context is "
                    f"{context_tokens}. Refusing to truncate."
                ),
            )

        result = stream_chat(
            session,
            f"{base_url}/v1/chat/completions",
            payload,
            timeout=timeout,
        )
        usage = result.usage or {}
        prompt_tokens = _usage_int(usage, "prompt_tokens")
        completion_tokens = _usage_int(usage, "completion_tokens")
        if prompt_tokens is None:
            prompt_tokens = input_tokens
        if completion_tokens is None:
            completion_tokens = token_count(result.text)
        _save_summary_file(save_dir, pdf, arm, result.text)
        return RunResult(
            pdf=pdf.name,
            arm=arm,
            mode=mode,
            chunks=1,
            llm_calls=1,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            final_tokens=completion_tokens,
            ttft_s=result.ttft_s,
            first_chunk_s=result.first_chunk_s,
            total_s=time.perf_counter() - started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        return RunResult(
            pdf=pdf.name,
            arm=arm,
            mode=mode,
            chunks=0,
            llm_calls=0,
            input_tokens=0,
            output_tokens=0,
            final_tokens=0,
            ttft_s=None,
            first_chunk_s=None,
            total_s=time.perf_counter() - started,
            prompt_tokens=0,
            completion_tokens=0,
            error=f"{type(exc).__name__}: {exc}",
        )


@dataclass
class CallRecord:
    kind: str
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    ttft_s: float | None = None
    first_token_offset: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class PipelineResult:
    pdf: str
    summary: str
    chunks: int
    total_s: float
    calls: list[CallRecord]
    error: str | None = None


def run_pipeline(
    pdf: Path,
    *,
    session: requests.Session,
    chat_url: str,
    context_tokens: int,
    timeout: float = 3600.0,
    save_dir: Path | None = None,
) -> PipelineResult:
    records: list[CallRecord] = []
    records_lock = threading.Lock()
    started = time.perf_counter()

    original_extract = summariser_module.extract_text
    original_chunk = summariser_module.chunk_text
    original_chunk_summarise = summariser_module.chunk_summarise
    original_reduce = summariser_module.reduce_many_summaries

    def _record(entry: CallRecord) -> None:
        with records_lock:
            records.append(entry)

    def timed_extract(source: str) -> str:
        began = time.perf_counter()
        try:
            return original_extract(source)
        finally:
            _record(CallRecord("extract", time.perf_counter() - began))

    def timed_chunk(text: str) -> list[str]:
        began = time.perf_counter()
        try:
            return original_chunk(text)
        finally:
            _record(CallRecord("chunk", time.perf_counter() - began))

    def timed_chunk_summarise(chunk: str, session: Any, **kwargs: Any) -> str:
        began = time.perf_counter()
        output = ""
        observations: list[dict[str, Any]] = []
        instrumented = _InstrumentedSession(
            session, started, observations, timeout=timeout
        )
        call_kwargs = dict(kwargs)
        call_kwargs.setdefault("chat_url", chat_url)
        try:
            output = original_chunk_summarise(chunk, instrumented, **call_kwargs)
            return output
        finally:
            elapsed = time.perf_counter() - began
            observation = observations[0] if observations else None
            usage = observation.get("usage") if observation else None
            prompt_tok = _usage_int(usage, "prompt_tokens")
            completion_tok = _usage_int(usage, "completion_tokens")
            if prompt_tok is None:
                prompt_tok_fallback = token_count(
                    SYSTEM_ROLE_CONTENT_PROMPT
                    + "\n\n"
                    + CHUNK_PROMPT_TEMPLATE.format(chunk=chunk)
                )
            else:
                prompt_tok_fallback = prompt_tok
            if completion_tok is None:
                completion_tok_fallback = token_count(output) if output else 0
            else:
                completion_tok_fallback = completion_tok
            _record(
                CallRecord(
                    "chunk-summarise",
                    elapsed,
                    prompt_tok_fallback,
                    completion_tok_fallback,
                    ttft_s=observation["ttft_s"] if observation else None,
                    first_token_offset=(
                        observation["first_token_offset"] if observation else None
                    ),
                    prompt_tokens=prompt_tok,
                    completion_tokens=completion_tok,
                )
            )

    def timed_reduce(summaries: list[str], session: Any, **kwargs: Any) -> str:
        began = time.perf_counter()
        output = ""
        observations: list[dict[str, Any]] = []
        instrumented = _InstrumentedSession(
            session, started, observations, timeout=timeout
        )
        call_kwargs = dict(kwargs)
        call_kwargs.setdefault("chat_url", chat_url)
        try:
            output = original_reduce(summaries, instrumented, **call_kwargs)
            return output
        finally:
            elapsed = time.perf_counter() - began
            observation = observations[0] if observations else None
            usage = observation.get("usage") if observation else None
            prompt_tok = _usage_int(usage, "prompt_tokens")
            completion_tok = _usage_int(usage, "completion_tokens")
            if prompt_tok is None:
                block = "\n\n".join(
                    f"SUMMARY {i + 1}:\n{s}" for i, s in enumerate(summaries)
                )
                prompt_tok_fallback = token_count(
                    SYSTEM_ROLE_CONTENT_PROMPT
                    + "\n\n"
                    + COMBINE_PROMPT_TEMPLATE.format(summaries_block=block)
                )
            else:
                prompt_tok_fallback = prompt_tok
            if completion_tok is None:
                completion_tok_fallback = token_count(output) if output else 0
            else:
                completion_tok_fallback = completion_tok
            _record(
                CallRecord(
                    "reduce",
                    elapsed,
                    prompt_tok_fallback,
                    completion_tok_fallback,
                    ttft_s=observation["ttft_s"] if observation else None,
                    first_token_offset=(
                        observation["first_token_offset"] if observation else None
                    ),
                    prompt_tokens=prompt_tok,
                    completion_tokens=completion_tok,
                )
            )

    with (
        patch.object(summariser_module, "extract_text", timed_extract),
        patch.object(summariser_module, "chunk_text", timed_chunk),
        patch.object(summariser_module, "chunk_summarise", timed_chunk_summarise),
        patch.object(summariser_module, "reduce_many_summaries", timed_reduce),
        patch.object(
            chunking_module,
            "_get_context_window_size",
            lambda url: str(context_tokens),
        ),
    ):
        try:
            result = summarise(input=str(pdf), session=session)
        except Exception as exc:  # noqa: BLE001
            return PipelineResult(
                pdf=pdf.name,
                summary="",
                chunks=0,
                total_s=time.perf_counter() - started,
                calls=records,
                error=f"{type(exc).__name__}: {exc}",
            )

    _save_summary_file(save_dir, pdf, "pipeline", result.summary)
    return PipelineResult(
        pdf=pdf.name,
        summary=result.summary,
        chunks=len(result.chunks),
        total_s=time.perf_counter() - started,
        calls=records,
    )


def _pipeline_to_result(pdf: Path, result: PipelineResult) -> RunResult:
    map_calls = [c for c in result.calls if c.kind == "chunk-summarise"]
    reduce_calls = [c for c in result.calls if c.kind == "reduce"]
    llm_calls = map_calls + reduce_calls

    ttfts = [call.ttft_s for call in llm_calls if call.ttft_s is not None]
    first_offsets = [
        call.first_token_offset
        for call in llm_calls
        if call.first_token_offset is not None
    ]
    llm_prompt_tokens = [
        call.prompt_tokens for call in llm_calls if call.prompt_tokens is not None
    ]
    llm_completion_tokens = [
        call.completion_tokens
        for call in llm_calls
        if call.completion_tokens is not None
    ]

    if len(llm_prompt_tokens) == len(llm_calls) and len(llm_completion_tokens) == len(
        llm_calls
    ):
        prompt_tokens = sum(llm_prompt_tokens)
        completion_tokens = sum(llm_completion_tokens)
    else:
        prompt_tokens = sum(call.input_tokens for call in result.calls)
        completion_tokens = sum(call.output_tokens for call in result.calls)

    return RunResult(
        pdf=pdf.name,
        arm="pipeline",
        mode="map-reduce",
        chunks=result.chunks,
        llm_calls=len(llm_calls),
        map_calls=len(map_calls),
        reduce_calls=len(reduce_calls),
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        final_tokens=token_count(result.summary) if result.summary else 0,
        ttft_s=statistics.median(ttfts) if ttfts else None,
        first_chunk_s=min(first_offsets) if first_offsets else None,
        total_s=result.total_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        error=result.error,
    )


def _median_optional(values: list[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    return statistics.median(clean) if clean else None


def aggregate(results: list[RunResult]) -> list[RunResult]:
    """Collapse repeated runs per (pdf, arm) into one median-timed row."""
    grouped: dict[tuple[str, str], list[RunResult]] = {}
    for result in results:
        grouped.setdefault((result.pdf, result.arm), []).append(result)

    aggregated: list[RunResult] = []
    for (pdf, arm), rows in grouped.items():
        base = rows[0]
        aggregated.append(
            RunResult(
                pdf=pdf,
                arm=arm,
                mode=base.mode,
                chunks=base.chunks,
                llm_calls=base.llm_calls,
                map_calls=base.map_calls,
                reduce_calls=base.reduce_calls,
                input_tokens=base.input_tokens,
                output_tokens=base.output_tokens,
                final_tokens=base.final_tokens,
                ttft_s=_median_optional([row.ttft_s for row in rows]),
                first_chunk_s=_median_optional([row.first_chunk_s for row in rows]),
                total_s=statistics.median([row.total_s for row in rows]),
                prompt_tokens=base.prompt_tokens,
                completion_tokens=base.completion_tokens,
                error=base.error,
            )
        )
    return aggregated


def _prompt_tokens(result: RunResult) -> int:
    return result.prompt_tokens or result.input_tokens


def _completion_tokens(result: RunResult) -> int:
    return result.completion_tokens or result.output_tokens


def _ms_per_token(seconds: float | None, completion_tokens: int) -> float | None:
    if seconds is None or completion_tokens <= 0:
        return None
    return seconds / completion_tokens


def _fmt_ms(value: float | None) -> str:
    return f"{value * 1000:.1f}" if value is not None else "-"


def _calls_label(result: RunResult) -> str:
    if result.arm == "pipeline" and (result.map_calls or result.reduce_calls):
        return f"{result.llm_calls} ({result.map_calls}m+{result.reduce_calls}r)"
    return str(result.llm_calls)


def _run_summary(result: RunResult) -> str:
    completion = _completion_tokens(result)
    ttft_per = _fmt_ms(_ms_per_token(result.ttft_s, completion))
    total_per = _fmt_ms(_ms_per_token(result.total_s, completion))
    ttft = f"{result.ttft_s:.3f}s" if result.ttft_s is not None else "-"
    first = f"{result.first_chunk_s:.3f}s" if result.first_chunk_s is not None else "-"
    ttft_label = "median call" if result.arm == "pipeline" else "call"
    return (
        f"prompt {_prompt_tokens(result)} completion {completion} "
        f"final {result.final_tokens}; TTFT {ttft} ({ttft_label}, first {first}); "
        f"total {result.total_s:.2f}s; TTFT {ttft_per} ms/tok, "
        f"total {total_per} ms/tok"
    )


def print_report(
    results: list[RunResult],
    *,
    context_tokens: int | None = None,
    server_note: str | None = None,
    model_name: str | None = None,
    host: str = "127.0.0.1",
    direct_max_tokens: int | None = None,
) -> None:
    print()
    if context_tokens is not None or server_note is not None:
        context = context_tokens if context_tokens is not None else "unknown"
        model_label = model_name or DEFAULT_MODEL_PATH.name
        print(
            f"Model: {model_label} | Context: {context} tokens | "
            f"Local host: {host} ($0.00 API cost) | flags: {server_note or 'n/a'}"
        )
    if direct_max_tokens is not None:
        print(f"Direct max_tokens control arm: {direct_max_tokens}")

    header = (
        f"{'pdf':<20} {'arm':<18} {'chunks':>6} {'calls':>11} "
        f"{'prompt_tok':>11} {'completion_tok':>15} {'final_tok':>10} "
        f"{'ttft_med':>9} {'first_s':>8} {'total_s':>8} "
        f"{'ttft_ms/tok':>12} {'total_ms/tok':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        completion = _completion_tokens(r)
        ttft = f"{r.ttft_s:.3f}" if r.ttft_s is not None else "-"
        first = f"{r.first_chunk_s:.3f}" if r.first_chunk_s is not None else "-"
        print(
            f"{r.pdf:<20} {r.arm:<18} {r.chunks:>6} {_calls_label(r):>11} "
            f"{_prompt_tokens(r):>11} {completion:>15} {r.final_tokens:>10} "
            f"{ttft:>9} {first:>8} {r.total_s:>8.2f} "
            f"{_fmt_ms(_ms_per_token(r.ttft_s, completion)):>12} "
            f"{_fmt_ms(_ms_per_token(r.total_s, completion)):>13}"
        )
        if r.error:
            print(f"  ERROR: {r.error}")

    print("\nTAKEAWAY")
    by_doc: dict[str, dict[str, RunResult]] = {}
    for r in results:
        by_doc.setdefault(r.pdf, {})[r.arm] = r
    for pdf, arms in sorted(by_doc.items()):
        print(f"  {pdf}")
        for arm_name in ("direct", "direct-max-tokens", "pipeline"):
            result = arms.get(arm_name)
            if result is not None:
                print(f"    {arm_name}: {_run_summary(result)}")

        direct = arms.get("direct")
        pipeline = arms.get("pipeline")
        if direct and pipeline and direct.error is None and pipeline.error is None:
            speedup = direct.total_s / pipeline.total_s if pipeline.total_s > 0 else 0.0
            ratio = pipeline.total_s / direct.total_s if direct.total_s > 0 else 0.0
            print(
                f"  TAKEAWAY: pipeline total {pipeline.total_s:.2f}s vs "
                f"direct {direct.total_s:.2f}s ({speedup:.2f}x speedup, "
                f"{ratio:.2f}x duration); {pipeline.llm_calls} calls "
                f"({pipeline.map_calls} map + {pipeline.reduce_calls} reduce) "
                f"vs {direct.llm_calls}; {pipeline.chunks} chunks"
            )
            if (
                direct.ttft_s is not None
                and pipeline.ttft_s is not None
                and direct.ttft_s > 0
                and pipeline.ttft_s > 0
            ):
                ttft_speedup = direct.ttft_s / pipeline.ttft_s
                ttft_ratio = pipeline.ttft_s / direct.ttft_s
                print(
                    f"  TTFT: pipeline {pipeline.ttft_s:.3f}s vs "
                    f"direct {direct.ttft_s:.3f}s ({ttft_speedup:.2f}x faster, "
                    f"{ttft_ratio:.2f}x)"
                )
            else:
                print("  TTFT: n/a (per-call timing unavailable)")

            direct_completion = _completion_tokens(direct)
            pipeline_completion = _completion_tokens(pipeline)
            if direct_completion > 0 and pipeline_completion > 0:
                direct_per = _ms_per_token(direct.total_s, direct_completion)
                pipeline_per = _ms_per_token(pipeline.total_s, pipeline_completion)
                if direct_per is not None and pipeline_per is not None:
                    print(
                        f"  Per completion token: pipeline total "
                        f"{pipeline_per * 1000:.1f}ms/tok vs direct "
                        f"{direct_per * 1000:.1f}ms/tok "
                        f"({pipeline_per / direct_per:.2f}x)"
                    )

        max_arm = arms.get("direct-max-tokens")
        if max_arm and pipeline and max_arm.error is None and pipeline.error is None:
            ratio = pipeline.total_s / max_arm.total_s if max_arm.total_s > 0 else 0.0
            print(
                f"  TAKEAWAY (max_tokens): pipeline total "
                f"{pipeline.total_s:.2f}s vs direct-max-tokens "
                f"{max_arm.total_s:.2f}s ({ratio:.2f}x)"
            )

        if not any(
            arm.error is None
            for arm in arms.values()
            if arm.arm in {"direct", "direct-max-tokens", "pipeline"}
        ):
            print(f"  {pdf}: incomplete comparison (see ERROR rows above)")

    print(
        "  Local execution: llama.cpp GGUF inference on loopback; "
        "0 external API calls, $0.00 API cost."
    )


def write_json(results: list[RunResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.__dict__ for r in results], indent=2) + "\n")


@contextlib.contextmanager
def running_server(
    *,
    model: Path,
    host: str,
    port: int,
    n_predict: str = "-1",
    no_cache_prompt: bool = False,
):
    process = start_server(
        model_path=model,
        port=str(port),
        host=host,
        no_cache_prompt=no_cache_prompt,
        n_predict=n_predict,
    )
    try:
        health_url = f"http://{host}:{port}/health"
        if not wait_for_server(url=health_url, timeout=300.0):
            retcode = process.poll()
            detail = f" (exited with {retcode})" if retcode is not None else ""
            raise RuntimeError(f"llama-server did not become healthy{detail}")
        yield process
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        action="append",
        type=Path,
        default=None,
        help="PDF or text file to benchmark; repeatable. Defaults to biomechanics.pdf and tendon.pdf.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--save-summaries",
        type=Path,
        default=None,
        help="Optional directory to write generated summaries from each arm.",
    )
    parser.add_argument(
        "--direct-max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Optional extra direct arm with max_tokens=N to isolate prefill vs generation.",
    )
    parser.add_argument(
        "--no-cache-prompt",
        action="store_true",
        help="Start llama-server with --no-cache-prompt.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pdfs = args.pdf or [ROOT / "biomechanics.pdf", ROOT / "tendon.pdf"]
    missing = [str(p) for p in pdfs if not p.exists()]
    if missing:
        print(f"Missing PDF(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    if args.direct_max_tokens is not None and args.direct_max_tokens <= 0:
        print("--direct-max-tokens must be positive", file=sys.stderr)
        return 2
    if args.repeat <= 0:
        print("--repeat must be positive", file=sys.stderr)
        return 2

    base_url = f"http://{args.host}:{args.port}"
    chat_url = f"{base_url}/v1/chat/completions"
    context_tokens = llm._get_native_context_size(args.model)
    gpu = llm.has_compatible_gpu()
    batch, ub, ngl = ("4096", "1024", "999") if gpu else ("2048", "512", "0")
    cache_flag = "--no-cache-prompt" if args.no_cache_prompt else "--cache-prompt"
    server_note = (
        f"-c {context_tokens} -n -1 --temp 0.2 {cache_flag} "
        f"-b {batch} -ub {ub} -ngl {ngl}"
    )

    results: list[RunResult] = []
    with requests.Session() as session:
        for repeat in range(args.repeat):
            if repeat:
                print(f"--- repeat {repeat + 1}/{args.repeat} (server restarted) ---")
            with running_server(
                model=args.model,
                host=args.host,
                port=args.port,
                n_predict="-1",
                no_cache_prompt=args.no_cache_prompt,
            ):
                # Warm up CUDA/KV allocator without touching benchmark prompts.
                stream_chat(
                    session,
                    chat_url,
                    {
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                        "temperature": 0,
                        "stream": True,
                    },
                    timeout=args.timeout,
                )
                for pdf in pdfs:
                    print(f"[{pdf.name}] Running direct arm...", flush=True)
                    direct_res = run_direct(
                        pdf,
                        base_url=base_url,
                        session=session,
                        context_tokens=context_tokens,
                        timeout=args.timeout,
                        save_dir=args.save_summaries,
                    )
                    print(
                        f"[{pdf.name}] direct finished in {direct_res.total_s:.2f}s"
                        + (f" (error: {direct_res.error})" if direct_res.error else ""),
                        flush=True,
                    )
                    results.append(direct_res)
                    if args.direct_max_tokens is not None:
                        print(
                            f"[{pdf.name}] Running direct-max-tokens={args.direct_max_tokens}...",
                            flush=True,
                        )
                        max_res = run_direct(
                            pdf,
                            base_url=base_url,
                            session=session,
                            context_tokens=context_tokens,
                            max_tokens=args.direct_max_tokens,
                            timeout=args.timeout,
                            save_dir=args.save_summaries,
                        )
                        print(
                            f"[{pdf.name}] direct-max-tokens finished in {max_res.total_s:.2f}s"
                            + (f" (error: {max_res.error})" if max_res.error else ""),
                            flush=True,
                        )
                        results.append(max_res)
                    print(f"[{pdf.name}] Running pipeline arm...", flush=True)
                    pipe_res = _pipeline_to_result(
                        pdf,
                        run_pipeline(
                            pdf,
                            session=session,
                            chat_url=chat_url,
                            context_tokens=context_tokens,
                            timeout=args.timeout,
                            save_dir=args.save_summaries,
                        ),
                    )
                    print(
                        f"[{pdf.name}] pipeline finished in {pipe_res.total_s:.2f}s"
                        + (f" (error: {pipe_res.error})" if pipe_res.error else ""),
                        flush=True,
                    )
                    results.append(pipe_res)

    results = aggregate(results)
    print_report(
        results,
        context_tokens=context_tokens,
        server_note=server_note,
        model_name=args.model.name,
        host=args.host,
        direct_max_tokens=args.direct_max_tokens,
    )
    if args.json:
        write_json(results, args.json)
        print(f"\nWrote {args.json}")
    return 0 if results and all(r.error is None for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
