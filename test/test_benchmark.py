import importlib.util
import json
import statistics
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cli_summariser import chunking as chunking_module
from cli_summariser import llm as llm_module
from cli_summariser import summariser as summariser_module

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark", ROOT / "benchmark.py")
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
sys.modules["benchmark"] = benchmark
spec.loader.exec_module(benchmark)


def test_parse_chat_response_extracts_content():
    payload = {"choices": [{"message": {"content": "hello"}}]}
    assert benchmark.parse_chat_response(payload) == "hello"


def test_parse_sse_data_line_skips_comments_and_done():
    assert benchmark.parse_sse_data_line(": keepalive") is None
    assert benchmark.parse_sse_data_line("data: [DONE]") is None
    assert benchmark.parse_sse_data_line('data: {"choices": []}') == {"choices": []}


def test_parse_sse_data_line_rejects_bad_json_and_non_objects():
    with pytest.raises(json.JSONDecodeError):
        benchmark.parse_sse_data_line("data: not json")
    with pytest.raises(TypeError, match="JSON object"):
        benchmark.parse_sse_data_line("data: []")


class _FakeResponse:
    def __init__(self, lines: list[bytes]):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self) -> None:
        pass

    def iter_lines(self):
        return iter(self._lines)


class _FakeSession:
    def __init__(self, lines: list[bytes]):
        self._lines = lines
        self.posts = 0
        self.last_json: dict | None = None

    def post(self, *args, **kwargs):
        self.posts += 1
        self.last_json = kwargs.get("json")
        return _FakeResponse(self._lines)


def _sse(*chunks: dict) -> list[bytes]:
    return [f"data: {json.dumps(c)}\n".encode() for c in chunks] + [b"data: [DONE]"]


def test_stream_chat_measures_ttft_and_accumulates_text():
    lines = _sse(
        {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": " world"}, "finish_reason": None}]},
    )
    times = iter([0.0, 0.10, 0.20, 0.50])
    result = benchmark.stream_chat(
        _FakeSession(lines),  # type: ignore[arg-type]
        "http://127.0.0.1:8080/v1/chat/completions",
        {},
        clock=lambda: next(times),
    )

    assert result.text == "Hello world"
    assert result.first_chunk_s == 0.10
    assert result.ttft_s == 0.20
    assert result.total_s == 0.50


def test_stream_chat_reads_usage_when_present():
    lines = _sse(
        {"choices": [{"delta": {"content": "hi"}}]},
        {"usage": {"prompt_tokens": 10, "completion_tokens": 2}},
    )
    times = iter([0.0, 0.01, 0.02, 0.03])
    result = benchmark.stream_chat(
        _FakeSession(lines),  # type: ignore[arg-type]
        "http://127.0.0.1:8080/v1/chat/completions",
        {},
        clock=lambda: next(times),
    )

    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 2}


def test_stream_chat_raises_on_error_payload():
    lines = _sse({"error": {"message": "boom"}})
    times = iter([0.0, 0.01])
    with pytest.raises(RuntimeError, match="boom"):
        benchmark.stream_chat(
            _FakeSession(lines),  # type: ignore[arg-type]
            "http://127.0.0.1:8080/v1/chat/completions",
            {},
            clock=lambda: next(times),
        )


def test_instrumented_session_records_first_token_offset_before_stream_end():
    lines = _sse(
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "First"}}]},
        {"choices": [{"delta": {"content": " trailing"}}]},
        {"usage": {"prompt_tokens": 50, "completion_tokens": 2}},
    )
    # baseline=10.0, started=10.5, first token=11.4 (ttft=0.9, offset=1.4), end=15.5 (total=5.0)
    times = iter([10.5, 11.4, 15.5])
    observations: list[dict] = []
    instrumented = benchmark._InstrumentedSession(
        _FakeSession(lines),  # type: ignore[arg-type]
        baseline=10.0,
        observations=observations,
        clock=lambda: next(times),
    )

    resp = instrumented.post(
        "http://127.0.0.1:8080/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )

    assert resp.json()["choices"][0]["message"]["content"] == "First trailing"
    assert len(observations) == 1
    assert observations[0]["ttft_s"] == pytest.approx(0.9)
    assert observations[0]["first_token_offset"] == pytest.approx(1.4)
    assert observations[0]["total_s"] == pytest.approx(5.0)


def test_run_direct_sends_unconstrained_streaming_request(tmp_path, monkeypatch):
    doc = tmp_path / "doc.txt"
    doc.write_text("hello world", encoding="utf-8")
    monkeypatch.setattr(benchmark, "token_count", lambda text: len(text.split()))
    session = _FakeSession(_sse({"choices": [{"delta": {"content": "summary"}}]}))
    save_dir = tmp_path / "out"

    result = benchmark.run_direct(
        doc,
        base_url="http://127.0.0.1:8080",
        session=session,  # type: ignore[arg-type]
        context_tokens=100_000,
        save_dir=save_dir,
    )

    assert result.error is None
    assert result.chunks == 1
    assert result.llm_calls == 1
    assert result.output_tokens == 1
    payload = session.last_json
    assert payload is not None
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert "max_tokens" not in payload
    assert "temperature" not in payload
    assert len(payload["messages"]) == 1
    assert payload["messages"][0]["role"] == "user"
    assert payload["messages"][0]["content"].startswith("summarise the following")
    assert "hello world" in payload["messages"][0]["content"]
    assert (save_dir / "doc.direct.txt").read_text(encoding="utf-8") == "summary"


def test_run_direct_records_error_when_over_context(tmp_path, monkeypatch):
    doc = tmp_path / "doc.txt"
    doc.write_text("x " * 100, encoding="utf-8")
    monkeypatch.setattr(benchmark, "token_count", lambda text: 1000)
    session = _FakeSession([])

    result = benchmark.run_direct(
        doc,
        base_url="http://127.0.0.1:8080",
        session=session,  # type: ignore[arg-type]
        context_tokens=100,
    )

    assert result.error is not None
    assert "context" in result.error
    assert session.posts == 0


def test_run_direct_uses_extract_text_for_pdf(tmp_path, monkeypatch):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    extracted: list[str] = []
    chunks_seen: list[str] = []

    def fake_extract(source):
        extracted.append(Path(source).suffix)
        return "shared document text"

    def fake_chunk_summarise(chunk, session, **kwargs):
        chunks_seen.append(chunk)
        return "summary"

    monkeypatch.setattr(benchmark, "extract_text", fake_extract)
    monkeypatch.setattr(summariser_module, "extract_text", fake_extract)
    monkeypatch.setattr(summariser_module, "chunk_text", lambda text: [text])
    monkeypatch.setattr(summariser_module, "chunk_summarise", fake_chunk_summarise)
    monkeypatch.setattr(
        summariser_module,
        "reduce_many_summaries",
        lambda sums, session, **kwargs: "merged",
    )
    monkeypatch.setattr(chunking_module, "_get_context_window_size", lambda url: "1000")
    monkeypatch.setattr(benchmark, "token_count", lambda text: len(text.split()))

    direct_session = _FakeSession(
        _sse({"choices": [{"delta": {"content": "summary"}}]})
    )
    direct = benchmark.run_direct(
        pdf,
        base_url="http://127.0.0.1:8080",
        session=direct_session,  # type: ignore[arg-type]
        context_tokens=1000,
    )
    pipeline_result = benchmark.run_pipeline(
        pdf,
        session=_FakeSession(_sse({"choices": [{"delta": {"content": "summary"}}]})),  # type: ignore[arg-type]
        chat_url="http://127.0.0.1:8080/v1/chat/completions",
        context_tokens=1000,
    )
    converted = benchmark._pipeline_to_result(pdf, pipeline_result)

    assert extracted == [".pdf", ".pdf"]
    assert direct.error is None
    assert direct_session.last_json is not None
    assert "shared document text" in direct_session.last_json["messages"][0]["content"]
    assert chunks_seen and "shared document text" in chunks_seen[0]
    assert converted.error is None


def test_run_direct_max_tokens_variant(tmp_path, monkeypatch):
    doc = tmp_path / "doc.txt"
    doc.write_text("hello world", encoding="utf-8")
    monkeypatch.setattr(benchmark, "token_count", lambda text: len(text.split()))
    session = _FakeSession(_sse({"choices": [{"delta": {"content": "summary"}}]}))

    result = benchmark.run_direct(
        doc,
        base_url="http://127.0.0.1:8080",
        session=session,  # type: ignore[arg-type]
        context_tokens=100_000,
        max_tokens=123,
    )

    assert result.error is None
    assert result.arm == "direct-max-tokens"
    assert session.last_json is not None
    assert session.last_json["max_tokens"] == 123
    assert "temperature" not in session.last_json


def test_run_direct_uses_usage_when_present(tmp_path, monkeypatch):
    doc = tmp_path / "doc.txt"
    doc.write_text("hello world", encoding="utf-8")
    monkeypatch.setattr(benchmark, "token_count", lambda text: len(text.split()))
    session = _FakeSession(
        _sse(
            {"choices": [{"delta": {"content": "summary"}}]},
            {"usage": {"prompt_tokens": 123, "completion_tokens": 7}},
        )
    )

    result = benchmark.run_direct(
        doc,
        base_url="http://127.0.0.1:8080",
        session=session,  # type: ignore[arg-type]
        context_tokens=100_000,
    )

    assert result.error is None
    assert result.prompt_tokens == 123
    assert result.completion_tokens == 7
    assert result.input_tokens == 123
    assert result.output_tokens == 7
    assert result.final_tokens == 7


def test_run_pipeline_records_calls_and_phases(tmp_path, monkeypatch):
    chat_url = "http://127.0.0.1:8080/v1/chat/completions"

    def fake_chunk_summarise(chunk, session, **kwargs):
        assert kwargs.get("chat_url") == chat_url
        response = session.post(chat_url, json={"messages": [], "stream": True})
        assert response.json()["choices"][0]["message"]["content"] == "summary"
        return f"summary of {chunk}"

    def fake_reduce(summaries, session, **kwargs):
        assert kwargs.get("chat_url") == chat_url
        response = session.post(chat_url, json={"messages": [], "stream": True})
        assert response.json()["choices"][0]["message"]["content"] == "summary"
        return "merged"

    monkeypatch.setattr(summariser_module, "extract_text", lambda source: "doc text")
    monkeypatch.setattr(summariser_module, "chunk_text", lambda text: ["one", "two"])
    monkeypatch.setattr(
        summariser_module,
        "token_count",
        lambda text: len(text.split()),
    )
    monkeypatch.setattr(summariser_module, "chunk_summarise", fake_chunk_summarise)
    monkeypatch.setattr(summariser_module, "reduce_many_summaries", fake_reduce)
    monkeypatch.setattr(chunking_module, "_get_context_window_size", lambda url: "1000")
    monkeypatch.setattr(benchmark, "token_count", lambda text: len(text.split()))

    result = benchmark.run_pipeline(
        tmp_path / "doc.txt",
        session=_FakeSession(  # type: ignore[arg-type]
            _sse(
                {"choices": [{"delta": {"content": "summary"}}]},
                {"usage": {"prompt_tokens": 11, "completion_tokens": 6}},
            )
        ),
        chat_url=chat_url,
        context_tokens=1000,
        save_dir=tmp_path / "out",
    )

    assert result.error is None
    assert result.chunks == 2
    assert (tmp_path / "out" / "doc.pipeline.txt").read_text(
        encoding="utf-8"
    ) == "merged"

    kinds = [call.kind for call in result.calls]
    assert kinds.count("extract") == 1
    assert kinds.count("chunk") == 1
    assert kinds.count("chunk-summarise") == 2
    assert kinds.count("reduce") == 1

    llm_calls = [
        call for call in result.calls if call.kind in {"chunk-summarise", "reduce"}
    ]
    assert len(llm_calls) == 3
    assert all(call.ttft_s is not None for call in llm_calls)
    assert all(call.first_token_offset is not None for call in llm_calls)
    assert all(
        call.prompt_tokens == 11 and call.completion_tokens == 6 for call in llm_calls
    )

    converted = benchmark._pipeline_to_result(tmp_path / "doc.txt", result)
    assert converted.map_calls == 2
    assert converted.reduce_calls == 1
    assert converted.prompt_tokens == 33
    assert converted.completion_tokens == 18
    assert converted.ttft_s == pytest.approx(
        statistics.median(
            [call.ttft_s for call in llm_calls if call.ttft_s is not None]
        )
    )
    assert converted.first_chunk_s == pytest.approx(
        min(
            call.first_token_offset
            for call in llm_calls
            if call.first_token_offset is not None
        )
    )
    assert converted.first_chunk_s <= converted.total_s


def test_run_pipeline_records_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(summariser_module, "extract_text", lambda source: "doc")
    monkeypatch.setattr(summariser_module, "chunk_text", lambda text: ["one"])
    monkeypatch.setattr(
        summariser_module,
        "chunk_summarise",
        lambda chunk, session, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(chunking_module, "_get_context_window_size", lambda url: "1000")
    monkeypatch.setattr(benchmark, "token_count", lambda text: 1)

    result = benchmark.run_pipeline(
        tmp_path / "doc.txt",
        session=MagicMock(),
        chat_url="http://127.0.0.1:8080/v1/chat/completions",
        context_tokens=1000,
    )

    assert result.error is not None
    assert "boom" in result.error


def test_running_server_starts_with_unbounded_n_predict_and_cleans_up(monkeypatch):
    fake_proc = MagicMock()
    start_calls: list[dict] = []

    def fake_start_server(**kwargs):
        start_calls.append(kwargs)
        return fake_proc

    monkeypatch.setattr(benchmark, "start_server", fake_start_server)
    monkeypatch.setattr(benchmark, "wait_for_server", lambda url, timeout: True)

    with benchmark.running_server(
        model=Path("m.gguf"), host="127.0.0.1", port=8080, n_predict="-1"
    ) as proc:
        assert proc is fake_proc

    assert start_calls[0]["n_predict"] == "-1"
    fake_proc.terminate.assert_called_once()
    fake_proc.wait.assert_called_once_with(timeout=10)


def test_parse_args_defaults():
    args = benchmark.parse_args([])
    assert args.direct_max_tokens is None
    assert args.port == 8080
    assert args.timeout == 3600.0
    assert args.no_cache_prompt is False


def test_pipeline_to_result_falls_back_to_token_counts_without_usage():
    calls = [
        benchmark.CallRecord("chunk-summarise", 1.0, input_tokens=10, output_tokens=5),
        benchmark.CallRecord("reduce", 2.0, input_tokens=20, output_tokens=7),
    ]
    result = benchmark.PipelineResult(
        pdf="a.pdf",
        summary="final",
        chunks=2,
        total_s=3.0,
        calls=calls,
    )

    converted = benchmark._pipeline_to_result(Path("a.pdf"), result)

    assert converted.map_calls == 1
    assert converted.reduce_calls == 1
    assert converted.prompt_tokens == 30
    assert converted.completion_tokens == 12


def test_print_report_contains_both_arms_and_takeaway(capsys):
    results = [
        benchmark.RunResult(
            pdf="tendon.pdf",
            arm="direct",
            mode="whole-document",
            chunks=1,
            llm_calls=1,
            input_tokens=48000,
            output_tokens=2000,
            final_tokens=2000,
            ttft_s=29.88,
            first_chunk_s=29.88,
            total_s=1800.0,
            prompt_tokens=48000,
            completion_tokens=2000,
        ),
        benchmark.RunResult(
            pdf="tendon.pdf",
            arm="pipeline",
            mode="map-reduce",
            chunks=19,
            llm_calls=24,
            map_calls=19,
            reduce_calls=5,
            input_tokens=50000,
            output_tokens=4000,
            final_tokens=450,
            ttft_s=0.92,
            first_chunk_s=1.10,
            total_s=600.0,
            prompt_tokens=50000,
            completion_tokens=4000,
        ),
    ]
    benchmark.print_report(
        results, context_tokens=131072, server_note="-c 131072 -n -1"
    )
    out = capsys.readouterr().out
    assert "direct" in out and "pipeline" in out
    assert "TAKEAWAY" in out
    assert "3.00x speedup" in out
    assert "32.48x faster" in out
    assert "19m+5r" in out
    assert "$0.00 API cost" in out


def test_write_json_is_roundtrippable(tmp_path):
    results = [
        benchmark.RunResult(
            pdf="a.pdf",
            arm="direct",
            mode="whole-document",
            chunks=1,
            llm_calls=1,
            input_tokens=100,
            output_tokens=20,
            final_tokens=20,
            ttft_s=0.5,
            first_chunk_s=0.5,
            total_s=2.0,
        )
    ]
    path = tmp_path / "out.json"
    benchmark.write_json(results, path)
    assert json.loads(path.read_text())[0]["arm"] == "direct"


def test_aggregate_medians_across_repeats():
    results = [
        benchmark.RunResult(
            pdf="a.pdf",
            arm="direct",
            mode="whole-document",
            chunks=1,
            llm_calls=1,
            input_tokens=100,
            output_tokens=20,
            final_tokens=20,
            ttft_s=0.5,
            first_chunk_s=0.5,
            total_s=2.0,
        ),
        benchmark.RunResult(
            pdf="a.pdf",
            arm="direct",
            mode="whole-document",
            chunks=1,
            llm_calls=1,
            input_tokens=100,
            output_tokens=20,
            final_tokens=20,
            ttft_s=1.5,
            first_chunk_s=1.5,
            total_s=4.0,
        ),
        benchmark.RunResult(
            pdf="a.pdf",
            arm="pipeline",
            mode="map-reduce",
            chunks=2,
            llm_calls=3,
            map_calls=2,
            reduce_calls=1,
            input_tokens=120,
            output_tokens=30,
            final_tokens=25,
            ttft_s=0.4,
            first_chunk_s=0.7,
            total_s=3.0,
        ),
        benchmark.RunResult(
            pdf="a.pdf",
            arm="pipeline",
            mode="map-reduce",
            chunks=2,
            llm_calls=3,
            map_calls=2,
            reduce_calls=1,
            input_tokens=120,
            output_tokens=30,
            final_tokens=25,
            ttft_s=1.4,
            first_chunk_s=1.7,
            total_s=5.0,
        ),
    ]
    aggregated = benchmark.aggregate(results)
    assert len(aggregated) == 2
    direct, pipeline = aggregated
    assert direct.total_s == 3.0
    assert direct.ttft_s == pytest.approx(1.0)
    assert pipeline.total_s == 4.0
    assert pipeline.ttft_s == pytest.approx(0.9)
    assert pipeline.first_chunk_s == 1.2


@pytest.mark.e2e
def test_benchmark_pipeline_vs_direct_e2e(tmp_path):
    """Run the real local benchmark against biomechanics.pdf (and tendon.pdf)."""
    if not llm_module.LLAMA_SERVER_EXE.exists():
        pytest.skip(f"llama-server binary not found at {llm_module.LLAMA_SERVER_EXE}")
    if not llm_module.DEFAULT_MODEL_PATH.exists():
        pytest.skip(f"model not found at {llm_module.DEFAULT_MODEL_PATH}")

    pdfs = [ROOT / "biomechanics.pdf", ROOT / "tendon.pdf"]
    missing = [p for p in pdfs if not p.exists()]
    if missing:
        pytest.skip(f"missing benchmark PDF(s): {', '.join(str(p) for p in missing)}")

    json_out = tmp_path / "benchmark_results.json"
    summary_dir = tmp_path / "summaries"
    argv = [
        "--pdf",
        str(ROOT / "biomechanics.pdf"),
        "--pdf",
        str(ROOT / "tendon.pdf"),
        "--json",
        str(json_out),
        "--save-summaries",
        str(summary_dir),
    ]
    exit_code = benchmark.main(argv)
    assert exit_code == 0

    rows = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(rows) == 4
    assert all(row["error"] is None for row in rows)
    assert all(row["completion_tokens"] > 0 for row in rows)
    assert (
        (summary_dir / "biomechanics.pipeline.txt").read_text(encoding="utf-8").strip()
    )
    assert (summary_dir / "tendon.pipeline.txt").read_text(encoding="utf-8").strip()
