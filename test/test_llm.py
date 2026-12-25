import contextlib
import json
import subprocess
import sys
import types
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from cli_summariser import llm

CHAT_URL = llm.CHAT_URL
POPEN = "cli_summariser.llm.subprocess.Popen"
URLOPEN = "cli_summariser.llm.urllib.request.urlopen"


class _FakeUrlResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body


def _session_returning(content: str) -> MagicMock:
    session = MagicMock()
    session.post.return_value.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    return session


def _health_response(status: int = 200, body: bytes = b'{"status": "ok"}'):
    """A urlopen() result usable as a context manager."""
    response = MagicMock()
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    response.status = status
    response.read.return_value = body
    return response


# ---------------------------------------------------------------------------
# _get_context_window_size()
# ---------------------------------------------------------------------------


class TestGetContextWindowSize:
    def test_success_returns_digits_as_string(self):
        body = b'{"n_ctx": 8192}'
        with patch(URLOPEN, return_value=_FakeUrlResponse(body)):
            result = llm._get_context_window_size("http://127.0.0.1:8080/models")
        assert result == "8192"

    def test_raises_when_n_ctx_missing(self):
        """No "n_ctx" key -> first re.search is None -> .group() AttributeError."""
        body = b'{"no_such_field": true}'
        with (
            patch(URLOPEN, return_value=_FakeUrlResponse(body)),
            pytest.raises(AttributeError),
        ):
            llm._get_context_window_size("http://127.0.0.1:8080/models")

    def test_raises_when_n_ctx_has_no_digits(self):
        body = b'{"n_ctx":"none","other":1}'
        with (
            patch(URLOPEN, return_value=_FakeUrlResponse(body)),
            pytest.raises(AttributeError),
        ):
            llm._get_context_window_size("http://127.0.0.1:8080/models")

    def test_propagates_urlopen_errors(self):
        with (
            patch(URLOPEN, side_effect=OSError("refused")),
            pytest.raises(OSError),
        ):
            llm._get_context_window_size("http://127.0.0.1:8080/models")


# ---------------------------------------------------------------------------
# has_compatible_gpu()
# ---------------------------------------------------------------------------


class TestHasCompatibleGpu:
    def test_true_on_macos_without_checking_nvidia(self):
        with (
            patch.object(llm.platform, "system", return_value="Darwin"),
            patch.object(llm.shutil, "which") as mock_which,
        ):
            assert llm.has_compatible_gpu() is True
        mock_which.assert_not_called()

    def test_false_when_nvidia_smi_not_installed(self):
        with (
            patch.object(llm.platform, "system", return_value="Linux"),
            patch.object(llm.shutil, "which", return_value=None),
            patch.object(llm.subprocess, "run") as mock_run,
        ):
            assert llm.has_compatible_gpu() is False
        mock_run.assert_not_called()

    def test_true_when_nvidia_smi_succeeds(self):
        with (
            patch.object(llm.platform, "system", return_value="Linux"),
            patch.object(llm.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            patch.object(
                llm.subprocess, "run", return_value=MagicMock(returncode=0)
            ) as mock_run,
        ):
            assert llm.has_compatible_gpu() is True
        mock_run.assert_called_once_with(
            ["nvidia-smi"], stdout=subprocess.DEVNULL, timeout=2, check=False
        )

    def test_false_when_nvidia_smi_returns_nonzero(self):
        with (
            patch.object(llm.platform, "system", return_value="Linux"),
            patch.object(llm.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            patch.object(llm.subprocess, "run", return_value=MagicMock(returncode=9)),
        ):
            assert llm.has_compatible_gpu() is False

    @pytest.mark.parametrize(
        "error",
        [subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=2), OSError("nope")],
    )
    def test_false_when_nvidia_smi_errors(self, error):
        with (
            patch.object(llm.platform, "system", return_value="Linux"),
            patch.object(llm.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            patch.object(llm.subprocess, "run", side_effect=error),
        ):
            assert llm.has_compatible_gpu() is False


# ---------------------------------------------------------------------------
# _has_cuda_support()
# ---------------------------------------------------------------------------


class TestHasCudaSupport:
    def test_true_when_cuda_dll_exists_windows(self, monkeypatch, tmp_path):
        dll = tmp_path / "ggml-cuda.dll"
        dll.write_bytes(b"")
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", tmp_path / "llama-server.exe")
        with patch.object(llm.platform, "system", return_value="Windows"):
            assert llm._has_cuda_support() is True

    def test_false_when_cuda_dll_missing_windows(self, monkeypatch, tmp_path):
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", tmp_path / "llama-server.exe")
        with patch.object(llm.platform, "system", return_value="Windows"):
            assert llm._has_cuda_support() is False

    def test_false_on_linux_without_so(self, monkeypatch, tmp_path):
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", tmp_path / "llama-server")
        with patch.object(llm.platform, "system", return_value="Linux"):
            assert llm._has_cuda_support() is False

    def test_true_on_linux_with_so(self, monkeypatch, tmp_path):
        so = tmp_path / "libggml-cuda.so"
        so.write_bytes(b"")
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", tmp_path / "llama-server")
        with patch.object(llm.platform, "system", return_value="Linux"):
            assert llm._has_cuda_support() is True

    def test_binary_and_cuda_lib_names_by_os(self):
        with patch.object(llm.platform, "system", return_value="Windows"):
            assert llm._llama_server_binary_name() == "llama-server.exe"
            assert llm._cuda_library_name() == "ggml-cuda.dll"
        with patch.object(llm.platform, "system", return_value="Linux"):
            assert llm._llama_server_binary_name() == "llama-server"
            assert llm._cuda_library_name() == "libggml-cuda.so"


# ---------------------------------------------------------------------------
# start_server()
# ---------------------------------------------------------------------------


def _base_cmd(
    exe,
    model="model.gguf",
    port="1234",
    host="0.0.0.0",
    temp="0.5",
    ctx=llm.DEFAULT_MAX_CTX,
):
    return [
        str(exe),
        "-m",
        model,
        "--port",
        port,
        "--host",
        host,
        "--temp",
        temp,
        "--cache-prompt",
        "-n",
        "512",
        "-cb",
        "-c",
        str(ctx),
    ]


class TestStartServer:
    @pytest.fixture(autouse=True)
    def fake_binaries(self, monkeypatch, tmp_path):
        exe = tmp_path / "llama-server.exe"
        model = tmp_path / "model.gguf"
        exe.write_bytes(b"")
        model.write_bytes(b"")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", exe)
        monkeypatch.setattr(llm, "DEFAULT_MODEL_PATH", model)
        return exe, model

    def test_gpu_command_and_popen_kwargs(self, fake_binaries):
        exe, _ = fake_binaries
        fake_process = MagicMock()
        with (
            patch.object(llm, "has_compatible_gpu", return_value=True),
            patch.object(llm, "_has_cuda_support", return_value=True),
            patch.object(llm, "_read_startup_stderr", return_value=""),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN, return_value=fake_process) as mock_popen,
        ):
            result = llm.start_server(
                model_path="model.gguf", port="1234", host="0.0.0.0", temp="0.5"
            )

        assert result is fake_process
        args, kwargs = mock_popen.call_args
        assert args[0] == _base_cmd(exe) + [
            "-ngl",
            "999",
            "--flash-attn",
            "on",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "-b",
            "4096",
            "-ub",
            "1024",
            "-np",
            str(llm.MAX_PARALLEL_REQUESTS),
        ]
        assert kwargs == {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "text": True,
            "creationflags": llm.SERVER_CREATIONFLAGS,
        }

    def test_cpu_command(self, fake_binaries):
        exe, _ = fake_binaries
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm.os, "cpu_count", return_value=8),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(
                model_path="model.gguf", port="1234", host="0.0.0.0", temp="0.5"
            )

        assert mock_popen.call_args.args[0] == _base_cmd(exe) + [
            "-ngl",
            "0",
            "-t",
            "4",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "-b",
            "2048",
            "-ub",
            "512",
            "-np",
            str(llm.CPU_PARALLEL_SLOTS),
            "--flash-attn",
            "on",
        ]

    @pytest.mark.parametrize(
        "cpu_count, expected_threads",
        [(16, "8"), (8, "4"), (2, "1"), (1, "1"), (None, "4")],
    )
    def test_cpu_thread_count_is_half_the_cores_with_a_floor_of_one(
        self, cpu_count, expected_threads
    ):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm.os, "cpu_count", return_value=cpu_count),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(model_path="model.gguf")

        cmd = mock_popen.call_args.args[0]
        assert cmd[cmd.index("-t") + 1] == expected_threads

    def test_default_port_host_and_temp(self):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(model_path="model.gguf")

        cmd = mock_popen.call_args.args[0]
        assert cmd[cmd.index("--port") + 1] == llm.SERVER_PORT
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert cmd[cmd.index("--temp") + 1] == "0.2"

    def test_uses_bounded_context_size_from_model(self):
        """start_server caps native context at DEFAULT_MAX_CTX to prevent VRAM OOM."""
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(
                llm, "_get_native_context_size", return_value=131072
            ) as mock_ctx,
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(model_path="model.gguf")

        mock_ctx.assert_called_once_with("model.gguf")
        cmd = mock_popen.call_args.args[0]
        assert cmd[cmd.index("-c") + 1] == str(llm.DEFAULT_MAX_CTX)

    def test_uses_native_context_when_smaller_than_cap(self):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=4096),
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(model_path="model.gguf")

        cmd = mock_popen.call_args.args[0]
        assert cmd[cmd.index("-c") + 1] == "4096"

    def test_respects_max_ctx_env_override(self, monkeypatch):
        monkeypatch.setenv("CLI_SUMMARISER_MAX_CTX", "16384")
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(model_path="model.gguf")

        cmd = mock_popen.call_args.args[0]
        assert cmd[cmd.index("-c") + 1] == "16384"

    def test_raises_when_server_binary_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", tmp_path / "missing.exe")
        with pytest.raises(llm.LlmError, match="missing.exe not found at"):
            llm.start_server(model_path="model.gguf")

    def test_raises_when_default_model_missing(self, monkeypatch, tmp_path):
        missing_model = tmp_path / "missing.gguf"
        with pytest.raises(llm.LlmError, match="Model not found at"):
            llm.start_server(model_path=missing_model)

    def test_accepts_custom_model_when_default_model_is_missing(
        self, monkeypatch, tmp_path
    ):
        custom_model = tmp_path / "custom.gguf"
        custom_model.write_bytes(b"")
        monkeypatch.setattr(llm, "DEFAULT_MODEL_PATH", tmp_path / "missing.gguf")
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=4096),
            patch(POPEN) as mock_popen,
        ):
            llm.start_server(model_path=custom_model)

        cmd = mock_popen.call_args.args[0]
        assert cmd[cmd.index("-m") + 1] == str(custom_model)

    def test_popen_not_called_when_preconditions_fail(self, monkeypatch, tmp_path):
        monkeypatch.setattr(llm, "LLAMA_SERVER_EXE", tmp_path / "missing.exe")
        with patch(POPEN) as mock_popen, pytest.raises(llm.LlmError):
            llm.start_server(model_path="model.gguf")
        mock_popen.assert_not_called()

    def test_raises_llm_error_on_timeout_expired(self, fake_binaries):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(
                POPEN,
                side_effect=subprocess.TimeoutExpired(cmd=["llama"], timeout=300),
            ),
            pytest.raises(llm.LlmError, match="timed out after 300s"),
        ):
            llm.start_server(model_path="model.gguf")

    def test_timeout_message_uses_the_timeout_argument(self, fake_binaries):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(
                POPEN,
                side_effect=subprocess.TimeoutExpired(cmd=["llama"], timeout=5),
            ),
            pytest.raises(llm.LlmError, match="timed out after 5s"),
        ):
            llm.start_server(model_path="model.gguf", timeout=5)

    def test_raises_llm_error_when_popen_fails_with_oserror(self, fake_binaries):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN, side_effect=OSError("exec format error")),
            pytest.raises(llm.LlmError, match="Failed to execute llama serve"),
        ):
            llm.start_server(model_path="model.gguf")

    # -- GPU offload warning tests --

    def test_gpu_warns_when_no_cuda_dll(self, fake_binaries, capsys):
        fake_process = MagicMock()
        with (
            patch.object(llm, "has_compatible_gpu", return_value=True),
            patch.object(llm, "_has_cuda_support", return_value=False),
            patch.object(llm, "_read_startup_stderr", return_value=""),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN, return_value=fake_process),
        ):
            llm.start_server(model_path="model.gguf")

        err = capsys.readouterr().err
        assert "CUDA support" in err
        assert "-ngl 999" in err

    def test_gpu_no_warning_when_cuda_supported(self, fake_binaries, capsys):
        fake_process = MagicMock()
        with (
            patch.object(llm, "has_compatible_gpu", return_value=True),
            patch.object(llm, "_has_cuda_support", return_value=True),
            patch.object(llm, "_read_startup_stderr", return_value=""),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN, return_value=fake_process),
        ):
            llm.start_server(model_path="model.gguf")

        err = capsys.readouterr().err
        assert "WARNING" not in err

    def test_gpu_warns_when_server_reports_no_gpu_support(self, fake_binaries, capsys):
        fake_process = MagicMock()
        with (
            patch.object(llm, "has_compatible_gpu", return_value=True),
            patch.object(llm, "_has_cuda_support", return_value=True),
            patch.object(
                llm,
                "_read_startup_stderr",
                return_value="compiled without GPU support",
            ),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN, return_value=fake_process),
        ):
            llm.start_server(model_path="model.gguf")

        err = capsys.readouterr().err
        assert "compiled without GPU support" in err

    def test_gpu_no_warning_when_startup_output_is_clean(self, fake_binaries, capsys):
        fake_process = MagicMock()
        with (
            patch.object(llm, "has_compatible_gpu", return_value=True),
            patch.object(llm, "_has_cuda_support", return_value=True),
            patch.object(llm, "_read_startup_stderr", return_value="ok\n"),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN, return_value=fake_process),
        ):
            llm.start_server(model_path="model.gguf")

        err = capsys.readouterr().err
        assert "WARNING" not in err

    def test_no_warning_on_cpu_path(self, fake_binaries, capsys):
        with (
            patch.object(llm, "has_compatible_gpu", return_value=False),
            patch.object(llm.os, "cpu_count", return_value=8),
            patch.object(llm, "_get_native_context_size", return_value=131072),
            patch(POPEN),
        ):
            llm.start_server(model_path="model.gguf")

        err = capsys.readouterr().err
        assert "WARNING" not in err


# ---------------------------------------------------------------------------
# chunk_summarise()
# ---------------------------------------------------------------------------


class TestChunkSummarise:
    def test_success_returns_message_content(self):
        session = _session_returning("a tidy summary")

        result = llm.chunk_summarise("some chunk of text", session)

        assert result == "a tidy summary"
        assert session.post.call_args.args[0] == CHAT_URL

    def test_uses_custom_chat_url(self):
        session = _session_returning("summary")

        llm.chunk_summarise("chunk", session, chat_url="http://other:1234/chat")

        assert session.post.call_args.args[0] == "http://other:1234/chat"

    def test_sends_expected_payload(self):
        session = _session_returning("summary")

        llm.chunk_summarise("the chunk body", session)

        payload = session.post.call_args.kwargs["json"]
        system_msg, user_msg = payload["messages"]
        assert system_msg == {
            "role": "system",
            "content": llm.SYSTEM_ROLE_CONTENT_PROMPT,
        }
        assert user_msg["role"] == "user"
        assert user_msg["content"] == llm.CHUNK_PROMPT_TEMPLATE.format(
            chunk="the chunk body"
        )
        assert payload["temperature"] == 0.1
        assert payload["max_tokens"] == 200

    def test_chunk_containing_braces_is_not_treated_as_a_placeholder(self):
        session = _session_returning("summary")

        llm.chunk_summarise("def f(): return {x}", session)

        content = session.post.call_args.kwargs["json"]["messages"][1]["content"]
        assert "def f(): return {x}" in content

    def test_propagates_transport_errors(self):
        session = MagicMock()
        session.post.side_effect = ConnectionError("server unreachable")

        with pytest.raises(ConnectionError):
            llm.chunk_summarise("some chunk", session)

    def test_raises_key_error_on_malformed_response(self):
        session = MagicMock()
        session.post.return_value.json.return_value = {"unexpected": "shape"}

        with pytest.raises(KeyError):
            llm.chunk_summarise("some chunk", session)


# ---------------------------------------------------------------------------
# reduce_many_summaries()
# ---------------------------------------------------------------------------


class TestReduceManySummaries:
    def test_success_returns_merged_summary(self):
        session = _session_returning("merged summary")

        result = llm.reduce_many_summaries(["first", "second"], session)

        assert result == "merged summary"
        assert session.post.call_args.args[0] == CHAT_URL

    def test_numbers_and_joins_summaries_in_prompt(self):
        session = _session_returning("merged")

        llm.reduce_many_summaries(["first", "second", "third"], session)

        content = session.post.call_args.kwargs["json"]["messages"][1]["content"]
        expected_block = "SUMMARY 1:\nfirst\n\nSUMMARY 2:\nsecond\n\nSUMMARY 3:\nthird"
        assert content == llm.COMBINE_PROMPT_TEMPLATE.format(
            summaries_block=expected_block,
            target_words=max(50, int(llm.MIN_FINAL_REDUCE_TOKENS * 0.75)),
        )

    def test_single_summary(self):
        session = _session_returning("merged")

        llm.reduce_many_summaries(["only one"], session)

        content = session.post.call_args.kwargs["json"]["messages"][1]["content"]
        assert "SUMMARY 1:\nonly one" in content
        assert "SUMMARY 2" not in content

    def test_empty_list_still_posts_an_empty_block(self):
        session = _session_returning("nothing")

        result = llm.reduce_many_summaries([], session)

        assert result == "nothing"
        content = session.post.call_args.kwargs["json"]["messages"][1]["content"]
        assert content == llm.COMBINE_PROMPT_TEMPLATE.format(
            summaries_block="",
            target_words=max(50, int(llm.MIN_FINAL_REDUCE_TOKENS * 0.75)),
        )

    def test_sends_expected_payload_settings(self):
        session = _session_returning("merged")

        llm.reduce_many_summaries(["a"], session)

        payload = session.post.call_args.kwargs["json"]
        assert payload["messages"][0] == {
            "role": "system",
            "content": llm.SYSTEM_ROLE_CONTENT_PROMPT,
        }
        assert payload["temperature"] == 0.1
        assert payload["max_tokens"] == 313

    def test_scales_max_tokens_with_source_tokens_and_supports_override(self):
        session = _session_returning("merged")

        llm.reduce_many_summaries(["a"], session, source_tokens=48_000, is_final=True)
        large_max = session.post.call_args.kwargs["json"]["max_tokens"]

        llm.reduce_many_summaries(["a"], session, source_tokens=1_000, is_final=True)
        small_max = session.post.call_args.kwargs["json"]["max_tokens"]

        llm.reduce_many_summaries(["a"], session, max_tokens=777)
        explicit_max = session.post.call_args.kwargs["json"]["max_tokens"]

        assert large_max > small_max
        assert explicit_max == 777

    def test_uses_custom_chat_url(self):
        session = _session_returning("merged")

        llm.reduce_many_summaries(["a"], session, chat_url="http://other:1234/chat")

        assert session.post.call_args.args[0] == "http://other:1234/chat"

    def test_raises_key_error_on_malformed_response(self):
        session = MagicMock()
        session.post.return_value.json.return_value = {"error": "model not loaded"}

        with pytest.raises(KeyError):
            llm.reduce_many_summaries(["a"], session)

    def test_propagates_session_errors(self):
        session = MagicMock()
        session.post.side_effect = ConnectionError("could not connect")

        with pytest.raises(ConnectionError):
            llm.reduce_many_summaries(["a"], session)


class TestComputeReduceBudget:
    def test_final_budget_scales_sublinearly_with_source_tokens(self):
        small_target, small_max = llm._compute_reduce_budget(
            300, source_tokens=1_000, is_final=True
        )
        med_target, med_max = llm._compute_reduce_budget(
            1_200, source_tokens=11_500, is_final=True
        )
        large_target, large_max = llm._compute_reduce_budget(
            3_400, source_tokens=48_400, is_final=True
        )
        huge_target, huge_max = llm._compute_reduce_budget(
            8_000, source_tokens=1_000_000, is_final=True
        )

        assert small_target == llm.MIN_FINAL_REDUCE_TOKENS
        assert small_target < med_target < large_target < huge_target
        assert huge_target == llm.MAX_FINAL_REDUCE_TOKENS
        assert small_max > small_target
        assert med_max > med_target
        assert large_max > large_target
        assert huge_max > huge_target

    def test_intermediate_budget_compresses_input(self):
        target, max_tok = llm._compute_reduce_budget(1_200, is_final=False)
        assert target == 540
        assert max_tok == 675

    def test_clamps_to_context_window_headroom(self):
        target, max_tok = llm._compute_reduce_budget(
            1_400, source_tokens=50_000, is_final=True, context_tokens=2_048
        )
        assert max_tok == 136
        assert target == 136


# ---------------------------------------------------------------------------
# wait_for_server()
#
# Uses tiny real timeouts/intervals rather than patching time.
# ---------------------------------------------------------------------------


class TestWaitForServer:
    def test_returns_true_when_health_is_ok(self):
        with patch(URLOPEN, return_value=_health_response()) as mock_urlopen:
            assert llm.wait_for_server() is True
        mock_urlopen.assert_called_once_with(
            f"http://127.0.0.1:{llm.SERVER_PORT}/health"
        )

    def test_uses_custom_url(self):
        with patch(URLOPEN, return_value=_health_response()) as mock_urlopen:
            assert llm.wait_for_server(url="http://example:9/health") is True
        mock_urlopen.assert_called_once_with("http://example:9/health")

    def test_returns_false_when_status_never_becomes_ok(self):
        response = _health_response(body=b'{"status": "loading model"}')
        with patch(URLOPEN, return_value=response):
            assert llm.wait_for_server(timeout=0.05, interval=0.01) is False

    def test_returns_false_when_http_status_is_not_200(self):
        with patch(URLOPEN, return_value=_health_response(status=204)):
            assert llm.wait_for_server(timeout=0.05, interval=0.01) is False

    def test_retries_after_url_error_then_succeeds(self):
        with patch(
            URLOPEN,
            side_effect=[urllib.error.URLError("refused"), _health_response()],
        ) as mock_urlopen:
            assert llm.wait_for_server(timeout=5, interval=0.0) is True
        assert mock_urlopen.call_count == 2

    def test_retries_after_timeout_error_then_succeeds(self):
        with patch(
            URLOPEN, side_effect=[TimeoutError("slow"), _health_response()]
        ) as mock_urlopen:
            assert llm.wait_for_server(timeout=5, interval=0.0) is True
        assert mock_urlopen.call_count == 2

    def test_returns_false_when_server_never_comes_up(self):
        with patch(URLOPEN, side_effect=urllib.error.URLError("refused")):
            assert llm.wait_for_server(timeout=0.05, interval=0.01) is False

    def test_zero_timeout_returns_false_without_polling(self):
        with patch(URLOPEN) as mock_urlopen:
            assert llm.wait_for_server(timeout=0) is False
        mock_urlopen.assert_not_called()

    def test_invalid_json_body_propagates(self):
        with (
            patch(URLOPEN, return_value=_health_response(body=b"not json")),
            pytest.raises(json.JSONDecodeError),
        ):
            llm.wait_for_server(timeout=1, interval=0.0)


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


class TestMain:
    @pytest.fixture
    def process(self, monkeypatch):
        fake_process = MagicMock()
        monkeypatch.setattr(llm, "start_server", lambda: fake_process)
        monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
        return fake_process

    def test_exits_loop_and_cleans_up_when_process_dies(
        self, process, monkeypatch, capsys
    ):
        monkeypatch.setattr(llm, "wait_for_server", lambda: True)
        process.poll.side_effect = [None, 3]

        llm.main()

        out = capsys.readouterr().out
        assert "Server is up and running!" in out
        assert "terminated unexpectedly with code 3" in out
        assert process.poll.call_count == 2
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=5)

    def test_shuts_down_on_keyboard_interrupt(self, process, monkeypatch):
        monkeypatch.setattr(llm, "wait_for_server", lambda: True)

        def fake_sleep(seconds):
            raise KeyboardInterrupt

        monkeypatch.setattr(llm.time, "sleep", fake_sleep)

        llm.main()  # should not raise

        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=5)

    def test_raises_and_cleans_up_when_server_never_becomes_ready(
        self, process, monkeypatch
    ):
        monkeypatch.setattr(llm, "wait_for_server", lambda: False)

        with pytest.raises(llm.LlmError, match="failed to become ready"):
            llm.main()

        process.poll.assert_not_called()
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=5)

    def test_cleans_up_when_loop_raises_unexpected_error(self, process, monkeypatch):
        monkeypatch.setattr(llm, "wait_for_server", lambda: True)

        def fake_sleep(seconds):
            raise RuntimeError("something else went wrong")

        monkeypatch.setattr(llm.time, "sleep", fake_sleep)

        with pytest.raises(RuntimeError, match="something else"):
            llm.main()

        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=5)

    def test_start_server_failure_propagates_before_waiting(self, monkeypatch):
        def boom():
            raise llm.LlmError("binary missing")

        monkeypatch.setattr(llm, "start_server", boom)
        mock_wait = MagicMock()
        monkeypatch.setattr(llm, "wait_for_server", mock_wait)

        with pytest.raises(llm.LlmError, match="binary missing"):
            llm.main()

        mock_wait.assert_not_called()


# ---------------------------------------------------------------------------
# _get_native_context_size()
# ---------------------------------------------------------------------------


class TestGetNativeContextSize:
    def test_loads_the_model_and_returns_the_native_context_length(self, monkeypatch):
        fake_llm = MagicMock()
        fake_llm.metadata = {"llama.context_length": 131072}
        fake_llama_cpp = types.ModuleType("llama_cpp")
        fake_llama_cpp.Llama = MagicMock(return_value=fake_llm)
        monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)
        # Isolate this unit from llama_cpp's fd redirection.
        monkeypatch.setattr(llm, "quiet_llama_cpp", lambda: contextlib.nullcontext())

        result = llm._get_native_context_size(Path("model.gguf"))

        assert result == 131072
        fake_llama_cpp.Llama.assert_called_once_with(
            model_path="model.gguf", vocab_only=True, verbose=False
        )


# ---------------------------------------------------------------------------
# _read_startup_stderr()
# ---------------------------------------------------------------------------


class TestReadStartupStderr:
    def test_reads_the_startup_lines_from_the_pipe(self):
        class FakeStderr:
            def __iter__(self):
                return iter(["line 1\n", "line 2\n"])

        process = MagicMock()
        process.stderr = FakeStderr()

        assert llm._read_startup_stderr(process, timeout=1.0) == "line 1\nline 2\n"

    def test_a_stderr_pipe_that_raises_is_swallowed(self):
        class BrokenStderr:
            def __iter__(self):
                raise ValueError("pipe closed")

        process = MagicMock()
        process.stderr = BrokenStderr()

        assert llm._read_startup_stderr(process, timeout=0.1) == ""
