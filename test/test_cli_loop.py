import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Patch Progress before importing cli so we don't need a real terminal
import cli_summariser.cli as cli_mod


def test_loop_continues_after_summary_then_exits_on_exit():
    """Loop should continue showing the menu after a summary,
    and only break on 'Exit' or KeyboardInterrupt."""
    fake_process = MagicMock()
    fake_process.poll.return_value = None

    menu_seq = ["Start a new summary", "Exit"]

    with (
        patch.object(cli_mod, "start_server", return_value=fake_process),
        patch.object(cli_mod, "wait_for_server", return_value=True),
        patch.object(cli_mod.InteractiveCLI, "menu_choices", side_effect=menu_seq),
        patch.object(cli_mod.InteractiveCLI, "prompt_source", return_value="Text"),
        patch.object(
            cli_mod.InteractiveCLI,
            "prompt_auto_url_text_input",
            return_value="test input",
        ),
        patch.object(cli_mod, "summarise", return_value="test summary"),
        patch.object(cli_mod, "Progress") as mock_progress_cls,
        patch("builtins.print"),
    ):
        mock_progress = MagicMock()
        mock_progress_cls.return_value.__enter__.return_value = mock_progress

        cli_mod.interactive.callback()

        # summarise should have been called exactly once (loop continued after it)
        cli_mod.summarise.assert_called_once()
        # menu_choices should have been called twice: once for "Start", once for "Exit"
        cli_mod.InteractiveCLI.menu_choices.assert_has_calls(
            [call(), call()], any_order=False
        )
        # Server should have been terminated in finally
        fake_process.terminate.assert_called_once()
        fake_process.wait.assert_called_once_with(timeout=5)


def test_chunking_import_does_not_replace_stderr():
    """chunking.py used to swap sys.stderr for a StringIO at import time and
    never restore it, which silently swallowed every traceback the process
    printed (including the one that explains a crashed CLI)."""
    src = Path(__file__).parent.parent / "src"
    code = (
        "import sys\n"
        "before = sys.stderr\n"
        "import cli_summariser.chunking\n"
        "print(sys.stderr is before)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(src),
        env={**os.environ, "PYTHONPATH": str(src)},
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.strip() == "True"
    ), f"importing chunking replaced sys.stderr; stderr={result.stderr!r}"


def test_llama_cpp_model_load_does_not_touch_std_fds():
    """llama_cpp's suppress_stdout_stderr dup2's fds 1 and 2 around a model load.
    On Windows that replaces and closes the STD_OUTPUT_HANDLE that click (at
    import) and prompt_toolkit (first prompt) cached, so every later console
    write dies with "Windows error: 6" and the interactive loop exits."""
    import llama_cpp._utils

    from cli_summariser.llm import quiet_llama_cpp

    with (
        quiet_llama_cpp(),
        patch("os.dup2") as dup2,
        llama_cpp._utils.suppress_stdout_stderr(disable=False),
    ):
        pass

    dup2.assert_not_called()
