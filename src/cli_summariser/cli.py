from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import questionary
import requests
from rich.progress import Progress, TextColumn, TimeElapsedColumn

from cli_summariser.chunking import ChunkingError
from cli_summariser.extract_text import TextExtractError

from .llm import LlmError, start_server, wait_for_server
from .summariser import SummarisationError, summarise

# How many times a prompt may fail on terminal errors before giving up.
MAX_PROMPT_ATTEMPTS = 3


class TerminalError(RuntimeError):
    """Raised when the terminal keeps refusing input."""


def _prompt(ask: Callable[..., Any], *args: Any) -> Any:
    """Run an interactive prompt, tolerating a few terminal errors.

    prompt_toolkit raises EOFError/SystemExit/OSError when the terminal is left
    in a bad state. Retrying forever would spin this loop printing errors, so
    give up after MAX_PROMPT_ATTEMPTS and let the caller exit.
    """
    for _ in range(MAX_PROMPT_ATTEMPTS):
        try:
            return ask(*args)
        except (EOFError, SystemExit, OSError) as e:
            click.echo(f"Terminal error: {type(e).__name__}: {e}", err=True)

    raise TerminalError(
        f"Terminal failed to accept input {MAX_PROMPT_ATTEMPTS} times in a row"
    )


class InteractiveCLI:
    @staticmethod
    def menu_choices() -> str:
        return questionary.select(
            "What would you like to do?",
            choices=["Start a new summary", "View an old summary", "Exit"],
        ).ask(patch_stdout=True)

    @staticmethod
    def prompt_source() -> str:
        auto_detect = questionary.confirm(
            "Would you like to use autodetect source?", default=True
        ).ask(patch_stdout=True)

        if auto_detect:
            return "Autodetect"

        return questionary.select("Select Source", choices=["URL", "File", "Text"]).ask(
            patch_stdout=True
        )

    @staticmethod
    def prompt_auto_url_text_input(source: str) -> str:
        return questionary.text(f"Input {source} source").ask(patch_stdout=True)

    @staticmethod
    def prompt_file_source() -> str:
        return questionary.path(
            "Enter file path",
            only_directories=False,
            validate=lambda path: Path(path).is_file() or "File does not exist",
        ).ask(patch_stdout=True)


# Automatically runs interactive cli without explicit flag usage
@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    if ctx.invoked_subcommand is None:
        ctx.invoke(interactive)


@cli.command()
def interactive():
    process = None
    try:
        process = start_server()
        if not wait_for_server():
            raise LlmError("Server failed to become ready within the timeout period.")

        click.echo("Server is up and running!", err=False)
        with requests.Session() as session:
            while True:
                menu_choice = _prompt(InteractiveCLI.menu_choices)

                if menu_choice is None:
                    # Optionally confirm, or just re-show the menu
                    if questionary.confirm("Exit?", default=False).ask():
                        break
                    continue

                if menu_choice == "Start a new summary":
                    source_choice = _prompt(InteractiveCLI.prompt_source)

                    if not source_choice:
                        click.echo("Goodbye!", err=False)
                        break

                    if source_choice == "File":
                        source = _prompt(InteractiveCLI.prompt_file_source)
                    else:
                        source = _prompt(
                            InteractiveCLI.prompt_auto_url_text_input, source_choice
                        )

                    if not source:
                        click.echo("Goodbye!", err=False)
                        break

                    try:
                        with Progress(
                            TextColumn("[progress.description]{task.description}"),
                            TimeElapsedColumn(),
                            transient=False,
                            redirect_stdout=False,
                            redirect_stderr=False,
                        ) as progress:
                            progress.add_task("Total summarisation time", total=None)
                            result = summarise(input=source, session=session)
                    except RuntimeError as e:
                        click.echo(f"Error: {e}", err=False)
                        continue

                    # A dataclass instance is always truthy, so this has to
                    # test the summary itself: the LLM can legitimately return
                    # an empty string.
                    if not result.summary:
                        click.echo("Error: No summary was generated", err=False)
                        continue

                    click.echo(result.summary, err=False)
                    click.echo("Prepare your materials to be summarised!", err=False)
                elif menu_choice == "View an old summary":
                    click.echo("Feature not implemented yet.", err=False)
                    continue
                elif menu_choice == "Exit":
                    click.echo("Goodbye!", err=False)
                    break
    except (
        SummarisationError,
        LlmError,
        TextExtractError,
        ChunkingError,
        TerminalError,
    ) as e:
        click.echo(f"Error: {e}", err=False)
    except KeyboardInterrupt:
        click.echo("Goodbye!", err=False)
    finally:
        # Clean up when exiting
        if process is not None:
            process.terminate()  # Graceful shutdown
            process.wait(timeout=5)  # Wait up to 5 seconds


if __name__ == "__main__":
    cli()
