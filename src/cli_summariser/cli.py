from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import questionary
import requests
from rich.progress import Progress, TextColumn, TimeElapsedColumn

from cli_summariser.chunking import ChunkingError
from cli_summariser.extract_text import TextExtractError

from .llm import DEFAULT_MODEL_PATH, LlmError, start_server, wait_for_server
from .query import QueryError, ask
from .store import Database, DatabaseError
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
            choices=[
                "Start a new summary",
                "View an old summary",
                "Ask a question",
                "Exit",
            ],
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

    @staticmethod
    def select_summary(rows: list[dict]) -> str:
        """Pick one stored summary; returns its id as a string, or '' if Esc."""
        choices = [
            {
                "name": f"{row['id']}. {row['source_ref'][:60]} - {row['summary'][:60]}",
                "value": str(row["id"]),
            }
            for row in rows
        ]
        return (
            questionary.select("Which summary?", choices=choices).ask(patch_stdout=True)
            or ""
        )

    @staticmethod
    def prompt_question() -> str:
        return questionary.text("Your question").ask(patch_stdout=True) or ""

    @staticmethod
    def prompt_after_answer() -> str:
        """What to do once an answer has been shown.

        Returns "" when the prompt is cancelled, which the caller treats the
        same as "Back to menu" - cancelling should never look like an error.
        """
        return (
            questionary.select(
                "What would you like to do?",
                choices=["Ask another question", "Back to menu", "Exit"],
            ).ask(patch_stdout=True)
            or ""
        )


def _pick_summary(db: Database) -> dict | None:
    """List the stored summaries and let the user choose one.

    Returns the chosen row, or None when there is nothing stored, the user
    cancels, or the database cannot be read. Every failure is reported and
    treated as "nothing available" so that a broken database ends the current
    action rather than the whole session.
    """
    try:
        rows = db.recent_summaries()
    except DatabaseError as e:
        click.echo(f"Error: {e}", err=False)
        return None

    if not rows:
        click.echo("No summaries stored yet.", err=False)
        return None

    chosen = _prompt(InteractiveCLI.select_summary, rows)
    if not chosen:
        return None

    try:
        return db.get_summary(int(chosen))
    except (DatabaseError, ValueError) as e:
        click.echo(f"Error: {e}", err=False)
        return None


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
        db = Database()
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

                    # Persisting is best-effort: a broken database must not
                    # cost the user the summary they just waited for.
                    try:
                        db.save_summary(
                            source_text=result.source,
                            source_type=source_choice.lower(),
                            source_ref=source[:200],
                            summary=result.summary,
                            model=DEFAULT_MODEL_PATH.name,
                            chunks=result.chunks,
                        )
                    except DatabaseError as e:
                        click.echo(f"Warning: could not store summary: {e}", err=True)

                    click.echo(result.summary, err=False)
                    click.echo("Prepare your materials to be summarised!", err=False)
                elif menu_choice == "View an old summary":
                    row = _pick_summary(db)
                    if row is None:
                        continue

                    click.echo(row["summary"], err=False)
                elif menu_choice == "Ask a question":
                    row = _pick_summary(db)
                    if row is None:
                        continue

                    # One summary, many questions. The picker is shown once;
                    # the loop ends when the user leaves it or cancels the
                    # question prompt.
                    while True:
                        question = _prompt(InteractiveCLI.prompt_question)
                        if not question:
                            break

                        try:
                            answer = ask(
                                summary_id=row["id"],
                                question=question,
                                db=db,
                                session=session,
                            )
                        except QueryError as e:
                            click.echo(f"Error: {e}", err=False)
                        else:
                            click.echo(answer, err=False)

                        after = _prompt(InteractiveCLI.prompt_after_answer)
                        if after == "Exit":
                            click.echo("Goodbye!", err=False)
                            return
                        if after != "Ask another question":
                            break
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


if __name__ == "__main__":  # pragma: no cover
    cli()
