from pathlib import Path

import click
import questionary
import requests
from rich.progress import Progress, TextColumn, TimeElapsedColumn

from cli_summariser.chunking import ChunkingError
from cli_summariser.extract_text import TextExtractError

from .llm import LlmError, start_server, wait_for_server
from .summariser import SummarisationError, summarise


class InteractiveCLI:
    @staticmethod
    def menu_choices() -> str:
        return questionary.select(
            "What would you like to do?",
            choices=["Start a new summary", "View an old summary", "Exit"],
        ).ask()

    @staticmethod
    def prompt_source() -> str:
        auto_detect = questionary.confirm(
            "Would you like to use autodetect source?", default=True
        ).ask()

        if auto_detect:
            return "Autodetect"

        return questionary.select(
            "Select Source", choices=["URL", "File", "Text"]
        ).ask()

    @staticmethod
    def prompt_auto_url_text_input(source: str) -> str:
        return questionary.text(f"Input {source} source").ask()

    @staticmethod
    def prompt_file_source() -> str:
        return questionary.path(
            "Enter file path",
            only_directories=False,
            validate=lambda path: Path(path).is_file() or "File does not exist",
        ).ask()


# Automatically runs interactive cli without explicit flag usage
@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    if ctx.invoked_subcommand is None:
        ctx.invoke(interactive)


@cli.command()
def interactive():
    process = start_server()
    try:
        if not wait_for_server():
            raise LlmError("Server failed to become ready within the timeout period.")

        print("Server is up and running!")
        with requests.Session() as session:
            while True:
                menu_choice = InteractiveCLI.menu_choices()

                if menu_choice == "Start a new summary":
                    source_choice = InteractiveCLI.prompt_source()

                    if source_choice == "File":
                        source = InteractiveCLI.prompt_file_source()
                    else:
                        source = InteractiveCLI.prompt_auto_url_text_input(
                            source_choice
                        )

                    try:
                        with Progress(
                            TextColumn("[progress.description]{task.description}"),
                            TimeElapsedColumn(),
                            transient=False,
                        ) as progress:
                            progress.add_task("Total summarisation time", total=None)
                            summary = summarise(input=source, session=session)
                    except Exception as e:
                        print(f"[DEBUG] summarise raised: {type(e).__name__}: {e}")
                        print(
                            f"[DEBUG] llama-server process still alive? poll()={process.poll()}"
                        )
                        raise
                    if not summary:
                        raise SummarisationError("No summary was generated")

                    click.echo(summary, err=False)

                    click.echo("Prepare your materials to be summarised!", err=False)
                else:
                    click.echo("Goodbye!", err=False)

                    break
    except (SummarisationError, LlmError, TextExtractError, ChunkingError) as e:
        click.echo(f"Error: {e}", err=True)
    except KeyboardInterrupt:
        click.echo("Goodbye!", err=False)
    finally:
        # Clean up when exiting
        process.terminate()  # Graceful shutdown
        process.wait(timeout=5)  # Wait up to 5 seconds


if __name__ == "__main__":
    cli()
