import click
import questionary
from pathlib import Path

from .summariser import summarise, SummarizationError
from .llm import start_server, wait_for_server, LlmError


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
    try:
        while True:
            menu_choice = InteractiveCLI.menu_choices()

            if menu_choice == "Start a new summary":
                source_choice = InteractiveCLI.prompt_source()

                if source_choice == "File":
                    source = InteractiveCLI.prompt_file_source()
                elif source_choice == "URL":
                    source = InteractiveCLI.prompt_auto_url_text_input(source_choice)

                click.echo("Prepare your materials to be summarised!", err=False)
            else:
                click.echo("Goodbye!", err=False)

                break
    except KeyboardInterrupt:
        click.echo("Goodbye!", err=False)


if __name__ == "__main__":
    cli()
