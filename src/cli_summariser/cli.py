import click
import questionary


class InteractiveCLI:
    @staticmethod
    def prompt_source() -> str:
        return questionary.select(
            "What source would you like to use?",
            choices=["Autodetect", "URL", "File", "Text"],
        ).ask()


# Automatically runs interactive cli without explicit flag usage
@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    if ctx.invoked_subcommand is None:
        ctx.invoke(interactive)


@cli.command()
def interactive():
    """Launch full interactive mode with menu navigation."""
    while True:
        menu_choice = questionary.select(
            "What would you like to do?",
            choices=["Start a new summary", "View an old summary", "Exit"],
        ).ask()

        if menu_choice == "Start a new summary":
            click.echo("Prepare your materials to be summarised!", err=False)
        else:
            click.echo("Goodbye!", err=False)
            break


if __name__ == "__main__":
    cli()
