__version__ = "0.1.0"


# Function referred to in pyproject.toml, "cli-summariser" is the input required to start the application
def main() -> None:
    from .cli import cli

    cli()
