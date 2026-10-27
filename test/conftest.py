import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
# Add venv site-packages to ensure dependencies are found
venv_site_packages = (
    Path(__file__).parent.parent / "myenv" / "lib" / "python3.12" / "site-packages"
)
sys.path.insert(0, str(venv_site_packages))


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    """Point every test at a throwaway database.

    ``Database`` defaults to ``<project root>/summaries.db``, so without this
    any test that drives the CLI's summarise flow writes into the developer's
    real database and can then read back rows left by an earlier run. Tests
    that need a specific path override this with their own ``setenv``.
    """
    monkeypatch.setenv("CLI_SUMMARISER_DB_PATH", str(tmp_path / "test.db"))
