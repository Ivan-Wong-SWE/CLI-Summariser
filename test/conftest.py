import os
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


def pytest_addoption(parser):
    parser.addoption(
        "--run-e2e",
        action="store_true",
        default=False,
        help="run end-to-end tests that need a real llama-server and model",
    )
    parser.addoption(
        "--run-perf",
        action="store_true",
        default=False,
        help="run opt-in wall-clock performance timings",
    )


def pytest_collection_modifyitems(config, items):
    run_e2e = (
        config.getoption("--run-e2e") or os.environ.get("CLI_SUMMARISER_E2E") == "1"
    )
    run_perf = (
        config.getoption("--run-perf") or os.environ.get("CLI_SUMMARISER_PERF") == "1"
    )
    for item in items:
        # get_closest_marker, not `"e2e" in item.keywords`: pytest also puts the
        # names of parent directories in item.keywords, so a keyword check would
        # skip the always-run tests sitting in test/e2e/ too.
        if item.get_closest_marker("e2e") is not None and not run_e2e:
            item.add_marker(
                pytest.mark.skip(reason="needs --run-e2e or CLI_SUMMARISER_E2E=1")
            )
        if item.get_closest_marker("perf") is not None and not run_perf:
            item.add_marker(
                pytest.mark.skip(reason="needs --run-perf or CLI_SUMMARISER_PERF=1")
            )
