"""The installed console script is the outermost layer; check it really runs.

Deliberately not marked ``e2e``: it needs no server or model, so it runs in
every suite.
"""

import os
import subprocess
import sys
from pathlib import Path


def test_the_declared_entry_point_prints_help():
    result = subprocess.run(
        [sys.executable, "-c", "from cli_summariser import main; main()", "--help"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).parent.parent.parent / "src"),
        },
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout
