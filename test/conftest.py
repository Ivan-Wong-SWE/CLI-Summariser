import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
# Add venv site-packages to ensure dependencies are found
venv_site_packages = (
    Path(__file__).parent.parent / "myenv" / "lib" / "python3.12" / "site-packages"
)
sys.path.insert(0, str(venv_site_packages))
