import sys
from pathlib import Path

# Appended, not inserted: an installed copy of the package is tested in preference to the source tree.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
