"""Repository locations used across the package."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"            # small, version-controlled input files
CACHE_DIR = DATA_DIR / "cache"           # downloaded files (git-ignored)
RESULTS_DIR = REPO_ROOT / "results"      # benchmark outputs (git-ignored)
