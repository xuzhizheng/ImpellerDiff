"""Obtain and verify the mixing-ann database without modifying the reference split."""

import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .paths import RAW, SPLITS, get, require, sha

REVISION = "46df52f0fbbfcf30b86935d6f3454454c93ba232"
URL = f"https://raw.githubusercontent.com/chaos-polymtl/mixing-ann/{REVISION}/ai/{RAW.name}"


def check_data(path=RAW):
    require(path.is_file(), "Missing mixer database. Run 'python reproduce.py fetch-data' first.")
    require(
        sha(path) == get(SPLITS / "manifest.json")["raw_sha256"],
        f"Unexpected SHA-256 for {path.name}. Use the specified mixing-ann revision and preserve line endings.",
    )


def fetch(source=None):
    """Copy a local file or download the pinned database. Validate before publishing it locally."""
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=RAW.parent) as folder:
            candidate = Path(folder) / RAW.name
            if source is not None:
                shutil.copyfile(source, candidate)
            else:
                with urlopen(URL, timeout=60) as response, candidate.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            check_data(candidate)
            candidate.replace(RAW)
    check_data()
    print(f"Verified {RAW.name} ({RAW.stat().st_size:,} bytes)")
