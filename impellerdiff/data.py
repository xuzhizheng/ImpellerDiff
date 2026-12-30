"""Obtain and verify the mixing-ann database without modifying the reference split."""

import shutil
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from .paths import RAW, SPLITS, get, require, sha

REVISION = "46df52f0fbbfcf30b86935d6f3454454c93ba232"
URL = f"https://raw.githubusercontent.com/chaos-polymtl/mixing-ann/{REVISION}/ai/{RAW.name}"
IMPORT_COMMAND = f"python reproduce.py fetch-data --source /path/to/{RAW.name}"


def check_data(path=None):
    path = RAW if path is None else path
    require(path.is_file(), "Missing mixer database. Run 'python reproduce.py fetch-data' first.")
    require(
        sha(path) == get(SPLITS / "manifest.json")["raw_sha256"],
        f"Unexpected SHA-256 for {path.name}. Preserve the original line endings and import "
        f"the pinned revision with '{IMPORT_COMMAND}'.",
    )


def _download(candidate):
    with candidate.open("wb") as stream:
        try:
            with urlopen(URL, timeout=60) as response:
                shutil.copyfileobj(response, stream)
        except (OSError, HTTPException) as err:
            raise ValueError(
                f"Database download failed ({err}). For offline use, run '{IMPORT_COMMAND}'."
            ) from err


def _cache_digest():
    require(
        not RAW.is_symlink() and (not RAW.exists() or RAW.is_file()),
        f"Expected a regular file at {RAW}",
    )
    return sha(RAW) if RAW.is_file() else None


def _backup(digest):
    # Create a unique sibling without reusing an existing backup name.
    with (
        RAW.open("rb") as old,
        tempfile.NamedTemporaryFile(
            dir=RAW.parent, prefix=f"{RAW.name}.", suffix=".bak", delete=False
        ) as backup,
    ):
        shutil.copyfileobj(old, backup)
    require(sha(Path(backup.name)) == digest, "Backup verification failed. Database left in place.")
    print(f"Saved the previous database to {backup.name}")


def fetch(source=None):
    """Reuse a verified cache. Only a verified local import may repair an invalid cache."""
    digest = _cache_digest()
    if digest != get(SPLITS / "manifest.json")["raw_sha256"]:
        require(
            digest is None or source is not None,
            f"Unexpected SHA-256 for {RAW.name}. To back it up and repair it, "
            f"run '{IMPORT_COMMAND}'.",
        )
        RAW.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=RAW.parent) as folder:
            candidate = Path(folder) / RAW.name
            if source is not None:
                shutil.copyfile(source, candidate)
            else:
                _download(candidate)
            check_data(candidate)
            if digest is not None:
                _backup(digest)
            require(
                _cache_digest() == digest,
                f"{RAW.name} changed during import. No replacement made.",
            )
            candidate.replace(RAW)
    print(f"Verified {RAW.name} ({RAW.stat().st_size:,} bytes)")
