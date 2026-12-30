"""Offline tests for fetching and repairing the mixer database."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from impellerdiff import data


class TestData(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = root / "raw" / data.RAW.name
        self.source = root / "source.txt"
        self.source.write_bytes(b"verified\r\n")
        (root / "manifest.json").write_text(
            json.dumps({"raw_sha256": data.sha(self.source)}), encoding="utf-8"
        )
        self.enterContext(patch.multiple(data, RAW=self.raw, SPLITS=root))
        self.download = self.enterContext(patch.object(data, "urlopen"))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_download_and_reuse(self):
        self.download.return_value = io.BytesIO(self.source.read_bytes())
        data.fetch()
        data.fetch()
        data.check_data()
        self.download.assert_called_once_with(data.URL, timeout=60)
        self.assertEqual(self.raw.read_bytes(), self.source.read_bytes())

    def test_download_errors_allow_offline_import(self):
        for error in (URLError("offline"), TimeoutError(), IncompleteRead(b"partial")):
            with self.subTest(error=error):
                self.download.side_effect = error
                with self.assertRaisesRegex(ValueError, "fetch-data --source"):
                    data.fetch()
                self.assertEqual(list(self.raw.parent.iterdir()), [])
        data.fetch(self.source)
        data.check_data()

    def test_invalid_download_is_not_installed(self):
        self.download.return_value = io.BytesIO(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            data.fetch()
        self.assertEqual(list(self.raw.parent.iterdir()), [])

    def test_invalid_cache_requires_a_verified_local_copy(self):
        self.raw.parent.mkdir()
        self.raw.write_bytes(b"original")
        self.source.write_bytes(b"verified\n")
        for source in (None, self.source):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "fetch-data --source"):
                    data.fetch(source)
                self.assertEqual(list(self.raw.parent.iterdir()), [self.raw])
                self.assertEqual(self.raw.read_bytes(), b"original")
        self.download.assert_not_called()

    def test_repeated_repairs_keep_distinct_backups(self):
        self.raw.parent.mkdir()
        private = self.raw.with_suffix(".txt.bak")
        private.write_bytes(b"keep")
        for old in (b"first", b"second"):
            self.raw.write_bytes(old)
            data.fetch(self.source)
            data.check_data()
        self.assertEqual(private.read_bytes(), b"keep")
        backups = list(self.raw.parent.glob(f"{self.raw.name}.*.bak"))
        self.assertCountEqual([p.read_bytes() for p in backups], [b"first", b"second"])
        for backup in backups:
            self.assertIn(backup.name, self.output.getvalue())
        self.download.assert_not_called()

    def test_file_created_during_download_is_preserved(self):
        def concurrent_download(*args, **kwargs):
            self.raw.write_bytes(b"local file")
            return io.BytesIO(self.source.read_bytes())

        self.download.side_effect = concurrent_download
        with self.assertRaisesRegex(ValueError, "changed during import"):
            data.fetch()
        self.assertEqual(self.raw.read_bytes(), b"local file")
