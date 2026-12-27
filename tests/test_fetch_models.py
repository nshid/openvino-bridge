"""Security and offline behavior of the packaged model fetcher."""

import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile
import shutil
import ssl
import urllib.error


SOURCE = Path(__file__).resolve().parents[1] / "audacity4-native/fetch_models.py"
SPEC = importlib.util.spec_from_file_location("fetch_models", SOURCE)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


class FetchModelsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def archive(self, name, content):
        path = self.root / "model.zip"
        with zipfile.ZipFile(path, "w") as bundle:
            bundle.writestr(name, content)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return path, ("test", "Test model", "https://example.invalid/model.zip", sha, "models")

    def test_installs_and_reuses_matching_files(self):
        archive, item = self.archive("model.bin", b"weights")
        # The desktop sandbox virtualizes Windows rename operations; extraction
        # and conflict checks remain real while only the final move is patched.
        def virtual_move(source, destination):
            shutil.copy2(source, destination)
            Path(source).unlink()

        with mock.patch.object(fetch.os, "replace", side_effect=virtual_move):
            self.assertEqual(fetch.install(item, archive, self.root), 1)
        self.assertEqual(fetch.install(item, archive, self.root), 0)
        self.assertEqual((self.root / "models/model.bin").read_bytes(), b"weights")

    def test_preserves_archive_root_for_root_destination(self):
        archive, item = self.archive("deepfilternet3/enc.xml", b"graph")
        item = (*item[:4], ".")
        with mock.patch.object(fetch.os, "replace", side_effect=lambda source, destination: shutil.copy2(source, destination)):
            self.assertEqual(fetch.install(item, archive, self.root), 1)
        self.assertEqual((self.root / "deepfilternet3/enc.xml").read_bytes(), b"graph")

    def test_rejects_archive_traversal(self):
        archive, item = self.archive("../escape.bin", b"bad")
        with self.assertRaises(ValueError):
            fetch.install(item, archive, self.root)
        self.assertFalse((self.root / "escape.bin").exists())

    def test_rejects_conflicting_existing_file(self):
        archive, item = self.archive("model.bin", b"new")
        destination = self.root / "models/model.bin"
        destination.parent.mkdir()
        destination.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            fetch.install(item, archive, self.root)
        self.assertEqual(destination.read_bytes(), b"existing")

    def test_catalog_has_unique_keys_and_pinned_hashes(self):
        self.assertEqual(len(fetch.CATALOG), len(fetch.BY_KEY))
        self.assertTrue(set(fetch.RECOMMENDED) <= fetch.BY_KEY.keys())
        self.assertEqual(set(fetch.BY_KEY), set(fetch.ESTIMATED_BYTES))
        for key, _, url, sha, _ in fetch.CATALOG:
            self.assertEqual(len(sha), 64, key)
            self.assertTrue(url.startswith("https://"), key)

    def test_windows_cache_filename_ignores_download_query(self):
        payload = b"model weights"
        sha = hashlib.sha256(payload).hexdigest()
        item = ("musicsep-ir-bin", "Music separation", "https://example.invalid/htdemucs_v4.bin?download=true", sha, ".")

        def virtual_move(source, destination):
            shutil.copy2(source, destination)
            Path(source).unlink()

        with mock.patch.object(fetch.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
            with mock.patch.object(fetch.os, "replace", side_effect=virtual_move):
                cached = fetch.download(item, self.root / "cache")
        self.assertEqual(cached.suffix, ".bin")
        self.assertNotIn("?", cached.name)
        self.assertEqual(cached.read_bytes(), payload)

    def test_windows_portable_python_uses_verified_ca_bundle_after_root_store_failure(self):
        certificate_error = urllib.error.URLError(ssl.SSLCertVerificationError(1, "untrusted root"))
        with mock.patch.object(fetch.sys, "platform", "win32"):
            with mock.patch.object(fetch.urllib.request, "urlopen", side_effect=[certificate_error, io.BytesIO(b"ok")]) as opener:
                self.assertEqual(fetch.open_verified_url("https://example.invalid/model.zip").read(), b"ok")
        self.assertEqual(opener.call_count, 2)
        self.assertIsInstance(opener.call_args.kwargs["context"], ssl.SSLContext)
        self.assertEqual(opener.call_args.kwargs["context"].verify_mode, ssl.CERT_REQUIRED)


if __name__ == "__main__":
    unittest.main()
