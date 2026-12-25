"""Tests for the public dataset summary."""
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import live


class DatasetManifestTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), live.H)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:{}".format(self.server.server_address[1])

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_manifest_serves_filenames_and_summary_only(self):
        with urlopen(self.url + "/dataset-manifest.json", timeout=3) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("application/json", response.headers["Content-Type"])
            manifest = json.loads(response.read())

        self.assertEqual(manifest["recording_count"], 31)
        self.assertEqual(sum(len(group["files"]) for group in manifest["classes"]), 31)
        self.assertTrue(
            all(
                filename.endswith(".csv")
                for group in manifest["classes"]
                for filename in group["files"]
            )
        )
        self.assertTrue(all(set(group) == {"name", "files"} for group in manifest["classes"]))
        self.assertNotIn("rows", manifest)
        self.assertNotIn("contents", manifest)


if __name__ == "__main__":
    unittest.main()
