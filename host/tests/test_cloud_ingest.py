"""Tests for authenticated cloud CSI upload."""
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import live


class CloudIngestTests(unittest.TestCase):
    def setUp(self):
        self.previous_state = live.S.copy()
        self.previous_last_seen = live.CLOUD_LAST_SEEN
        self.previous_frame_times = live.CLOUD_FRAME_TIMES[:]
        self.previous_room = live.H.room
        live.S.update(cloud=True, device_online=False, wifi=False, rate=0)
        live.H.room = type("TestRoom", (), {"nf": 1.0})()
        live.CLOUD_LAST_SEEN = 0.0
        live.CLOUD_FRAME_TIMES.clear()
        while not live.FQ.empty():
            live.FQ.get_nowait()

        self.token_patch = patch.dict(
            os.environ,
            {"AERIS_INGEST_TOKEN": "unit-test-token", "AERIS_DASHBOARD_TOKEN": "dashboard-test-token"},
        )
        self.token_patch.start()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), live.H)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:{}/api/csi".format(self.server.server_address[1])

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.token_patch.stop()
        live.S.clear()
        live.S.update(self.previous_state)
        live.H.room = self.previous_room
        live.CLOUD_LAST_SEEN = self.previous_last_seen
        live.CLOUD_FRAME_TIMES[:] = self.previous_frame_times
        while not live.FQ.empty():
            live.FQ.get_nowait()

    def send(self, payload, token=None):
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        return urllib.request.urlopen(request, timeout=3)

    def send_usb(self, payload, cookie=None, origin=None):
        headers = {"Content-Type": "application/json"}
        if cookie is not None:
            headers["Cookie"] = cookie
        if origin is not None:
            headers["Origin"] = origin
        request = urllib.request.Request(
            self.url.replace("/api/csi", "/api/usb/ingest"),
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=3)

    def login_cookie(self):
        auth_url = self.url.replace("/api/csi", "/api/auth")
        request = urllib.request.Request(
            auth_url,
            data=json.dumps({"token": "dashboard-test-token"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.headers["Set-Cookie"].split(";", 1)[0]

    @staticmethod
    def valid_payload():
        return {"frames": [{"ms": 10, "rssi": -50, "amplitudes": [42] * 64}]}

    def test_ingest_rejects_missing_or_wrong_auth_without_queueing_frames(self):
        for token in (None, "wrong-token"):
            with self.subTest(token=token):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.send(self.valid_payload(), token)
                self.assertEqual(error.exception.code, 401)
                error.exception.close()
        self.assertTrue(live.FQ.empty())

    def test_ingest_accepts_valid_frames_and_updates_device_status(self):
        with self.send(self.valid_payload(), "unit-test-token") as response:
            result = json.loads(response.read())

        self.assertEqual(result, {"ok": True, "received": 1, "accepted": 1, "dropped": 0})
        self.assertTrue(live.S["device_online"])
        self.assertTrue(live.S["wifi"])
        self.assertEqual(live.FQ.qsize(), 1)

    def test_browser_usb_ingest_requires_dashboard_session_and_allowed_origin(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.send_usb(self.valid_payload(), origin="https://getaeris.vercel.app")
        self.assertEqual(error.exception.code, 401)
        error.exception.close()
        self.assertTrue(live.FQ.empty())

        cookie = self.login_cookie()
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.send_usb(self.valid_payload(), cookie, "https://attacker.example")
        self.assertEqual(error.exception.code, 403)
        error.exception.close()
        self.assertTrue(live.FQ.empty())

    def test_browser_usb_ingest_accepts_frames_with_dashboard_session(self):
        with self.send_usb(
            self.valid_payload(),
            self.login_cookie(),
            "https://getaeris.vercel.app",
        ) as response:
            result = json.loads(response.read())

        self.assertEqual(result, {"ok": True, "received": 1, "accepted": 1, "dropped": 0})
        self.assertTrue(live.S["device_online"])
        self.assertTrue(live.S["wifi"])
        self.assertEqual(live.FQ.qsize(), 1)

    def test_ingest_rejects_malformed_amplitude_vectors(self):
        payload = self.valid_payload()
        payload["frames"][0]["amplitudes"].pop()
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer unit-test-token"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)
        self.assertEqual(error.exception.code, 400)
        error.exception.close()
        self.assertTrue(live.FQ.empty())

    def test_preflight_allows_only_the_configured_dashboard_origin(self):
        request = urllib.request.Request(
            self.url,
            headers={"Origin": "https://getaeris.vercel.app"},
            method="OPTIONS",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], "https://getaeris.vercel.app")

    def test_dashboard_api_requires_sign_in_and_accepts_signed_session_cookie(self):
        state_url = self.url.replace("/api/csi", "/api/state")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(state_url, timeout=3)
        self.assertEqual(error.exception.code, 401)
        error.exception.close()

        auth_url = self.url.replace("/api/csi", "/api/auth")
        request = urllib.request.Request(
            auth_url,
            data=json.dumps({"token": "dashboard-test-token"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 200)
            session_cookie = response.headers["Set-Cookie"].split(";", 1)[0]
            self.assertIn("HttpOnly", response.headers["Set-Cookie"])
            self.assertIn("Secure", response.headers["Set-Cookie"])

        state_request = urllib.request.Request(state_url, headers={"Cookie": session_cookie})
        with urllib.request.urlopen(state_request, timeout=3) as response:
            self.assertEqual(response.status, 200)

        self.assertFalse(live.dashboard_session_valid(session_cookie + "tampered"))

    def test_cloud_port_scan_explains_local_host_requirement(self):
        request = urllib.request.Request(
            self.url.replace("/api/csi", "/api/ports"),
            headers={"Cookie": self.login_cookie()},
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)

        self.assertEqual(error.exception.code, 409)
        result = json.loads(error.exception.read())
        self.assertIn("local Aeris host", result["error"])
        error.exception.close()

    def test_local_port_scan_returns_ports_found_by_host_backend(self):
        live.S.update(cloud=False, demo=False)
        serial_module = ModuleType("serial")
        tools_module = ModuleType("serial.tools")
        list_ports_module = ModuleType("serial.tools.list_ports")
        list_ports_module.comports = lambda: [
            SimpleNamespace(device="COM7", description="CP210x USB to UART Bridge", vid=0x10C4)
        ]
        serial_module.tools = tools_module
        tools_module.list_ports = list_ports_module
        with patch.dict(
            "sys.modules",
            {
                "serial": serial_module,
                "serial.tools": tools_module,
                "serial.tools.list_ports": list_ports_module,
            },
        ):
            request = urllib.request.Request(self.url.replace("/api/csi", "/api/ports"))
            with urllib.request.urlopen(request, timeout=3) as response:
                ports = json.loads(response.read())

        self.assertEqual(
            ports,
            [{"port": "COM7", "desc": "CP210x USB to UART Bridge", "esp": True}],
        )

    def test_cloud_training_and_recording_are_rejected_without_durable_storage(self):
        cookie = self.login_cookie()
        for path, payload in (
            ("/api/lab/train", {"epochs": 1}),
            ("/api/record/start", {"label": "Quiet", "consent": True}),
        ):
            request = urllib.request.Request(
                self.url.replace("/api/csi", path),
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Cookie": cookie},
                method="POST",
            )
            with self.subTest(path=path):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(request, timeout=3)
                self.assertEqual(error.exception.code, 409)
                error.exception.close()
