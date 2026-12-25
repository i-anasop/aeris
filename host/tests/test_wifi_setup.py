"""Tests for Wi-Fi setup over serial."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import live


class FakeEsp:
    def __init__(self):
        self.commands = []
        self.fail_wifi = False
        self.disconnect_during_wifi = False

    def send(self, command):
        self.commands.append(command)
        if command == "SCAN":
            live.NETS[:] = [
                {"ssid": "Home WiFi", "rssi": -48, "ch": 6},
                {"ssid": "Home WiFi", "rssi": -56, "ch": 6},
            ]
            live.NETS_DONE.set()
        elif command.startswith("WIFI,"):
            if self.disconnect_during_wifi:
                live.S.update(usb=False, wifi=False)
                return
            if self.fail_wifi:
                live.WIFI_ERROR = "The password was rejected."
                live.S["wifi"] = False
            else:
                live.S.update(wifi=True, channel=6)
            live.WIFI_EVT.set()


class WifiSetupTests(unittest.TestCase):
    def setUp(self):
        self.previous_state = live.S.copy()
        self.previous_networks = live.NETS[:]
        self.previous_esp = live.H.esp
        self.previous_wifi_error = live.WIFI_ERROR
        self.previous_wifi_event = live.WIFI_EVT.is_set()
        self.esp = FakeEsp()
        live.H.esp = self.esp
        live.S.update(cloud=False, demo=False, usb=True, wifi=False, ssid="", channel=0)
        live.NETS[:] = [
            {"ssid": "Home WiFi", "rssi": -48, "ch": 6},
            {"ssid": "Open WiFi", "rssi": -62, "ch": 11},
        ]
        live.WIFI_ERROR = ""
        live.WIFI_EVT.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), live.H)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:{}".format(self.server.server_address[1])

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        live.H.esp = self.previous_esp
        live.S.clear()
        live.S.update(self.previous_state)
        live.NETS[:] = self.previous_networks
        live.WIFI_ERROR = self.previous_wifi_error
        if self.previous_wifi_event:
            live.WIFI_EVT.set()
        else:
            live.WIFI_EVT.clear()

    def post(self, path, payload):
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=3) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                return error.code, json.loads(error.read())
            finally:
                error.close()

    def test_wifi_connect_waits_for_esp_confirmation_and_returns_connected_state(self):
        status, result = self.post(
            "/api/wifi",
            {"ssid": "Home WiFi", "password": "valid-password"},
        )

        self.assertEqual(status, 200)
        self.assertEqual(result, {"ok": True, "ssid": "Home WiFi", "channel": 6})
        self.assertEqual(self.esp.commands, ["WIFI,Home WiFi,valid-password"])
        self.assertEqual(live.S["ssid"], "Home WiFi")

    def test_open_network_can_connect_without_a_password(self):
        status, result = self.post("/api/wifi", {"ssid": "Open WiFi", "password": ""})

        self.assertEqual(status, 200)
        self.assertTrue(result["ok"])
        self.assertEqual(self.esp.commands, ["WIFI,Open WiFi,"])

    def test_wifi_failure_is_returned_to_the_dashboard(self):
        self.esp.fail_wifi = True

        status, result = self.post(
            "/api/wifi",
            {"ssid": "Home WiFi", "password": "incorrect-password"},
        )

        self.assertEqual(status, 400)
        self.assertEqual(result["error"], "The password was rejected.")
        self.assertFalse(live.S["wifi"])

    def test_wifi_request_fails_promptly_if_usb_disconnects(self):
        self.esp.disconnect_during_wifi = True

        status, result = self.post(
            "/api/wifi",
            {"ssid": "Home WiFi", "password": "valid-password"},
        )

        self.assertEqual(status, 409)
        self.assertIn("USB connection was lost", result["error"])

    def test_scan_returns_deduplicated_networks_and_releases_the_wifi_lock(self):
        status, result = self.post("/api/scan", {})

        self.assertEqual(status, 200)
        self.assertEqual(result["networks"], [{"ssid": "Home WiFi", "rssi": -48, "ch": 6}])
        self.assertEqual(self.esp.commands, ["SCAN"])
        self.assertTrue(live.WIFI_OPERATION_LOCK.acquire(blocking=False))
        live.WIFI_OPERATION_LOCK.release()

    def test_scan_timeout_returns_promptly_and_releases_the_wifi_lock(self):
        with patch.object(live.NETS_DONE, "wait", return_value=False) as wait:
            status, result = self.post("/api/scan", {})

        self.assertEqual(status, 504)
        self.assertIn("did not finish its Wi-Fi scan", result["error"])
        wait.assert_called_once_with(live.WIFI_SCAN_TIMEOUT_SECONDS)
        self.assertTrue(live.WIFI_OPERATION_LOCK.acquire(blocking=False))
        live.WIFI_OPERATION_LOCK.release()

    def test_wifi_rejects_unscanned_networks_and_unsupported_ssids(self):
        status, result = self.post(
            "/api/wifi",
            {"ssid": "Other WiFi", "password": "valid-password"},
        )
        self.assertEqual(status, 409)
        self.assertIn("select one", result["error"])

        status, result = self.post(
            "/api/wifi",
            {"ssid": "Home,Guest", "password": "valid-password"},
        )
        self.assertEqual(status, 400)
        self.assertIn("commas", result["error"])
        self.assertEqual(self.esp.commands, [])

    def test_wifi_credentials_use_esp32_byte_limits_and_password_rules(self):
        self.assertIn("32 bytes", live._wifi_credentials_error("é" * 17, "valid-password"))
        self.assertIn("8–63 byte", live._wifi_credentials_error("Home WiFi", "short"))
        self.assertEqual(live._wifi_credentials_error("é" * 16, "a" * 63), "")
        self.assertEqual(live._wifi_credentials_error("Home WiFi", "A" * 64), "")
        self.assertIn("line breaks", live._wifi_credentials_error("Home WiFi", "pass\nword"))

    def test_wifi_connect_is_rejected_while_another_wifi_operation_runs(self):
        self.assertTrue(live.WIFI_OPERATION_LOCK.acquire(blocking=False))
        try:
            status, result = self.post(
                "/api/wifi",
                {"ssid": "Home WiFi", "password": "valid-password"},
            )
        finally:
            live.WIFI_OPERATION_LOCK.release()

        self.assertEqual(status, 409)
        self.assertIn("already running", result["error"])
        self.assertEqual(self.esp.commands, [])


if __name__ == "__main__":
    unittest.main()
