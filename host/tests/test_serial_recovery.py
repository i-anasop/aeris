"""Tests for serial connection recovery."""
import unittest

from live import Esp, READY_EVT, S, _parse_net_line, _parse_scan_error_line


class FailingSerial:
    is_open = True

    def __init__(self):
        self.closed = False

    def write(self, payload):
        raise PermissionError(13, "The device does not recognize the command.", None, 22)

    def close(self):
        self.closed = True
        self.is_open = False


class SerialRecoveryTests(unittest.TestCase):
    def test_scan_line_parser_preserves_commas_in_network_name(self):
        self.assertEqual(
            _parse_net_line("# NET,Home,Guest,-63,6"),
            {"ssid": "Home,Guest", "rssi": -63, "ch": 6},
        )

    def test_scan_line_parser_ignores_malformed_network_data(self):
        self.assertIsNone(_parse_net_line("# NET,Home,Guest,-63"))

    def test_scan_error_line_preserves_firmware_error_code(self):
        self.assertEqual(_parse_scan_error_line("# SCAN_ERROR,-2"), "-2")

    def test_write_failure_closes_stale_port_and_marks_device_disconnected(self):
        previous_state = S.copy()
        esp = Esp()
        fake_serial = FailingSerial()
        esp.ser = fake_serial
        S.update(usb=True, wifi=True, rate=20, port="COM5")
        READY_EVT.set()
        try:
            with self.assertRaisesRegex(OSError, "stale USB connection was closed"):
                esp.send("SCAN")

            self.assertTrue(fake_serial.closed)
            self.assertIsNone(esp.ser)
            self.assertFalse(S["usb"])
            self.assertFalse(S["wifi"])
            self.assertEqual(S["rate"], 0)
            self.assertFalse(READY_EVT.is_set())
        finally:
            S.clear()
            S.update(previous_state)
            READY_EVT.clear()


if __name__ == "__main__":
    unittest.main()
