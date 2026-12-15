#pragma once
// Wi-Fi name and password are NOT stored here. You enter them in the Aeris dashboard setup checklist,
// the laptop sends them to the ESP32 over USB, and the ESP32 saves them in its own flash (NVS).
#define PING_INTERVAL_MS 10   // 10 ms = about 100 CSI readings per second
