// Aeris V5 ESP32 firmware. Serial protocol is shared with host/live.py:
//   SCAN; WIFI,<ssid>,<password>; PING
// Output: # status / # NET,... lines and CSI,<ms>,<rssi>,<64 amplitudes>.
#include <Arduino.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <Preferences.h>
#include <esp_wifi.h>
#include <esp_timer.h>
#include <lwip/ip_addr.h>
#include <ping/ping_sock.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>
#include "config.h"
#include "aeris_isrg_root_x1.h"

#if __has_include("cloud_config.h")
#include "cloud_config.h"
#else
#define AERIS_CLOUD_ENABLED 0
#define AERIS_CLOUD_URL ""
#define AERIS_INGEST_TOKEN ""
#endif

namespace {
constexpr size_t CSI_BYTES = 128; // 64 complex LLTF values (I/Q byte pairs)
struct CsiItem { uint64_t ms; int8_t rssi; int8_t iq[CSI_BYTES]; };
constexpr size_t CLOUD_BATCH_SIZE = 40;
constexpr size_t CLOUD_PAYLOAD_SIZE = 16000;

QueueHandle_t csiQueue;
uint8_t routerBssid[6] = {};
esp_ping_handle_t pingHandle = nullptr;
Preferences prefs;
char commandLine[160] = {};
size_t commandLen = 0;
volatile uint32_t droppedFrames = 0;
bool wifiJoined = false;
#if AERIS_CLOUD_ENABLED
QueueHandle_t cloudQueue;
#endif

uint8_t amplitudeAt(const CsiItem &item, size_t index) {
  const float imag = item.iq[index * 2];
  const float real = item.iq[index * 2 + 1];
  return (uint8_t)lroundf(sqrtf(real * real + imag * imag));
}

bool appendFormat(char *buffer, size_t capacity, size_t &length, const char *format, ...) {
  if (length >= capacity) return false;
  va_list args;
  va_start(args, format);
  const int written = vsnprintf(buffer + length, capacity - length, format, args);
  va_end(args);
  if (written < 0 || (size_t)written >= capacity - length) return false;
  length += (size_t)written;
  return true;
}

bool uploadCsiBatch(const CsiItem *items, size_t count) {
#if AERIS_CLOUD_ENABLED
  if (!AERIS_CLOUD_URL[0] || !AERIS_INGEST_TOKEN[0] || WiFi.status() != WL_CONNECTED) return false;
  static char payload[CLOUD_PAYLOAD_SIZE];
  size_t length = 0;
  if (!appendFormat(payload, sizeof(payload), length, "{\"frames\":[")) return false;
  for (size_t i = 0; i < count; ++i) {
    if (!appendFormat(payload, sizeof(payload), length, "%s{\"ms\":%llu,\"rssi\":%d,\"amplitudes\":[",
                      i ? "," : "", (unsigned long long)items[i].ms, (int)items[i].rssi)) return false;
    for (size_t j = 0; j < CSI_BYTES / 2; ++j) {
      if (!appendFormat(payload, sizeof(payload), length, "%s%u", j ? "," : "",
                        (unsigned)amplitudeAt(items[i], j))) return false;
    }
    if (!appendFormat(payload, sizeof(payload), length, "]}")) return false;
  }
  if (!appendFormat(payload, sizeof(payload), length, "]}")) return false;

  // Static so the TLS connection is reused between batches.
  static WiFiClientSecure client;
  static HTTPClient http;
  client.setCACert(AERIS_ISRG_ROOT_X1);
  http.setReuse(true);
  http.setConnectTimeout(2000);
  http.setTimeout(2500);
  if (!http.begin(client, AERIS_CLOUD_URL)) return false;
  http.addHeader("Authorization", String("Bearer ") + AERIS_INGEST_TOKEN);
  http.addHeader("Content-Type", "application/json");
  const int status = http.POST((uint8_t *)payload, length);
  http.end();
  return status >= 200 && status < 300;
#else
  (void)items;
  (void)count;
  return true;
#endif
}

#if AERIS_CLOUD_ENABLED
// Runs apart from loop() so a slow upload never stalls CSI capture or USB output.
void cloudTask(void *) {
  static CsiItem batch[CLOUD_BATCH_SIZE];
  for (;;) {
    size_t count = 0;
    if (xQueueReceive(cloudQueue, &batch[count], portMAX_DELAY) != pdTRUE) continue;
    ++count;
    const uint32_t started = millis();
    while (count < CLOUD_BATCH_SIZE && millis() - started < 500)
      if (xQueueReceive(cloudQueue, &batch[count], pdMS_TO_TICKS(20)) == pdTRUE) ++count;
    if (!uploadCsiBatch(batch, count)) {
      Serial.println("# CLOUD_FAIL upload failed; retrying");
      vTaskDelay(pdMS_TO_TICKS(2000));
      xQueueReset(cloudQueue); // drop stale frames
    }
  }
}
#endif

void stopPing() {
  if (!pingHandle) return;
  esp_ping_stop(pingHandle);
  esp_ping_delete_session(pingHandle);
  pingHandle = nullptr;
}

void startPing() {
  stopPing();
  const IPAddress gw = WiFi.gatewayIP();
  if (gw == IPAddress(0, 0, 0, 0)) return;
  esp_ping_config_t cfg = ESP_PING_DEFAULT_CONFIG();
  IP_ADDR4(&cfg.target_addr, gw[0], gw[1], gw[2], gw[3]);
  cfg.count = ESP_PING_COUNT_INFINITE;
  cfg.interval_ms = PING_INTERVAL_MS;
  cfg.timeout_ms = 1000;
  cfg.data_size = 8;
  esp_ping_callbacks_t callbacks = {};
  if (esp_ping_new_session(&cfg, &callbacks, &pingHandle) == ESP_OK)
    esp_ping_start(pingHandle);
}

bool startCsi() {
  esp_err_t err = esp_wifi_set_promiscuous(true);
  if (err != ESP_OK) {
    Serial.printf("# WIFI_FAIL CSI promiscuous mode failed (%d)\n", err);
    return false;
  }

  wifi_csi_config_t cfg = {};
  cfg.lltf_en = true;
  cfg.htltf_en = false;
  cfg.stbc_htltf2_en = false;
  cfg.ltf_merge_en = false;
  cfg.channel_filter_en = false;
  cfg.manu_scale = false;
  cfg.shift = 0;
  err = esp_wifi_set_csi_config(&cfg);
  if (err != ESP_OK) {
    Serial.printf("# WIFI_FAIL CSI configuration failed (%d)\n", err);
    return false;
  }
  err = esp_wifi_set_csi_rx_cb([](void *, wifi_csi_info_t *info) {
    if (!info || !info->buf || info->len < CSI_BYTES || memcmp(info->mac, routerBssid, 6) != 0) return;
    CsiItem item{};
    item.ms = (uint64_t)(esp_timer_get_time() / 1000);
    item.rssi = info->rx_ctrl.rssi;
    memcpy(item.iq, info->buf, CSI_BYTES);
    if (xQueueSend(csiQueue, &item, 0) != pdTRUE) ++droppedFrames;
  }, nullptr);
  if (err != ESP_OK) {
    Serial.printf("# WIFI_FAIL CSI callback registration failed (%d)\n", err);
    return false;
  }
  err = esp_wifi_set_csi(true);
  if (err != ESP_OK) {
    Serial.printf("# WIFI_FAIL CSI enable failed (%d)\n", err);
    return false;
  }
  return true;
}

void printStatus(const char *state) {
  Serial.printf("# Aeris: %s, channel %d\n", state, WiFi.channel());
}

bool joinWifi(const char *ssid, const char *password, bool save) {
  if (!ssid || !ssid[0]) { Serial.println("# WIFI_FAIL missing network name"); return false; }
  stopPing();
  esp_wifi_set_csi(false);
  wifiJoined = false;
  Serial.printf("# Aeris: joining %s ...\n", ssid); // Never print the password.
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.disconnect(false, false);
  WiFi.begin(ssid, password ? password : "");

  const uint32_t started = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - started < 20000) delay(100);
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("# WIFI_FAIL timeout (check password and use a 2.4 GHz network)");
    return false;
  }

  wifi_ap_record_t ap{};
  if (esp_wifi_sta_get_ap_info(&ap) != ESP_OK) {
    Serial.println("# WIFI_FAIL could not read router information");
    return false;
  }
  memcpy(routerBssid, ap.bssid, sizeof(routerBssid));
  esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  if (!startCsi()) return false;
  startPing();
  wifiJoined = true;
  if (save) {
    prefs.begin("aeris", false);
    prefs.putString("ssid", ssid);
    prefs.putString("pass", password ? password : "");
    prefs.end();
  }
  Serial.printf("# Aeris: connected, channel %d, router IP %s\n", ap.primary, WiFi.gatewayIP().toString().c_str());
#if AERIS_CLOUD_ENABLED
  Serial.println("# Aeris: secure cloud CSI upload enabled");
#endif
  return true;
}

void scanWifi() {
  stopPing();
  esp_wifi_set_csi(false);
  if (!wifiJoined) {
    WiFi.disconnect(false, false);
    if (!WiFi.mode(WIFI_STA)) {
      Serial.println("# SCAN_ERROR,mode");
      Serial.println("# SCAN_DONE");
      return;
    }
    WiFi.setSleep(false);
    delay(100);
  }
  WiFi.scanDelete();
  const int count = WiFi.scanNetworks(false, false, false, 150); // Bound channel dwell time for a quicker full-band scan.
  if (count >= 0) {
    for (int i = 0; i < count; ++i) {
      Serial.printf("# NET,%s,%d,%d\n", WiFi.SSID(i).c_str(), WiFi.RSSI(i), WiFi.channel(i));
    }
  } else {
    Serial.printf("# SCAN_ERROR,%d\n", count);
  }
  WiFi.scanDelete();
  Serial.println("# SCAN_DONE");
  if (wifiJoined && WiFi.status() == WL_CONNECTED) {
    wifi_ap_record_t ap{};
    if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) memcpy(routerBssid, ap.bssid, sizeof(routerBssid));
    if (!startCsi()) return;
    startPing();
  }
}

void handleCommand(char *line) {
  if (!strcmp(line, "PING")) { Serial.println("# Aeris: ready"); return; }
  if (!strcmp(line, "SCAN")) { scanWifi(); return; }
  if (!strncmp(line, "WIFI,", 5)) {
    char *split = strchr(line + 5, ',');
    if (!split) { Serial.println("# WIFI_FAIL bad format"); return; }
    *split++ = '\0';
    joinWifi(line + 5, split, true);
    return;
  }
  if (line[0]) Serial.println("# Aeris: unknown command");
}

void readCommands() {
  while (Serial.available()) {
    const char ch = (char)Serial.read();
    if (ch == '\r') continue;
    if (ch == '\n') {
      commandLine[commandLen] = '\0';
      handleCommand(commandLine);
      commandLen = 0;
    } else if (commandLen < sizeof(commandLine) - 1) {
      commandLine[commandLen++] = ch;
    } else {
      commandLen = 0;
      Serial.println("# Aeris: command too long");
    }
  }
}

void printCsi(const CsiItem &item) {
  Serial.printf("CSI,%llu,%d", (unsigned long long)item.ms, (int)item.rssi);
  for (size_t i = 0; i < CSI_BYTES / 2; ++i) Serial.printf(",%u", (unsigned)amplitudeAt(item, i));
  Serial.write('\n');
}
} // namespace

void setup() {
  // GPIO2 LED is held off; the previous firmware blinked it for every CSI frame.
  pinMode(2, OUTPUT);
  digitalWrite(2, LOW);
  Serial.begin(921600);
  Serial.setTimeout(20);
  delay(300);
  csiQueue = xQueueCreate(64, sizeof(CsiItem));
#if AERIS_CLOUD_ENABLED
  cloudQueue = xQueueCreate(100, sizeof(CsiItem));
  xTaskCreatePinnedToCore(cloudTask, "cloud", 12288, nullptr, 1, nullptr, 0);
#endif
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  Serial.println("# Aeris: ready");

  prefs.begin("aeris", true);
  const String savedSsid = prefs.getString("ssid", "");
  const String savedPass = prefs.getString("pass", "");
  prefs.end();
  if (savedSsid.length()) joinWifi(savedSsid.c_str(), savedPass.c_str(), false);
  else Serial.println("# Aeris: no Wi-Fi saved yet, waiting for the dashboard");
}

void loop() {
  readCommands();
  CsiItem item;
  while (xQueueReceive(csiQueue, &item, 0) == pdTRUE) {
    printCsi(item);
#if AERIS_CLOUD_ENABLED
    if (wifiJoined) xQueueSend(cloudQueue, &item, 0);
#endif
  }
  if (wifiJoined && WiFi.status() != WL_CONNECTED) {
    wifiJoined = false;
    esp_wifi_set_csi(false);
    stopPing();
    Serial.println("# Aeris: Wi-Fi disconnected; retrying saved network");
    prefs.begin("aeris", true);
    const String ssid = prefs.getString("ssid", "");
    const String password = prefs.getString("pass", "");
    prefs.end();
    if (ssid.length()) joinWifi(ssid.c_str(), password.c_str(), false);
  }
  delay(1);
}
