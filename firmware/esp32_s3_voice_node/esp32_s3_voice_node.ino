/*
 * Hardware Voice Satellite Firmware (ESP32 / ESP32-S3 + INMP441 I2S Mic + Confirm Button)
 * Streams 16kHz PCM audio frames over WebSocket alongside JSON control handshakes
 * and physical Tier-2 hardware confirmation button signaling.
 */

#include <WiFi.h>
#include <driver/i2s.h>
#include <driver/dac.h>
#include <WebSocketsClient.h>
#include "secrets.h"

#define I2S_WS 15
#define I2S_SD 32
#define I2S_SCK 14
#define I2S_PORT I2S_NUM_0

#define RECORD_BUTTON 26
#define CONFIRM_BUTTON 27
#define LED_BUILTIN 2
#define DAC_CHANNEL DAC_CHANNEL_1

#define SAMPLE_RATE 16000
#define STATUS_HEARTBEAT_MS 30000

WebSocketsClient webSocket;
volatile bool isRecording = false;
volatile bool confirmPressed = false;
unsigned long lastHeartbeatMs = 0;
String pendingTicketId = "";

void setupWifi() {
  Serial.print("[ESP] Connecting WiFi");
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  Serial.println(" connected");
}

void setupI2SMicrophone() {
  const i2s_config_t i2s_config = {
    .mode = i2s_mode_t(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_RIGHT,
    .communication_format = i2s_comm_format_t(I2S_COMM_FORMAT_STAND_I2S),
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 8,
    .dma_buf_len = 512,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };
  if (i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL) != ESP_OK) return;

  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_zero_dma_buffer(I2S_PORT);
}

void sendAudioChunk() {
  const int samples = 1024;
  int32_t buffer32[samples];
  size_t bytes_read = 0;
  if (i2s_read(I2S_PORT, buffer32, sizeof(buffer32), &bytes_read, portMAX_DELAY) != ESP_OK) return;
  int16_t pcm16[samples];
  for (int i = 0; i < samples; i++) {
    pcm16[i] = (int16_t)(buffer32[i] >> 16);
  }
  webSocket.sendBIN((uint8_t*)pcm16, sizeof(pcm16));
}

void webSocketEvent(WStype_t type, uint8_t* payload, size_t length) {
  switch (type) {
    case WStype_CONNECTED:
      webSocket.sendTXT("{\"type\":\"hello\",\"version\":1,\"transport\":\"websocket\",\"device_id\":\"esp32-jarvis-1\",\"audio_params\":{\"format\":\"pcm\",\"sample_rate\":16000,\"channels\":1}}");
      digitalWrite(LED_BUILTIN, HIGH);
      break;
    case WStype_TEXT: {
      String msg = String((char*)payload);
      int idx = msg.indexOf("\"ticket_id\":\"");
      if (idx >= 0) {
        int start = idx + 13;
        int end = msg.indexOf("\"", start);
        if (end > start) pendingTicketId = msg.substring(start, end);
      }
      Serial.println("[SERVER] " + msg);
      break;
    }
    case WStype_BIN:
      // 8-bit/16-bit audio reply playback hook
      for (size_t i = 0; i + 1 < length; i += 2) {
        int16_t sample = (int16_t)(payload[i] | (payload[i + 1] << 8));
        uint8_t dac_val = (uint8_t)((sample >> 8) + 128);
        dac_output_voltage(DAC_CHANNEL, dac_val);
        delayMicroseconds(62);
      }
      dac_output_voltage(DAC_CHANNEL, 128);
      break;
    case WStype_DISCONNECTED:
      digitalWrite(LED_BUILTIN, LOW);
      break;
    default:
      break;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(RECORD_BUTTON, INPUT_PULLUP);
  pinMode(CONFIRM_BUTTON, INPUT_PULLUP);
  dac_output_enable(DAC_CHANNEL);
  setupWifi();
  setupI2SMicrophone();
  webSocket.begin(SERVER_HOST, SERVER_PORT, "/");
  webSocket.onEvent(webSocketEvent);
  webSocket.setReconnectInterval(3000);
}

void loop() {
  webSocket.loop();
  bool recNow = (digitalRead(RECORD_BUTTON) == LOW);
  if (recNow && !isRecording) {
    isRecording = true;
    webSocket.sendTXT("{\"type\":\"listen\",\"state\":\"start\"}");
  } else if (!recNow && isRecording) {
    isRecording = false;
    webSocket.sendTXT("{\"type\":\"listen\",\"state\":\"stop\"}");
  }
  if (isRecording) {
    sendAudioChunk();
  }

  if (digitalRead(CONFIRM_BUTTON) == LOW && pendingTicketId.length() > 0) {
    String ack = "{\"type\":\"confirm_ticket\",\"ticket_id\":\"" + pendingTicketId + "\",\"approved\":true}";
    webSocket.sendTXT(ack);
    pendingTicketId = "";
    delay(400);
  }

  unsigned long nowMs = millis();
  if (nowMs - lastHeartbeatMs >= STATUS_HEARTBEAT_MS) {
    lastHeartbeatMs = nowMs;
    if (WiFi.status() == WL_CONNECTED) {
      webSocket.sendTXT("{\"type\":\"status\"}");
    }
  }
}
