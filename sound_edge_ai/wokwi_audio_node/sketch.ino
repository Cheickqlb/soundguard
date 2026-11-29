/*
 * CEN4100 IoT Project - Acoustic threat detection node (Sound / Edge AI part)
 * Board : ESP32-S3-DevKitC-1 (Wokwi: board-esp32-s3-devkitc-1)
 * Role  : classify 1 s audio windows as background / gunshot / scream on the
 *         device, raise a local alarm (buzzer + red LED) and publish the event
 *         over MQTT to the team's Mosquitto server (vision/server half).
 *
 * Why the audio is synthetic in Wokwi
 *   Wokwi has no microphone part, so the node builds a 1 s, 16 kHz test window
 *   in RAM when you press a button (gunshot / scream / background). The
 *   potentiometer sets the background-noise level, so you can watch accuracy
 *   drop and false alarms appear as the room gets louder.
 *   Every IDLE_PERIOD_MS the node also classifies a background-only window on
 *   its own, which simulates continuous listening and counts false alarms.
 *
 * Two classifiers, one switch
 *   USE_EI_MODEL 1 : the int8 CNN exported from Edge Impulse
 *                    (Deployment -> Arduino library, "Quantized (int8)",
 *                    EON Compiler on). Add the exported .zip to the project
 *                    (Wokwi for VS Code + PlatformIO, or the Arduino IDE for a
 *                    real board) and set the include name below.
 *   USE_EI_MODEL 0 : a tiny rule-based stand-in (energy / crest factor /
 *                    zero-crossing rate) so the full IoT pipeline can be
 *                    demonstrated in the browser simulator without the model.
 *   The MQTT payload, LEDs and buzzer behave the same in both modes; the
 *   payload's "model" field says which one produced the event.
 *
 * Serial output: every inference prints one line starting with "CSV," that
 * evaluation/metrics.py can read to build a confusion matrix of the simulated
 * pipeline.
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <sys/time.h>
#include <time.h>
#include <math.h>

#define USE_EI_MODEL 0

#if USE_EI_MODEL
// Rename to match your Edge Impulse project, e.g. <cen4100-sound_inferencing.h>
#include <cen4100-sound_inferencing.h>
#endif

// ---------------------------------------------------------------- config ---
static const char *WIFI_SSID = "Wokwi-GUEST";   // Wokwi's built-in AP
static const char *WIFI_PASS = "";

// Public test broker for the simulator. Point both halves of the project at
// the same broker. On a LAN with Cheick's Mosquitto, put its IP here.
static const char *MQTT_HOST = "broker.emqx.io";   // same broker as the SoundGuard server
static const uint16_t MQTT_PORT = 1883;

static const char *NODE_ID  = "audio-node-01";
static const char *LOCATION = "Building A / Hallway 2";
static const char *SITE     = "campus";

// Event topic agreed with the server (paper Sec. 5.1): soundguard/cheick-alberic/events
// Status / heartbeat: soundguard/cheick-alberic/<node_id>/{status,heartbeat}
static char TOPIC_EVENT[96];
static char TOPIC_STATUS[96];
static char TOPIC_HEARTBEAT[96];

static const float    ALERT_THRESHOLD   = 0.80f;   // min confidence to alert
static const uint32_t ALERT_COOLDOWN_MS = 3000;    // suppress repeat alerts
static const uint32_t IDLE_PERIOD_MS    = 4000;    // background self-test
static const uint32_t HEARTBEAT_MS      = 30000;

// ------------------------------------------------------------------ pins ---
static const int PIN_BTN_GUNSHOT    = 4;
static const int PIN_BTN_SCREAM     = 5;
static const int PIN_BTN_BACKGROUND = 6;
static const int PIN_NOISE_POT      = 1;   // ADC1_CH0
static const int PIN_LED_ALERT      = 15;  // red
static const int PIN_LED_STATUS     = 16;  // green: Wi-Fi + MQTT up
static const int PIN_BUZZER         = 17;

// ----------------------------------------------------------------- audio ---
static const int   FS          = 16000;           // Hz
static const int   WINDOW      = FS;              // 1 s window
static const int   FRAME       = 320;             // 20 ms frames
static const int   N_FRAMES    = WINDOW / FRAME;  // 50
static int16_t     g_pcm[WINDOW];

static const char *LABELS[3] = {"background", "gunshot", "scream"};
enum Label { BACKGROUND = 0, GUNSHOT = 1, SCREAM = 2 };

struct Inference {
  float scores[3];
  int   top;
  float dsp_ms;
  float nn_ms;
};

// --------------------------------------------------------------- globals ---
WiFiClient   net;
PubSubClient mqtt(net);

static uint32_t g_seq            = 0;
static uint32_t g_windows        = 0;
static uint32_t g_alerts         = 0;
static uint32_t g_false_alarms   = 0;   // alert raised on a background window
static uint32_t g_missed         = 0;   // threat window not alerted
static uint32_t g_last_alert_ms  = 0;
static uint32_t g_last_idle_ms   = 0;
static uint32_t g_last_hb_ms     = 0;
static uint32_t g_alert_led_off  = 0;
static float    g_last_infer_ms  = 0;
static uint32_t g_seed           = 12345;

// ----------------------------------------------------- deterministic RNG ---
// Same LCG as the Python prototype, so results can be reproduced off-device.
static uint32_t g_rng;
static float rnd() {                       // uniform in [-1, 1)
  g_rng = 1664525UL * g_rng + 1013904223UL;
  return (float)(g_rng >> 8) / (float)(1UL << 24) * 2.0f - 1.0f;
}

// ----------------------------------------------- synthetic test windows ---
// bg: background noise amplitude, 0..1 of full scale
static void synth_window(Label kind, float bg, uint32_t seed) {
  g_rng = seed;
  const float t0 = 0.15f + 0.5f * (float)((seed * 7919UL) % 100UL) / 100.0f;
  for (int i = 0; i < WINDOW; i++) {
    const float t = (float)i / FS;
    float v = bg * rnd() + 0.3f * bg * sinf(2.0f * PI * 120.0f * t);  // noise + mains hum
    if (kind == GUNSHOT && t >= t0) {
      // broadband impulse with a fast exponential decay (~35 ms)
      v += 0.9f * rnd() * expf(-(t - t0) / 0.035f);
    }
    if (kind == SCREAM && t >= 0.10f && t < 0.85f) {
      // sustained harmonic tone around 950 Hz with 6 Hz vibrato
      float env = fminf(1.0f, (t - 0.10f) / 0.05f) * fminf(1.0f, (0.85f - t) / 0.05f);
      float ph  = 2.0f * PI * (950.0f * t + (40.0f / 6.0f) * sinf(2.0f * PI * 6.0f * t));
      v += 0.5f * env * (sinf(ph) + 0.5f * sinf(2 * ph) + 0.25f * sinf(3 * ph)) / 1.75f;
    }
    if (v > 1.0f) v = 1.0f;
    if (v < -1.0f) v = -1.0f;
    g_pcm[i] = (int16_t)(v * 32767.0f);
  }
}

// ----------------------------------------------------------- classifiers ---
static float sigm(float z) { return 1.0f / (1.0f + expf(-z)); }
static double r3(float x) { return round((double)x * 1000.0) / 1000.0; }   // 3 decimals in JSON
static double r2(float x) { return round((double)x * 100.0) / 100.0; }

#if USE_EI_MODEL
static int ei_get_data(size_t offset, size_t length, float *out) {
  numpy::int16_to_float(&g_pcm[offset], out, length);
  return 0;
}

static bool classify(Inference &r) {
  static_assert(EI_CLASSIFIER_RAW_SAMPLE_COUNT == WINDOW,
                "Edge Impulse window must be 1000 ms at 16 kHz");
  signal_t signal;
  signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
  signal.get_data = &ei_get_data;
  ei_impulse_result_t res = {0};
  if (run_classifier(&signal, &res, false) != EI_IMPULSE_OK) return false;
  for (int k = 0; k < 3; k++) r.scores[k] = 0;
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    for (int k = 0; k < 3; k++) {
      if (strcmp(res.classification[i].label, LABELS[k]) == 0) r.scores[k] = res.classification[i].value;
    }
  }
  r.dsp_ms = res.timing.dsp;
  r.nn_ms  = res.timing.classification;
  return true;
}
static const char *MODEL_NAME = "ei-cnn-int8";
#else
// Stand-in: frame RMS against the noise floor (10th percentile), share of
// loud frames, and zero-crossing rate of the loud frames.
static bool classify(Inference &r) {
  uint32_t t_start = micros();
  float rms[N_FRAMES], zcr[N_FRAMES], sorted[N_FRAMES];
  for (int f = 0; f < N_FRAMES; f++) {
    double acc = 0; int zc = 0;
    const int16_t *s = &g_pcm[f * FRAME];
    for (int i = 0; i < FRAME; i++) {
      float x = s[i] / 32768.0f;
      acc += x * x;
      if (i > 0 && ((s[i] < 0) != (s[i - 1] < 0))) zc++;
    }
    rms[f] = sqrtf((float)(acc / FRAME)) + 1e-6f;
    zcr[f] = (float)zc / (FRAME - 1);
    sorted[f] = rms[f];
  }
  // insertion sort (50 values)
  for (int i = 1; i < N_FRAMES; i++) {
    float k = sorted[i]; int j = i - 1;
    while (j >= 0 && sorted[j] > k) { sorted[j + 1] = sorted[j]; j--; }
    sorted[j + 1] = k;
  }
  const float floor_rms = sorted[N_FRAMES / 10];
  const float peak = sorted[N_FRAMES - 1];
  int n_loud = 0; float z_loud = 0, z_all = 0;
  for (int f = 0; f < N_FRAMES; f++) {
    z_all += zcr[f];
    if (rms[f] > 4.0f * floor_rms) { n_loud++; z_loud += zcr[f]; }
  }
  const float loud_frac = (float)n_loud / N_FRAMES;
  const float crest = peak / floor_rms;
  const float zl = n_loud ? z_loud / n_loud : z_all / N_FRAMES;
  uint32_t t_feat = micros();

  const float gate = sigm((peak - 0.08f) * 60.0f);
  float g = sigm((crest - 6.0f) * 1.2f) * sigm((0.25f - loud_frac) * 25.0f) * sigm((zl - 0.25f) * 20.0f) * gate;
  float s = sigm((loud_frac - 0.30f) * 15.0f) * sigm((0.25f - zl) * 25.0f) * gate;
  float b = 1.0f - fmaxf(g, s); if (b < 0) b = 0;
  float tot = g + s + b;
  r.scores[BACKGROUND] = b / tot;
  r.scores[GUNSHOT]    = g / tot;
  r.scores[SCREAM]     = s / tot;
  r.dsp_ms = (t_feat - t_start) / 1000.0f;
  r.nn_ms  = (micros() - t_feat) / 1000.0f;
  return true;
}
static const char *MODEL_NAME = "rule-baseline-sim";
#endif

// ------------------------------------------------------------------ time ---
static uint64_t epoch_ms() {
  struct timeval tv; gettimeofday(&tv, nullptr);
  if (tv.tv_sec < 1700000000) return 0;            // NTP not synced yet
  return (uint64_t)tv.tv_sec * 1000ULL + tv.tv_usec / 1000;
}

static void iso_utc(uint64_t ms, char *buf, size_t n) {
  if (!ms) { buf[0] = 0; return; }
  time_t s = ms / 1000; struct tm tm; gmtime_r(&s, &tm);
  char base[24]; strftime(base, sizeof base, "%Y-%m-%dT%H:%M:%S", &tm);
  snprintf(buf, n, "%s.%03uZ", base, (unsigned)(ms % 1000));
}

// ------------------------------------------------------------- networking ---
static void wifi_connect() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.print("Wi-Fi: connecting");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS, 6);              // Wokwi-GUEST uses channel 6
  uint32_t t = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t < 15000) { delay(250); Serial.print('.'); }
  Serial.println(WiFi.status() == WL_CONNECTED ? " ok" : " failed (will retry)");
  if (WiFi.status() == WL_CONNECTED) configTime(0, 0, "pool.ntp.org", "time.google.com");
}

static void publish_status(const char *state) {
  StaticJsonDocument<256> d;
  d["v"] = 1; d["node_id"] = NODE_ID; d["state"] = state;
  d["location"] = LOCATION; d["model"] = MODEL_NAME;
  d["ip"] = WiFi.localIP().toString();
  char out[256]; size_t n = serializeJson(d, out);
  mqtt.publish(TOPIC_STATUS, (const uint8_t *)out, n, true);   // retained
}

static void mqtt_connect() {
  if (mqtt.connected() || WiFi.status() != WL_CONNECTED) return;
  char cid[48]; snprintf(cid, sizeof cid, "%s-%04X", NODE_ID, (unsigned)(esp_random() & 0xFFFF));
  char lwt[96]; snprintf(lwt, sizeof lwt, "{\"v\":1,\"node_id\":\"%s\",\"state\":\"offline\"}", NODE_ID);
  Serial.printf("MQTT: connecting to %s:%u ... ", MQTT_HOST, MQTT_PORT);
  if (mqtt.connect(cid, nullptr, nullptr, TOPIC_STATUS, 1, true, lwt)) {
    Serial.println("ok");
    publish_status("online");
  } else {
    Serial.printf("failed rc=%d\n", mqtt.state());
  }
}

static void publish_event(const Inference &r, const char *truth) {
  uint64_t ms = epoch_ms();
  char iso[32]; iso_utc(ms, iso, sizeof iso);
  StaticJsonDocument<1024> d;
  // Fields the SoundGuard server reads (paper Sec. 5.4): class, confidence, timestamp (Unix s)
  d["class"] = LABELS[r.top];
  d["confidence"] = r3(r.scores[r.top]);
  if (ms) d["timestamp"] = round((double)ms / 10.0) / 100.0; else d["timestamp"] = nullptr;
  // Extra fields, ignored by the server
  d["v"] = 1;
  d["node_id"] = NODE_ID;
  d["location"] = LOCATION;
  d["event"] = LABELS[r.top];
  JsonObject sc = d.createNestedObject("scores");
  for (int k = 0; k < 3; k++) sc[LABELS[k]] = r3(r.scores[k]);
  d["severity"] = (r.top == GUNSHOT) ? "critical" : "high";
  d["dsp_ms"] = r2(r.dsp_ms);
  d["inference_ms"] = r2(r.nn_ms);
  d["model"] = MODEL_NAME;
  if (ms) { d["ts"] = iso; d["ts_ms"] = ms; } else { d["ts"] = nullptr; d["ts_ms"] = nullptr; }
  d["uptime_ms"] = millis();
  d["seq"] = g_seq;
  d["source"] = "wokwi-sim";
  d["sim_truth"] = truth;                     // drop this field on real hardware
  if (d.overflowed()) Serial.println("WARN: event JSON truncated");
  char out[768]; size_t n = serializeJson(d, out);
  bool ok = mqtt.connected() && mqtt.publish(TOPIC_EVENT, (const uint8_t *)out, n, false);
  Serial.printf("MQTT %s %s\n  %s\n", ok ? "->" : "(not sent)", TOPIC_EVENT, out);
}

static void publish_heartbeat() {
  StaticJsonDocument<512> d;
  d["v"] = 1; d["node_id"] = NODE_ID; d["uptime_ms"] = millis();
  d["rssi"] = WiFi.RSSI(); d["model"] = MODEL_NAME;
  d["last_inference_ms"] = r2(g_last_infer_ms);
  JsonObject st = d.createNestedObject("stats");
  st["windows"] = g_windows; st["alerts"] = g_alerts;
  st["false_alarms"] = g_false_alarms; st["missed"] = g_missed;
  uint64_t ms = epoch_ms(); if (ms) d["ts_ms"] = ms;
  char out[512]; size_t n = serializeJson(d, out);
  if (mqtt.connected()) mqtt.publish(TOPIC_HEARTBEAT, (const uint8_t *)out, n, false);
}

// ---------------------------------------------------------- local alarm ---
static void local_alarm(int label) {
  digitalWrite(PIN_LED_ALERT, HIGH);
  g_alert_led_off = millis() + 3000;
  if (label == GUNSHOT) {                     // fast high beeps
    for (int i = 0; i < 3; i++) { tone(PIN_BUZZER, 2500, 120); delay(180); }
  } else {                                    // one long lower tone
    tone(PIN_BUZZER, 1200, 600); delay(650);
  }
  noTone(PIN_BUZZER);
}

// ------------------------------------------------------------- pipeline ---
static float noise_level() {
  // pot 0..4095 -> background amplitude 0.005..0.20 of full scale
  return 0.005f + 0.195f * analogRead(PIN_NOISE_POT) / 4095.0f;
}

static void run_window(Label truth) {
  const float bg = noise_level();
  synth_window(truth, bg, g_seed);
  g_seed = g_seed * 101 + 7;

  Inference r;
  uint32_t t0 = micros();
  if (!classify(r)) { Serial.println("classifier error"); return; }
  g_last_infer_ms = (micros() - t0) / 1000.0f;

  r.top = 0;
  for (int k = 1; k < 3; k++) if (r.scores[k] > r.scores[r.top]) r.top = k;
  g_windows++;

  const bool threat = r.top != BACKGROUND && r.scores[r.top] >= ALERT_THRESHOLD;
  const bool cooled = millis() - g_last_alert_ms >= ALERT_COOLDOWN_MS || g_alerts == 0;

  digitalWrite(PIN_LED_STATUS, LOW); delay(40); digitalWrite(PIN_LED_STATUS, mqtt.connected());

  Serial.printf("CSV,%lu,%s,%s,%.3f,%.3f,%.3f,%.3f,%.2f\n", (unsigned long)g_windows,
                LABELS[truth], threat ? LABELS[r.top] : "background", r.scores[0], r.scores[1],
                r.scores[2], bg, g_last_infer_ms);

  if (threat && truth == BACKGROUND) g_false_alarms++;
  if (!threat && truth != BACKGROUND) g_missed++;

  if (threat && cooled) {
    g_alerts++; g_seq++; g_last_alert_ms = millis();
    publish_event(r, LABELS[truth]);
    local_alarm(r.top);
  }
}

static bool pressed(int pin) {
  if (digitalRead(pin) == LOW) {
    delay(25);
    if (digitalRead(pin) == LOW) { while (digitalRead(pin) == LOW) delay(5); return true; }
  }
  return false;
}

// ------------------------------------------------------------ setup/loop ---
void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(PIN_BTN_GUNSHOT, INPUT_PULLUP);
  pinMode(PIN_BTN_SCREAM, INPUT_PULLUP);
  pinMode(PIN_BTN_BACKGROUND, INPUT_PULLUP);
  pinMode(PIN_LED_ALERT, OUTPUT);
  pinMode(PIN_LED_STATUS, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  analogReadResolution(12);

  snprintf(TOPIC_EVENT, sizeof TOPIC_EVENT, "soundguard/cheick-alberic/events");
  snprintf(TOPIC_STATUS, sizeof TOPIC_STATUS, "soundguard/cheick-alberic/%s/status", NODE_ID);
  snprintf(TOPIC_HEARTBEAT, sizeof TOPIC_HEARTBEAT, "soundguard/cheick-alberic/%s/heartbeat", NODE_ID);

  Serial.println("\nCEN4100 acoustic threat node");
  Serial.printf("model=%s threshold=%.2f\n", MODEL_NAME, ALERT_THRESHOLD);
  Serial.println("Buttons: red=gunshot, yellow=scream, blue=background. Pot = room noise.");
  Serial.println("CSV,window,truth,pred,p_background,p_gunshot,p_scream,noise,infer_ms");

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(768);
  mqtt.setKeepAlive(30);
  wifi_connect();
  mqtt_connect();
  digitalWrite(PIN_LED_STATUS, mqtt.connected());
}

void loop() {
  static uint32_t last_reconnect = 0;
  if ((WiFi.status() != WL_CONNECTED || !mqtt.connected()) && millis() - last_reconnect > 5000) {
    last_reconnect = millis();
    wifi_connect();
    mqtt_connect();
    digitalWrite(PIN_LED_STATUS, mqtt.connected());
  }
  mqtt.loop();

  if (pressed(PIN_BTN_GUNSHOT))    run_window(GUNSHOT);
  if (pressed(PIN_BTN_SCREAM))     run_window(SCREAM);
  if (pressed(PIN_BTN_BACKGROUND)) run_window(BACKGROUND);

  if (millis() - g_last_idle_ms >= IDLE_PERIOD_MS) {   // continuous-listening self test
    g_last_idle_ms = millis();
    run_window(BACKGROUND);
  }
  if (millis() - g_last_hb_ms >= HEARTBEAT_MS) {
    g_last_hb_ms = millis();
    publish_heartbeat();
  }
  if (g_alert_led_off && millis() > g_alert_led_off) {
    digitalWrite(PIN_LED_ALERT, LOW);
    g_alert_led_off = 0;
  }
  delay(10);
}
