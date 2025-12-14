/*
  BeeGuard - Step 2 (LOCKED): PDM mic -> preprocess -> Edge Impulse inference (FLOAT model)

  Board: DFRobot ESP32-S3 AI (PDM mic)
    PDM_CLK  -> GPIO38
    PDM_DATA -> GPIO39

  Notes:
  - Uses DFRobot/ESP32 core ESP_I2S wrapper recordWAV() (reliable for this board)
  - WAV header (44 bytes) is skipped
  - The returned PCM appears biased / unsigned-like (all positive), so we:
      1) interpret samples as uint16_t
      2) subtract mean (DC removal)
      3) apply gain to reach target peak
  - Runs run_classifier() on a full 2s window (32000 samples @ 16 kHz)
*/

#include <Arduino.h>
#include "ESP_I2S.h"
#include <BeeGuard_inferencing.h>

// -------------------- Mic pins (DFRobot ESP32-S3 AI) --------------------
#define SAMPLE_RATE       (16000)
#define PDM_CLK_PIN       (GPIO_NUM_38)
#define PDM_DATA_PIN      (GPIO_NUM_39)

// -------------------- Recording / EI window --------------------
#define REC_TIME_SEC      (2)
#define WAV_HEADER_BYTES  (44)
#define EI_WINDOW_SAMPLES (EI_CLASSIFIER_RAW_SAMPLE_COUNT)  // expected 32000 for 2s@16k

// -------------------- Preprocess parameters --------------------
static const int   TARGET_PEAK = 12000;   // target max abs amplitude after normalization
static const float MAX_GAIN    = 60.0f;   // clamp gain to avoid crazy amplification

I2SClass i2s;
static int16_t ei_buffer[EI_WINDOW_SAMPLES];

// -------------------- EI callback --------------------
int ei_get_data(size_t offset, size_t length, float *out_ptr) {
  for (size_t i = 0; i < length; i++) {
    out_ptr[i] = (float)ei_buffer[offset + i] / 32768.0f;
  }
  return 0;
}

// -------------------- Debug stats --------------------
static void print_stats_u16(const char *tag, const uint16_t *x, size_t n) {
  uint16_t mn = 65535, mx = 0;
  uint32_t mean_acc = 0;
  for (size_t i = 0; i < n; i++) {
    uint16_t v = x[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    mean_acc += v;
  }
  float mean = (float)mean_acc / (float)n;

  Serial.print(tag);
  Serial.print(" min="); Serial.print(mn);
  Serial.print(" max="); Serial.print(mx);
  Serial.print(" mean="); Serial.println(mean, 2);
}

static void print_stats_i16(const char *tag, const int16_t *x, size_t n) {
  int16_t mn = 32767, mx = -32768;
  int32_t mean_acc = 0;
  double rms_acc = 0.0;

  for (size_t i = 0; i < n; i++) {
    int16_t v = x[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    mean_acc += v;
    double f = (double)v / 32768.0;
    rms_acc += f * f;
  }

  float mean = (float)mean_acc / (float)n;
  float rms  = (float)sqrt(rms_acc / (double)n);

  Serial.print(tag);
  Serial.print(" min="); Serial.print(mn);
  Serial.print(" max="); Serial.print(mx);
  Serial.print(" mean="); Serial.print(mean, 2);
  Serial.print(" rms="); Serial.println(rms, 4);
}

// -------------------- Preprocess: uint16 -> centered signed int16 + gain --------------------
static void preprocess_window_from_u16(const uint16_t *in_u16, int16_t *out_i16, size_t n,
                                       int target_peak, float max_gain) {
  // 1) mean of unsigned-looking signal
  uint32_t acc = 0;
  for (size_t i = 0; i < n; i++) acc += in_u16[i];
  float mean = (float)acc / (float)n;

  // 2) find peak after centering
  float peak = 0.0f;
  for (size_t i = 0; i < n; i++) {
    float v = (float)in_u16[i] - mean;
    float a = fabsf(v);
    if (a > peak) peak = a;
  }

  if (peak < 1.0f) {
    // basically constant / silence
    for (size_t i = 0; i < n; i++) out_i16[i] = 0;
    return;
  }

  // 3) gain
  float gain = (float)target_peak / peak;
  if (gain > max_gain) gain = max_gain;
  if (gain < 1.0f) gain = 1.0f;

  // 4) apply
  for (size_t i = 0; i < n; i++) {
    float v = ((float)in_u16[i] - mean) * gain;
    if (v > 32767.0f) v = 32767.0f;
    if (v < -32768.0f) v = -32768.0f;
    out_i16[i] = (int16_t)v;
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("BeeGuard - Step 2 (LOCKED): PDM mic -> EI inference (FLOAT model)");
  Serial.print("EI_CLASSIFIER_FREQUENCY: ");
  Serial.println(EI_CLASSIFIER_FREQUENCY);
  Serial.print("EI_WINDOW_SAMPLES: ");
  Serial.println(EI_WINDOW_SAMPLES);
  Serial.print("Labels: ");
  Serial.println(EI_CLASSIFIER_LABEL_COUNT);

  // Init PDM mic (DFRobot)
  i2s.setPinsPdmRx(PDM_CLK_PIN, PDM_DATA_PIN);

  if (!i2s.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                 I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("ERROR: Failed to initialize I2S PDM RX");
    while (1) delay(100);
  }

  Serial.println("I2S PDM RX OK. Recording 2s -> infer -> repeat");
}

void loop() {
  size_t wav_size = 0;

  // Record WAV (malloc'd buffer)
  uint8_t *wav_buffer = i2s.recordWAV(REC_TIME_SEC, &wav_size);
  if (!wav_buffer || wav_size <= WAV_HEADER_BYTES) {
    Serial.println("ERROR: recordWAV failed / too small");
    if (wav_buffer) free(wav_buffer);
    delay(200);
    return;
  }

  // PCM bytes start after header
  uint8_t *pcm_bytes = wav_buffer + WAV_HEADER_BYTES;
  size_t pcm_bytes_len = wav_size - WAV_HEADER_BYTES;

  // We read as uint16 (because raw values appear always positive)
  size_t needed_bytes = EI_WINDOW_SAMPLES * sizeof(uint16_t);
  if (pcm_bytes_len < needed_bytes) {
    Serial.print("WARN: PCM too short. got=");
    Serial.print(pcm_bytes_len);
    Serial.print(" need=");
    Serial.println(needed_bytes);
    free(wav_buffer);
    delay(200);
    return;
  }

  const uint16_t *u16_samples = (const uint16_t *)pcm_bytes;

  // Debug stats (optional but useful)
  print_stats_u16("RAW(u16)", u16_samples, EI_WINDOW_SAMPLES);

  // Preprocess into EI int16 buffer
  preprocess_window_from_u16(u16_samples, ei_buffer, EI_WINDOW_SAMPLES, TARGET_PEAK, MAX_GAIN);

  // Debug stats
  print_stats_i16("PROC(i16)", ei_buffer, EI_WINDOW_SAMPLES);

  // Build EI signal
  signal_t signal;
  signal.total_length = EI_WINDOW_SAMPLES;
  signal.get_data = &ei_get_data;

  // Run inference
  ei_impulse_result_t result = {0};
  EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);
  if (err != EI_IMPULSE_OK) {
    Serial.print("EI error: ");
    Serial.println(err);
    free(wav_buffer);
    delay(200);
    return;
  }

  Serial.println("---- BeeGuard inference ----");
  for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
    Serial.print(result.classification[ix].label);
    Serial.print(": ");
    Serial.println(result.classification[ix].value, 3);
  }
  Serial.println("----------------------------\n");

  // Free WAV buffer
  free(wav_buffer);

  // Small pause; recordWAV already blocks for 2s
  delay(50);
}
