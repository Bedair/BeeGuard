#include <Arduino.h>
#include "ESP_I2S.h"

#define SAMPLE_RATE   (16000)
#define DATA_PIN      (GPIO_NUM_39)   // PDM_DATA
#define CLOCK_PIN     (GPIO_NUM_38)   // PDM_CLK

// Read in small chunks so we can print stats
static const int CHUNK_SAMPLES = 1024;
int16_t samples[CHUNK_SAMPLES];

I2SClass i2s;

static float compute_rms(const int16_t *x, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; i++) {
    double v = (double)x[i] / 32768.0;
    acc += v * v;
  }
  return (float)sqrt(acc / n);
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("BeeGuard - Mic sanity test");

  // Configure PDM mic pins
  i2s.setPinsPdmRx(CLOCK_PIN, DATA_PIN);

  // Start I2S in PDM RX mode
  if (!i2s.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                 I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("ERROR: Failed to initialize I2S PDM RX");
    while (1) delay(100);
  }

  Serial.println("I2S PDM RX initialized OK");
}

void loop() {
  size_t bytes_read = i2s.readBytes((char*)samples, sizeof(samples));
  if (bytes_read == 0) {
    Serial.println("WARN: readBytes returned 0");
    delay(10);
    return;
  }

  int n = bytes_read / sizeof(int16_t);

  int16_t mn = 32767, mx = -32768;
  for (int i = 0; i < n; i++) {
    if (samples[i] < mn) mn = samples[i];
    if (samples[i] > mx) mx = samples[i];
  }

  float rms = compute_rms(samples, n);

  Serial.print("n="); Serial.print(n);
  Serial.print(" min="); Serial.print(mn);
  Serial.print(" max="); Serial.print(mx);
  Serial.print(" rms="); Serial.println(rms, 4);

  delay(100);
}
