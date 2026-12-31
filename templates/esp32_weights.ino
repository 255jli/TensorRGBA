#include <Arduino.h>
#include <LittleFS.h>
#include <cstring>

bool visitFloat32Weights(const char *path) {
  File weights = LittleFS.open(path, FILE_READ);
  if (!weights) {
    Serial.printf("Cannot open %s\n", path);
    return false;
  }

  const size_t byteCount = weights.size();
  if (byteCount % sizeof(uint32_t) != 0) {
    Serial.println("Expected a raw file of little-endian float32 weights.");
    weights.close();
    return false;
  }

  uint8_t bytes[sizeof(uint32_t)];
  size_t index = 0;
  while (weights.read(bytes, sizeof(bytes)) == sizeof(bytes)) {
    const uint32_t bits =
        static_cast<uint32_t>(bytes[0]) |
        (static_cast<uint32_t>(bytes[1]) << 8) |
        (static_cast<uint32_t>(bytes[2]) << 16) |
        (static_cast<uint32_t>(bytes[3]) << 24);
    float weight;
    std::memcpy(&weight, &bits, sizeof(weight));

    // Replace with the model-specific layer/tensor loading logic.
    if (index == 0) {
      Serial.printf("First weight: %.7g\n", weight);
    }
    index++;
  }

  const bool complete = index * sizeof(uint32_t) == byteCount;
  weights.close();
  return complete;
}

void setup() {
  Serial.begin(115200);
  if (!LittleFS.begin()) {
    Serial.println("LittleFS mount failed.");
    return;
  }
  Serial.println("This sketch reads extracted weights; it does not decode PNG or run a model.");
  if (!visitFloat32Weights("/weights-f32.bin")) {
    Serial.println("Copy an extracted little-endian float32 file to LittleFS first.");
  }
}

void loop() {}
