// ESP32-S3, one IMU + one FSR400. Protocol: docs/protocol.md
const int FSR_PIN = 4;

struct __attribute__((packed)) Packet {
  uint8_t magic[2];
  uint8_t version, sensor_id;
  uint16_t seq;
  uint32_t t_us;
  float q[4];
  uint16_t force, crc;
};

uint16_t crc16(const uint8_t *d, size_t n) {
  uint16_t c = 0xFFFF;
  while (n--) {
    c ^= (uint16_t)(*d++) << 8;
    for (int i = 0; i < 8; i++) c = (c & 0x8000) ? (c << 1) ^ 0x1021 : c << 1;
  }
  return c;
}

void readImu(float q[4]) {
  // TODO: read your IMU module here
  q[0] = 1; q[1] = q[2] = q[3] = 0;
}

void setup() {
  Serial.begin(921600);
  analogReadResolution(12);
}

void loop() {
  static uint16_t seq = 0;
  static uint32_t next = micros();
  if ((int32_t)(micros() - next) < 0) return;
  next += 10000;  // 100 Hz
  Packet p = {{0xAA, 0x55}, 1, 0, seq++, micros(), {0}, 0, 0};
  float q[4];
  readImu(q);
  memcpy(p.q, q, sizeof q);
  p.force = analogRead(FSR_PIN);
  p.crc = crc16((uint8_t *)&p, sizeof p - 2);
  Serial.write((uint8_t *)&p, sizeof p);
}
