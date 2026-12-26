// Bench firmware: hold outputs on so they can be found with a multimeter.
//
// NOT for the tower. It has no pulse limit -- keep the ribbon disconnected from
// the tower while this is flashed, and flash the real firmware afterwards.
//
// USB serial, one command per line. Every reply starts with OK (or ERR), the way the
// real firmware's do, so the Pi server can drive this too (the web page's pin bench).
//   PIN n    turn everything off, then turn Teensy pin n on   -> OK on n
//   SET n v  turn pin n on (v=1) or off (v=0), others as they were -> OK set n v
//   OFF      turn everything off                              -> OK off
//   ALL      turn every output on, for tracing the board      -> OK all
//   STATE    -> OK bench pins 0,1,2,... on 1,5   (on -  when none)
//   PING     -> PONG bench
// Outputs are also released when nothing has the serial port open.

#include <Arduino.h>

#define RELAY_OPEN_DRAIN 1  // keep these two the same as src/main.cpp
#define ACTIVE_HIGH 0
// The 32 pins wired to the four relay modules (8 channels each), in module order.
static const uint8_t PINS[] = {0,  1,  2,  3,  4,  5,  6,  7,
                               24, 25, 26, 27, 28, 29, 30, 31,
                               16, 17, 18, 19, 20, 21, 22, 23,
                               34, 35, 36, 37, 38, 39, 40, 41};
static const uint8_t LED_PIN = 13;  // lit while an output is on

static void drive(uint8_t pin, bool on) {
#if RELAY_OPEN_DRAIN
  if (on) {
    digitalWriteFast(pin, LOW);   // level first, so the pin never pulses high
    pinMode(pin, OUTPUT);
  } else {
    pinMode(pin, INPUT);          // released: a relay module's pull-up holds it off
  }
#else
  digitalWriteFast(pin, (on == ACTIVE_HIGH) ? HIGH : LOW);
  pinMode(pin, OUTPUT);
#endif
}

static bool isOn[sizeof PINS];

static void set(size_t i, bool on) {
  isOn[i] = on;
  drive(PINS[i], on);
}

static void updateLed() {
  bool any = false;
  for (bool b : isOn) any |= b;
  digitalWriteFast(LED_PIN, any ? HIGH : LOW);
}

static void allSet(bool on) {
  for (size_t i = 0; i < sizeof PINS; i++) set(i, on);
  updateLed();
}

static void allOff() { allSet(false); }

static int indexOf(long n) {
  for (size_t i = 0; i < sizeof PINS; i++)
    if (PINS[i] == n) return (int)i;
  return -1;
}

static void printState() {
  Serial.print("OK bench pins ");
  for (size_t i = 0; i < sizeof PINS; i++) Serial.printf(i ? ",%d" : "%d", PINS[i]);
  Serial.print(" on ");
  bool any = false;
  for (size_t i = 0; i < sizeof PINS; i++)
    if (isOn[i]) {
      Serial.printf(any ? ",%d" : "%d", PINS[i]);
      any = true;
    }
  Serial.println(any ? "" : "-");
}

static void handle(const char* line) {
  long n = 0, v = 0;
  if (!strcmp(line, "PING")) {
    Serial.println("PONG bench");
  } else if (!strcmp(line, "STATE")) {
    printState();
  } else if (!strcmp(line, "OFF")) {
    allOff();
    Serial.println("OK off");
  } else if (!strcmp(line, "ALL")) {
    allSet(true);
    Serial.println("OK all");
  } else if (sscanf(line, "PIN %ld", &n) == 1 && indexOf(n) >= 0) {
    allOff();
    set(indexOf(n), true);
    updateLed();
    Serial.printf("OK on %ld\n", n);
  } else if (sscanf(line, "SET %ld %ld", &n, &v) == 2 && indexOf(n) >= 0 && (v == 0 || v == 1)) {
    set(indexOf(n), v == 1);
    updateLed();
    Serial.printf("OK set %ld %ld\n", n, v);
  } else {
    Serial.println("ERR unknown command");
  }
}

void setup() {
  for (uint8_t pin : PINS) drive(pin, false);   // isOn[] starts all false
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
}

static char line[32];
static size_t len = 0;

void loop() {
  while (usbMIDI.read()) {}
  if (!Serial.dtr()) allOff();
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[len] = 0;
      handle(line);
      len = 0;
    } else if (c != '\r' && len < sizeof line - 1) {
      line[len++] = c;
    }
  }
}
