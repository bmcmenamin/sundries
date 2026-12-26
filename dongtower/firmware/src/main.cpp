// Teensy 4.1 carillon controller.
//
// Build with USB type "Serial + MIDI" (PlatformIO: see platformio.ini;
// Arduino IDE: Tools > USB Type > Serial + MIDI).
//
//   USB MIDI   ch 1-15: note -> wire via the MAP table (the Pi pushes it from the profile)
//              ch 16:   note number = wire number (1-25)
//              CC 120/123 on any channel: release everything
//   USB serial text commands, one per line -- see PROTOCOL.md
//
// WIRE_PINS was measured on the relay board; re-measure (make bench) if it is rewired.
// WIRE_PINS[i] is the Teensy pin driving the relay input for ribbon wire i+1.
// Outputs go to relay modules (the note lines drive solenoids at ~0.2-0.35 A; the optocouplers
// could not carry that). Most modules trigger on a LOW input, and a 3.3 V "high" can leave a
// 5 V module partly on, so "on" drives the pin LOW and "off" releases it (input, high-Z).
// Set RELAY_OPEN_DRAIN to 0 for a module that wants a driven HIGH/LOW instead (ACTIVE_HIGH below).

#include <Arduino.h>
#include <EEPROM.h>

#include "carillon_core.h"

#if __has_include(<Watchdog_t4.h>)
#include <Watchdog_t4.h>
#define HAVE_WDT 1
WDT_T4<WDT1> wdt;
#else
#define HAVE_WDT 0
#warning "Watchdog_t4 not found: building without hardware watchdog"
#endif

// Measured with the relay modules and the bench firmware (2026-12-24).
static const uint8_t WIRE_PINS[tower::NUM_WIRES] = {
    34, 22, 35, 21, 36, 23, 37, 31, 38, 30, 39, 29, 40,  // wires 1-13
    28, 41, 27, 16, 25, 17, 26, 18, 24, 19, 7, 20        // wires 14-25
};
#define RELAY_OPEN_DRAIN 1   // keep the same as bench/main.cpp
#define ACTIVE_HIGH 0        // only used when RELAY_OPEN_DRAIN is 0
static const uint8_t LED_PIN = 13;
static const int EEPROM_ADDR = 0;

static void drive(uint8_t pin, bool on) {
#if RELAY_OPEN_DRAIN
  if (on) {
    digitalWriteFast(pin, LOW);   // level first, so the pin never pulses high
    pinMode(pin, OUTPUT);
  } else {
    pinMode(pin, INPUT);
  }
#else
  digitalWriteFast(pin, (on == ACTIVE_HIGH) ? HIGH : LOW);
  pinMode(pin, OUTPUT);
#endif
}

class TeensyHal : public tower::Hal {
 public:
  void setLine(int wire, bool active) override { drive(WIRE_PINS[wire - 1], active); }
  uint32_t micros() override { return ::micros(); }
  void println(const char* s) override {
    if (Serial) Serial.println(s);   // don't block if nobody is listening
  }
  bool loadConfig(tower::Config& c) override {
    EEPROM.get(EEPROM_ADDR, c);
    return true;  // Core checks magic/version/CRC
  }
  void saveConfig(const tower::Config& c) override { EEPROM.put(EEPROM_ADDR, c); }
  void activity() override { led_until = millis() + 30; digitalWriteFast(LED_PIN, HIGH); }
  uint32_t led_until = 0;
};

static TeensyHal hal;
static tower::Core core(hal);

static void onNoteOn(uint8_t ch, uint8_t note, uint8_t vel) { core.midiNoteOn(ch, note, vel); }
static void onControl(uint8_t ch, uint8_t cc, uint8_t v) { core.midiControl(ch, cc, v); }

void setup() {
  for (int i = 0; i < tower::NUM_WIRES; i++) drive(WIRE_PINS[i], false);   // all off at boot
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  usbMIDI.setHandleNoteOn(onNoteOn);
  usbMIDI.setHandleControlChange(onControl);
#if HAVE_WDT
  WDT_timings_t cfg;
  cfg.timeout = 1;  // seconds; loop() feeds it every pass
  wdt.begin(cfg);
#endif
  core.begin();
}

static char line[160];
static size_t len = 0;
static bool overflow = false;  // over-long line: discard it whole rather than run a truncated command

void loop() {
  while (usbMIDI.read()) {}
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[len] = 0;
      if (overflow) hal.println("ERR line too long");
      else core.handleLine(line);
      len = 0;
      overflow = false;
    } else if (len < sizeof line - 1) {
      line[len++] = c;
    } else {
      overflow = true;
    }
  }
  core.tick();
  if (hal.led_until && (int32_t)(millis() - hal.led_until) >= 0) {
    digitalWriteFast(LED_PIN, LOW);
    hal.led_until = 0;
  }
#if HAVE_WDT
  wdt.feed();
#endif
}
