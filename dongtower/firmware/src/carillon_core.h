// Carillon controller core: everything except the hardware.
//
// Portable C++ (no Arduino headers) so it can be compiled and unit-tested on
// a PC. The Teensy sketch (main.cpp) only supplies a Hal: drive a line, read
// the clock, print a line, load/save config.
//
// Safety model
//   * Ceilings below are compile-time. Runtime settings are clamped into them,
//     so a bad config (or a bug on the Pi) can never hold a line grounded for
//     long or hammer a solenoid faster than the floor.
//   * A line can't stay active longer than PULSE_CEIL_MS even if the normal
//     release path somehow fails (guard trip, reported as GUARD).
//   * Refused strikes are never silent: each one prints a DROP line.
//   * Lines are inactive on boot and on PANIC; the sketch adds a hardware
//     watchdog so a hung CPU resets (pins go high-impedance = lines idle).
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace tower {

constexpr int NUM_WIRES = 25;
constexpr const char* FW_VERSION = "carillon-fw 1";

// ---- hard ceilings (change only by reflashing) ---------------------------
constexpr uint16_t PULSE_FLOOR_MS = 1;
constexpr uint16_t PULSE_CEIL_MS = 100;      // never hold a line grounded longer
constexpr uint16_t REARM_FLOOR_MS = 20;      // never re-strike one wire faster
constexpr uint16_t REARM_CEIL_MS = 5000;
constexpr uint16_t MIN_RELEASE_MS = 5;       // line must be released this long between strikes

// ---- defaults for a fresh / corrupt config --------------------------------
constexpr uint16_t DEFAULT_PULSE_MS = 40;
constexpr uint16_t DEFAULT_REARM_MS = 250;

constexpr uint8_t RAW_WIRE_CHANNEL = 16;     // MIDI ch 16: note number = wire number

struct Config {
  uint32_t magic;
  uint16_t version;
  uint8_t enabled;
  uint8_t _pad;
  uint16_t pulse_ms[NUM_WIRES];
  uint16_t rearm_ms[NUM_WIRES];
  uint8_t midi_map[128];   // MIDI note (ch 1-15) -> wire 1..25, 0 = unmapped
  uint32_t crc;
};

constexpr uint32_t CONFIG_MAGIC = 0x43415231;  // "CAR1"
constexpr uint16_t CONFIG_VERSION = 1;

class Hal {
 public:
  virtual ~Hal() {}
  virtual void setLine(int wire, bool active) = 0;    // wire 1..25
  virtual uint32_t micros() = 0;                       // wraps; only differences are used
  virtual void println(const char* s) = 0;
  virtual bool loadConfig(Config& c) = 0;             // false if nothing stored
  virtual void saveConfig(const Config& c) = 0;
  virtual void activity() {}                           // e.g. blink an LED
};

enum class Drop : uint8_t { NONE, DISABLED, BAD_WIRE, REARM, BUSY };

struct Stats {
  uint32_t strikes = 0, drop_rearm = 0, drop_disabled = 0, drop_busy = 0, guard_trips = 0;
};

class Core {
 public:
  explicit Core(Hal& hal) : hal_(hal) {}

  void begin();
  void tick();                                   // call every loop()

  // Normal strike: configured pulse and re-arm for this wire.
  Drop strike(int wire);
  // Test strike: explicit pulse; only the hard re-arm floor applies.
  Drop testStrike(int wire, int pulse_ms);
  void panic();

  void handleLine(const char* line);             // one serial command, no newline
  void midiNoteOn(uint8_t channel, uint8_t note, uint8_t velocity);
  void midiControl(uint8_t channel, uint8_t control, uint8_t value);

  const Config& config() const { return cfg_; }
  const Stats& stats() const { return stats_; }
  bool isActive(int wire) const { return active_[wire]; }

  static uint32_t crc32(const void* data, size_t len);
  static void defaults(Config& c);
  static bool clampConfig(Config& c);            // returns true if anything changed

 private:
  Drop fire(int wire, uint16_t pulse_ms, uint16_t rearm_ms, bool test);
  void release(int wire);
  void reportDrop(int wire, Drop why);
  void printConfig();
  void reply(const char* fmt, ...);

  Hal& hal_;
  Config cfg_{};
  Stats stats_{};
  bool active_[NUM_WIRES + 1] = {};
  bool struck_[NUM_WIRES + 1] = {};
  uint32_t start_us_[NUM_WIRES + 1] = {};
  uint32_t pulse_us_[NUM_WIRES + 1] = {};
};

}  // namespace tower
