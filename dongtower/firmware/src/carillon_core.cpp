#include "carillon_core.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace tower {

// ---------------------------------------------------------------- config
uint32_t Core::crc32(const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) {
    c ^= p[i];
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}

static uint32_t configCrc(const Config& c) { return Core::crc32(&c, offsetof(Config, crc)); }

void Core::defaults(Config& c) {
  memset(&c, 0, sizeof(c));
  c.magic = CONFIG_MAGIC;
  c.version = CONFIG_VERSION;
  c.enabled = 1;
  for (int i = 0; i < NUM_WIRES; i++) {
    c.pulse_ms[i] = DEFAULT_PULSE_MS;
    c.rearm_ms[i] = DEFAULT_REARM_MS;
  }
  c.crc = configCrc(c);
}

static uint16_t clampU16(uint16_t v, uint16_t lo, uint16_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

bool Core::clampConfig(Config& c) {
  bool changed = false;
  for (int i = 0; i < NUM_WIRES; i++) {
    uint16_t p = clampU16(c.pulse_ms[i], PULSE_FLOOR_MS, PULSE_CEIL_MS);
    uint16_t r = clampU16(c.rearm_ms[i], REARM_FLOOR_MS, REARM_CEIL_MS);
    changed |= (p != c.pulse_ms[i]) || (r != c.rearm_ms[i]);
    c.pulse_ms[i] = p;
    c.rearm_ms[i] = r;
  }
  for (int n = 0; n < 128; n++)
    if (c.midi_map[n] > NUM_WIRES) { c.midi_map[n] = 0; changed = true; }
  if (c.enabled > 1) { c.enabled = 1; changed = true; }
  return changed;
}

// ---------------------------------------------------------------- lifecycle
void Core::begin() {
  for (int w = 1; w <= NUM_WIRES; w++) {
    hal_.setLine(w, false);
    active_[w] = false;   // struck_ is kept, so LOAD can't skip a re-arm wait
  }
  Config c;
  bool ok = hal_.loadConfig(c) && c.magic == CONFIG_MAGIC && c.version == CONFIG_VERSION &&
            c.crc == configCrc(c);
  if (ok) {
    cfg_ = c;
    if (clampConfig(cfg_)) reply("CFG stored values were outside the ceilings and were clamped");
  } else {
    defaults(cfg_);
    reply("CFG no valid stored config, using defaults");
  }
  reply("READY %s wires=%d", FW_VERSION, NUM_WIRES);
}

void Core::tick() {
  uint32_t now = hal_.micros();
  for (int w = 1; w <= NUM_WIRES; w++) {
    if (!active_[w]) continue;
    uint32_t held = now - start_us_[w];
    if (held >= (uint32_t)PULSE_CEIL_MS * 1000u + 1000u) {
      release(w);
      stats_.guard_trips++;
      reply("GUARD %d held %lu ms", w, (unsigned long)(held / 1000));
    } else if (held >= pulse_us_[w]) {
      release(w);
    }
  }
}

void Core::release(int wire) {
  hal_.setLine(wire, false);
  active_[wire] = false;
}

void Core::panic() {
  for (int w = 1; w <= NUM_WIRES; w++) release(w);
}

// ---------------------------------------------------------------- strikes
Drop Core::fire(int wire, uint16_t pulse_ms, uint16_t rearm_ms, bool test) {
  if (wire < 1 || wire > NUM_WIRES) return Drop::BAD_WIRE;
  if (!cfg_.enabled) return Drop::DISABLED;
  if (active_[wire]) return Drop::BUSY;
  pulse_ms = clampU16(pulse_ms, PULSE_FLOOR_MS, PULSE_CEIL_MS);
  uint16_t need = test ? REARM_FLOOR_MS : rearm_ms;
  if (need < REARM_FLOOR_MS) need = REARM_FLOOR_MS;
  if (need < pulse_ms + MIN_RELEASE_MS) need = pulse_ms + MIN_RELEASE_MS;
  uint32_t now = hal_.micros();
  if (struck_[wire] && (now - start_us_[wire]) < (uint32_t)need * 1000u) return Drop::REARM;
  start_us_[wire] = now;
  pulse_us_[wire] = (uint32_t)pulse_ms * 1000u;
  struck_[wire] = true;
  active_[wire] = true;
  hal_.setLine(wire, true);
  hal_.activity();
  stats_.strikes++;
  return Drop::NONE;
}

Drop Core::strike(int wire) {
  if (wire < 1 || wire > NUM_WIRES) { reportDrop(wire, Drop::BAD_WIRE); return Drop::BAD_WIRE; }
  Drop d = fire(wire, cfg_.pulse_ms[wire - 1], cfg_.rearm_ms[wire - 1], false);
  reportDrop(wire, d);
  return d;
}

Drop Core::testStrike(int wire, int pulse_ms) {
  if (pulse_ms < 0) pulse_ms = 0;
  if (pulse_ms > 65535) pulse_ms = 65535;
  Drop d = fire(wire, (uint16_t)pulse_ms, 0, true);
  reportDrop(wire, d);
  return d;
}

void Core::reportDrop(int wire, Drop why) {
  const char* r = nullptr;
  switch (why) {
    case Drop::NONE: return;
    case Drop::DISABLED: r = "disabled"; stats_.drop_disabled++; break;
    case Drop::BAD_WIRE: r = "bad_wire"; break;
    case Drop::REARM: r = "rearm"; stats_.drop_rearm++; break;
    case Drop::BUSY: r = "busy"; stats_.drop_busy++; break;
  }
  reply("DROP %d %s", wire, r);
}

// ---------------------------------------------------------------- MIDI
void Core::midiNoteOn(uint8_t channel, uint8_t note, uint8_t velocity) {
  if (velocity == 0) return;  // note-off; a tine has no "hold"
  if (channel == RAW_WIRE_CHANNEL) {
    strike(note);
  } else if (note < 128 && cfg_.midi_map[note]) {
    strike(cfg_.midi_map[note]);
  } else {
    reply("DROP note %u unmapped", (unsigned)note);
  }
}

void Core::midiControl(uint8_t, uint8_t control, uint8_t) {
  if (control == 120 || control == 123) panic();  // all sound off / all notes off
}

// ---------------------------------------------------------------- serial
void Core::reply(const char* fmt, ...) {
  char buf[200];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  hal_.println(buf);
}

void Core::printConfig() {
  char buf[200];
  reply("CFG version %s", FW_VERSION);
  reply("CFG enabled %d", cfg_.enabled);
  reply("CFG ceilings pulse %u-%u rearm %u-%u release %u", PULSE_FLOOR_MS, PULSE_CEIL_MS,
        REARM_FLOOR_MS, REARM_CEIL_MS, MIN_RELEASE_MS);
  const uint16_t* arrs[2] = {cfg_.pulse_ms, cfg_.rearm_ms};
  const char* names[2] = {"pulse", "rearm"};
  for (int a = 0; a < 2; a++) {
    int n = snprintf(buf, sizeof buf, "CFG %s", names[a]);
    for (int i = 0; i < NUM_WIRES && n < (int)sizeof buf - 8; i++)
      n += snprintf(buf + n, sizeof buf - n, " %u", arrs[a][i]);
    hal_.println(buf);
  }
  int n = snprintf(buf, sizeof buf, "CFG map");
  for (int note = 0; note < 128; note++) {
    if (!cfg_.midi_map[note]) continue;
    if (n > (int)sizeof buf - 10) { hal_.println(buf); n = snprintf(buf, sizeof buf, "CFG map"); }
    n += snprintf(buf + n, sizeof buf - n, " %d:%u", note, cfg_.midi_map[note]);
  }
  hal_.println(buf);
  hal_.println("END");
}

static int tokenize(char* s, char* tok[], int max) {
  int n = 0;
  while (*s && n < max) {
    while (*s == ' ' || *s == '\t' || *s == '\r') s++;
    if (!*s) break;
    tok[n++] = s;
    while (*s && *s != ' ' && *s != '\t' && *s != '\r') { *s = (char)toupper((unsigned char)*s); s++; }
    if (*s) *s++ = 0;
  }
  return n;
}

static bool parseInt(const char* s, long& out) {
  if (!s || !*s) return false;
  char* end;
  out = strtol(s, &end, 10);
  return *end == 0;
}

void Core::handleLine(const char* line) {
  char buf[160];
  strncpy(buf, line, sizeof buf - 1);
  buf[sizeof buf - 1] = 0;
  char* t[8];
  int n = tokenize(buf, t, 8);
  if (n == 0) return;
  long a = 0, b = 0;
  const char* c = t[0];

  if (!strcmp(c, "S") && n == 2 && parseInt(t[1], a)) {
    strike((int)a);                         // silent on success, DROP on refusal
  } else if (!strcmp(c, "T") && n == 3 && parseInt(t[1], a) && parseInt(t[2], b)) {
    testStrike((int)a, (int)b);
  } else if (!strcmp(c, "PING")) {
    reply("PONG %s wires=%d", FW_VERSION, NUM_WIRES);
  } else if (!strcmp(c, "PANIC")) {
    panic();
    reply("OK panic");
  } else if (!strcmp(c, "ENABLE") && n == 2 && parseInt(t[1], a)) {
    cfg_.enabled = a ? 1 : 0;
    if (!cfg_.enabled) panic();
    reply("OK enabled %d", cfg_.enabled);
  } else if ((!strcmp(c, "PULSE") || !strcmp(c, "REARM")) && n == 3 && parseInt(t[2], b)) {
    bool pulse = !strcmp(c, "PULSE");
    uint16_t lo = pulse ? PULSE_FLOOR_MS : REARM_FLOOR_MS, hi = pulse ? PULSE_CEIL_MS : REARM_CEIL_MS;
    uint16_t v = (uint16_t)(b < lo ? lo : (b > hi ? hi : b));
    const char* note = (v != b) ? " clamped" : "";
    uint16_t* arr = pulse ? cfg_.pulse_ms : cfg_.rearm_ms;
    if (!strcmp(t[1], "*")) {
      for (int i = 0; i < NUM_WIRES; i++) arr[i] = v;
      reply("OK %s * %u%s", pulse ? "pulse" : "rearm", v, note);
    } else if (parseInt(t[1], a) && a >= 1 && a <= NUM_WIRES) {
      arr[a - 1] = v;
      reply("OK %s %ld %u%s", pulse ? "pulse" : "rearm", a, v, note);
    } else {
      reply("ERR bad wire");
    }
  } else if (!strcmp(c, "MAP") && n == 2 && !strcmp(t[1], "CLEAR")) {
    memset(cfg_.midi_map, 0, sizeof cfg_.midi_map);
    reply("OK map cleared");
  } else if (!strcmp(c, "MAP") && n == 3 && parseInt(t[1], a) && parseInt(t[2], b)) {
    if (a < 0 || a > 127 || b < 0 || b > NUM_WIRES) { reply("ERR map range"); return; }
    cfg_.midi_map[a] = (uint8_t)b;
    reply("OK map %ld %ld", a, b);
  } else if (!strcmp(c, "GET")) {
    printConfig();
  } else if (!strcmp(c, "STATS")) {
    reply("STATS strikes %lu drop_rearm %lu drop_disabled %lu drop_busy %lu guard %lu",
          (unsigned long)stats_.strikes, (unsigned long)stats_.drop_rearm,
          (unsigned long)stats_.drop_disabled, (unsigned long)stats_.drop_busy,
          (unsigned long)stats_.guard_trips);
  } else if (!strcmp(c, "SAVE")) {
    cfg_.crc = configCrc(cfg_);
    hal_.saveConfig(cfg_);
    reply("OK saved");
  } else if (!strcmp(c, "LOAD")) {
    begin();
  } else if (!strcmp(c, "DEFAULTS")) {
    panic();
    defaults(cfg_);
    reply("OK defaults (not saved)");
  } else {
    reply("ERR unknown command: %s", c);
  }
}

}  // namespace tower
