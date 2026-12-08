// Host-side tests for carillon_core: g++ -std=c++17 -I../src ../src/carillon_core.cpp test_core.cpp
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "carillon_core.h"

using namespace tower;

struct FakeHal : Hal {
  uint32_t now = 1000;
  bool line[NUM_WIRES + 1] = {};
  int toggles[NUM_WIRES + 1] = {};
  std::vector<std::string> out;
  bool have = false;
  Config stored{};
  void setLine(int w, bool a) override {
    if (line[w] != a) toggles[w]++;
    line[w] = a;
  }
  uint32_t micros() override { return now; }
  void println(const char* s) override { out.push_back(s); }
  bool loadConfig(Config& c) override { if (have) c = stored; return have; }
  void saveConfig(const Config& c) override { stored = c; have = true; }
  void ms(uint32_t m) { now += m * 1000; }
  bool saw(const char* prefix) {
    for (auto& s : out) if (s.rfind(prefix, 0) == 0) return true;
    return false;
  }
};

static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)

static void run(Core& core, FakeHal& h, uint32_t ms) {  // advance time in 1 ms loop() steps
  for (uint32_t i = 0; i < ms; i++) { h.ms(1); core.tick(); }
}

int main() {
  { // boot: defaults, all lines idle
    FakeHal h; Core c(h); c.begin();
    CHECK(h.saw("CFG no valid stored config"));
    CHECK(h.saw("READY"));
    for (int w = 1; w <= NUM_WIRES; w++) CHECK(!h.line[w]);
    CHECK(c.config().pulse_ms[0] == DEFAULT_PULSE_MS);
  }
  { // normal strike: line goes active for exactly the pulse, then releases
    FakeHal h; Core c(h); c.begin();
    c.handleLine("pulse 3 12");
    CHECK(c.strike(3) == Drop::NONE);
    CHECK(h.line[3]);
    run(c, h, 11); CHECK(h.line[3]);
    run(c, h, 1);  CHECK(!h.line[3]);
    CHECK(h.toggles[3] == 2);
  }
  { // re-arm: strike-start to strike-start
    FakeHal h; Core c(h); c.begin();
    c.handleLine("rearm 5 100");
    c.handleLine("pulse 5 10");
    CHECK(c.strike(5) == Drop::NONE);
    run(c, h, 99);
    CHECK(c.strike(5) == Drop::REARM);
    CHECK(h.saw("DROP 5 rearm"));
    run(c, h, 1);
    CHECK(c.strike(5) == Drop::NONE);
    CHECK(c.stats().drop_rearm == 1);
    // other wires unaffected
    CHECK(c.strike(6) == Drop::NONE);
  }
  { // re-arm can't be configured below pulse + release time
    FakeHal h; Core c(h); c.begin();
    c.handleLine("pulse 1 60");
    c.handleLine("rearm 1 20");
    c.strike(1);
    run(c, h, 64);
    CHECK(c.strike(1) == Drop::REARM);   // needs 60 + 5
    run(c, h, 1);
    CHECK(c.strike(1) == Drop::NONE);
  }
  { // ceilings: settings are clamped and say so
    FakeHal h; Core c(h); c.begin();
    c.handleLine("pulse * 5000");
    CHECK(h.saw("OK pulse * 100 clamped"));
    CHECK(c.config().pulse_ms[24] == PULSE_CEIL_MS);
    c.handleLine("rearm 2 1");
    CHECK(h.saw("OK rearm 2 20 clamped"));
    c.handleLine("pulse 26 10");
    CHECK(h.saw("ERR bad wire"));
  }
  { // test strike: explicit pulse, only the hard re-arm floor
    FakeHal h; Core c(h); c.begin();          // configured rearm is 250
    CHECK(c.testStrike(13, 20) == Drop::NONE);
    run(c, h, 20); CHECK(!h.line[13]);
    run(c, h, 4);
    CHECK(c.testStrike(13, 20) == Drop::REARM);  // 24 ms < 25 (20 pulse + 5 release)
    run(c, h, 6);
    CHECK(c.testStrike(13, 20) == Drop::NONE);   // 30 ms ok
    run(c, h, 30);
    CHECK(c.testStrike(13, 1) == Drop::NONE);    // floor is 20 ms
    run(c, h, 19);
    CHECK(c.testStrike(13, 1) == Drop::REARM);
    run(c, h, 1);
    CHECK(c.testStrike(13, 1) == Drop::NONE);
    c.handleLine("t 13 500");                     // clamps pulse to 100
    run(c, h, 25);
    c.handleLine("T 7 500");
    run(c, h, 99); CHECK(h.line[7]);
    run(c, h, 1);  CHECK(!h.line[7]);
  }
  { // guard: a line can never stay active past the ceiling, even if pulse state is corrupted
    FakeHal h; Core c(h); c.begin();
    c.strike(9);
    // simulate a bug: CPU stalls 300 ms without calling tick()
    h.ms(300);
    c.tick();
    CHECK(!h.line[9]);
    CHECK(h.saw("GUARD 9"));
    CHECK(c.stats().guard_trips == 1);
  }
  { // disable / panic
    FakeHal h; Core c(h); c.begin();
    c.strike(1); c.strike(2);
    c.handleLine("PANIC");
    CHECK(!h.line[1] && !h.line[2]);
    c.handleLine("enable 0");
    run(c, h, 300);
    CHECK(c.strike(4) == Drop::DISABLED);
    CHECK(h.saw("DROP 4 disabled"));
    c.handleLine("enable 1");
    CHECK(c.strike(4) == Drop::NONE);
  }
  { // MIDI: ch16 raw wire, mapped channels, unmapped notes reported, CC123 panic
    FakeHal h; Core c(h); c.begin();
    c.midiNoteOn(16, 7, 100);  CHECK(h.line[7]);
    c.handleLine("map 60 12");
    c.midiNoteOn(1, 60, 100);  CHECK(h.line[12]);
    c.midiNoteOn(1, 61, 100);  CHECK(h.saw("DROP note 61 unmapped"));
    c.midiNoteOn(1, 60, 0);    // note-off form: ignored
    c.midiControl(1, 123, 0);  CHECK(!h.line[7] && !h.line[12]);
    c.handleLine("map 60 99"); CHECK(h.saw("ERR map range"));
  }
  { // persistence: SAVE survives reboot; corrupt store -> defaults
    FakeHal h; Core c(h); c.begin();
    c.handleLine("pulse 4 17");
    c.handleLine("map 72 25");
    c.handleLine("save");
    Core c2(h); c2.begin();
    CHECK(c2.config().pulse_ms[3] == 17);
    CHECK(c2.config().midi_map[72] == 25);
    h.stored.pulse_ms[3] = 18;   // bit rot: CRC no longer matches
    h.out.clear();
    Core c3(h); c3.begin();
    CHECK(h.saw("CFG no valid stored config"));
    CHECK(c3.config().pulse_ms[3] == DEFAULT_PULSE_MS);
  }
  { // GET / STATS / junk input
    FakeHal h; Core c(h); c.begin();
    c.handleLine("get");
    CHECK(h.saw("CFG pulse 40 40"));
    CHECK(h.saw("CFG ceilings pulse 1-100 rearm 20-5000"));
    CHECK(h.saw("END"));
    c.handleLine("stats"); CHECK(h.saw("STATS strikes 0"));
    c.handleLine("bogus 1 2"); CHECK(h.saw("ERR unknown command: BOGUS"));
    c.handleLine("S abc");     CHECK(h.saw("ERR unknown command: S"));
    c.handleLine("");
    c.handleLine("S 0");       CHECK(h.saw("DROP 0 bad_wire"));
  }
  { // micros() wraparound (every ~71 min) doesn't break timing
    FakeHal h; Core c(h); c.begin();
    h.now = 0xFFFFFFFFu - 5000;  // 5 ms before wrap
    c.handleLine("pulse 2 10");
    c.strike(2);
    run(c, h, 9);  CHECK(h.line[2]);
    run(c, h, 1);  CHECK(!h.line[2]);
    run(c, h, 240);
    CHECK(c.strike(2) == Drop::NONE);
  }
  printf("%d/%d checks passed\n", checks - fails, checks);
  return fails ? 1 : 0;
}
