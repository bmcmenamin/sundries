"""Web control panel + JSON API for the tower. Plain HTTP on the local network.

  GET  /                          the control page
  GET  /api/status                teensy, clock, now playing, queue, history, profile, firmware events
  POST /api/stop | /api/skip | /api/panic
  POST /api/queue                 {"song": name, "front": false, "source": "web"}
  POST /api/queue/random          {"source": "phone"}: a playable song not queued or played lately
  DEL  /api/queue/<id>
  GET  /api/songs                 songs in <data>/songs (copy files there; there is no upload)
  GET  /api/songs/<name>          full validation report
  GET  /api/schedules             POST {"song", "at": "2026-12-24T18:00"}  (one-time only)
  DEL  /api/schedules/<id>
  POST /api/test/start            {"lead_in_s": 10}  plays the test sequence next
  POST /api/test/upload           multipart "file" -> {"id"}; analysis runs in the background
  GET  /api/test/<id>             analysis state + report
  POST /api/test/<id>/adopt       make that profile current and push it to the Teensy
  GET  /api/tests                 every past test (kept across restarts), newest first
  GET  /api/tests/<name>          one test's results, structured for display, plus changes vs the previous test
  POST /api/tests/<name>/adopt    use that test's profile
  GET  /api/songs/<name>/preview.wav   the song as the tower will play it, in resynthesized tower sound
  GET  /api/soundbank/<current|test>.sf2 | .sfz.zip   tower sounds for MIDI software
  POST /api/teensy/push           re-send the current profile's settings to the Teensy
  GET  /library                   the library spreadsheet page
  GET  /api/library               every song's artist / title / version / filename
  GET  /api/library/search?q=     up to 20 matches (all words, any order), each with its tower status
  POST /api/library/refresh       rescan the songs folder -> {added, removed}
  PUT  /api/library/<filename>    {"artist", "title", "version", "filename"}: edit; a new filename renames the file
  GET  /api/bench                 pins and which are on (409 unless the bench firmware is flashed)
  POST /api/bench                 {"pin": 5, "on": true} or {"all": false}: hold Teensy pins on, for wiring tests
"""
from __future__ import annotations

import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from . import NUM_WIRES
from .bench import Bench, BenchUnavailable
from .station import Station


def create_app(station: Station) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024   # long phone recordings
    st = station
    bench = Bench(st.link)

    def err(msg, code=400):
        return jsonify({"error": str(msg)}), code

    @app.get("/")
    def index():
        return (Path(__file__).parent / "static" / "index.html").read_text(), 200, \
            {"Content-Type": "text/html; charset=utf-8"}

    @app.get("/api/status")
    def status():
        link = st.link
        return jsonify({
            **st.player.status(),
            "teensy": {"connected": link.connected, "version": link.version},
            "https_port": app.config.get("HTTPS_PORT"),
            "clock_synced": st.check_clock(),
            "time": time.strftime("%a %H:%M:%S"),
            "profile": st.profile_summary(),
            "events": [{"t": time.strftime("%H:%M:%S", time.localtime(t)), "line": l}
                       for t, l in list(link.events)[-15:]][::-1],
        })

    @app.post("/api/stop")
    def stop():
        st.player.stop(); return jsonify(ok=True)

    @app.post("/api/skip")
    def skip():
        st.player.skip(); return jsonify(ok=True)

    @app.post("/api/panic")
    def panic():
        st.player.stop(); st.link.panic(); return jsonify(ok=True)

    @app.post("/api/queue")
    def enqueue():
        d = request.get_json(force=True, silent=True) or {}
        try:
            item = st.song_item(d["song"], source=d.get("source", "web"))
        except KeyError:
            return err("song is required")
        except FileNotFoundError:
            return err("no such song", 404)
        except ValueError as e:
            return err(e)
        st.player.enqueue(item, front=bool(d.get("front")))
        return jsonify(item.brief())

    @app.post("/api/queue/random")
    def enqueue_random():
        d = request.get_json(force=True, silent=True) or {}
        try:
            return jsonify(st.queue_random(source=d.get("source", "web")).brief())
        except LookupError as e:
            return err(e, 404)

    @app.delete("/api/queue/<int:item_id>")
    def dequeue(item_id):
        return jsonify(ok=st.player.remove(item_id))

    @app.get("/api/songs")
    def songs():
        return jsonify(st.songs())

    @app.get("/api/songs/<path:name>")
    def song(name):
        try:
            return jsonify(st.song_report(name))
        except FileNotFoundError:
            return err("no such song", 404)
        except Exception as e:
            return err(f"can't read {name}: {e}")

    @app.get("/api/schedules")
    def schedules():
        return jsonify(st.schedules())

    @app.post("/api/schedules")
    def add_schedule():
        d = request.get_json(force=True, silent=True) or {}
        try:
            return jsonify(st.add_schedule(d["song"], d["at"]))
        except KeyError:
            return err("song and at are required")
        except FileNotFoundError:
            return err("no such song", 404)
        except ValueError as e:
            return err(e)

    @app.delete("/api/schedules/<int:sid>")
    def delete_schedule(sid):
        st.delete_schedule(sid); return jsonify(ok=True)

    @app.post("/api/test/start")
    def test_start():
        d = request.get_json(force=True, silent=True) or {}
        item = st.test_item(float(d.get("lead_in_s", 10)))
        st.player.stop()                       # the test needs a quiet tower
        st.player.enqueue(item)
        return jsonify(item.brief())

    @app.post("/api/test/strike")
    def test_strike():
        """One test strike with an explicit pulse (the firmware still clamps it to its ceiling)."""
        d = request.get_json(force=True, silent=True) or {}
        try:
            wire, pulse = int(d["wire"]), int(d["pulse_ms"])
        except (KeyError, TypeError, ValueError):
            return err("wire and pulse_ms are required")
        if not (1 <= wire <= NUM_WIRES and 1 <= pulse <= 100):
            return err(f"wire must be 1-{NUM_WIRES} and pulse_ms 1-100")
        if st.player.status()["now_playing"]:
            return err("something is playing", 409)
        st.link.test_strike(wire, pulse)
        return jsonify(ok=True)

    @app.get("/api/debug/notes")
    def debug_notes():
        return jsonify(st.debug_notes())

    @app.post("/api/test/upload")
    def test_upload():
        f = request.files.get("file")
        if not f:
            return err("no file")
        return jsonify({"id": st.start_analysis(f.filename or "recording", f.read())})

    @app.get("/api/test/<int:aid>")
    def test_result(aid):
        a = st.analyses.get(aid)
        return jsonify(a) if a else err("no such analysis", 404)

    @app.post("/api/test/<int:aid>/adopt")
    def test_adopt(aid):
        a = st.analyses.get(aid)
        if not a or a.get("state") != "done":
            return err("analysis not finished")
        try:
            st.adopt_profile(st.dir / "profiles" / a["profile"])
        except Exception as e:
            return err(f"profile saved, but pushing it to the Teensy failed: {e}", 500)
        return jsonify(ok=True)

    @app.get("/api/tests")
    def tests():
        return jsonify(st.list_tests())

    @app.get("/api/tests/<name>")
    def test_detail(name):
        try:
            return jsonify(st.test_detail(name))
        except FileNotFoundError:
            return err("no such test", 404)

    @app.post("/api/tests/<name>/adopt")
    def test_adopt_by_name(name):
        try:
            st.adopt_test(name)
        except FileNotFoundError:
            return err("no such test", 404)
        except Exception as e:
            return err(f"profile saved, but pushing it to the Teensy failed: {e}", 500)
        return jsonify(ok=True)

    @app.get("/api/songs/<path:name>/preview.wav")
    def song_preview(name):
        try:
            return Response(st.preview(name), mimetype="audio/wav")
        except FileNotFoundError:
            return err("no such song", 404)
        except ValueError as e:
            return err(e)

    def _soundbank(which, kind, ext):
        try:
            f = st.soundbank(None if which == "current" else which, kind)
        except FileNotFoundError:
            return err("no such test", 404)
        return send_file(f, as_attachment=True, download_name=f"dongtower.{ext}")

    @app.get("/api/soundbank/<which>.sf2")
    def soundbank_sf2(which):
        """which = 'current' or a test name"""
        return _soundbank(which, "sf2", "sf2")

    @app.get("/api/soundbank/<which>.sfz.zip")
    def soundbank_sfz(which):
        return _soundbank(which, "sfz", "sfz.zip")

    @app.post("/api/teensy/push")
    def teensy_push():
        try:
            return jsonify({"replies": st.push_profile()})
        except Exception as e:
            return err(e, 500)

    @app.get("/library")
    def library_page():
        return (Path(__file__).parent / "static" / "library.html").read_text(), 200, \
            {"Content-Type": "text/html; charset=utf-8"}

    @app.get("/api/library")
    def library_rows():
        return jsonify(st.library.rows())

    @app.get("/api/library/search")
    def library_search():
        return jsonify(st.search_songs(request.args.get("q", ""), min(int(request.args.get("limit", 20)), 100)))

    @app.post("/api/library/refresh")
    def library_refresh():
        return jsonify(st.start_ingest()), 202

    @app.get("/api/library/refresh")
    def library_refresh_status():
        return jsonify(st.ingest_status())

    @app.put("/api/library/<filename>")
    def library_update(filename):
        d = request.get_json(force=True, silent=True) or {}
        try:
            version = d.get("version")
            st.update_song(filename, str(d.get("artist", "")), str(d.get("title", "")),
                           int(version) if version not in (None, "") else None,
                           str(d.get("filename", filename)))
            return jsonify(ok=True)
        except FileNotFoundError:
            return err("no such song", 404)
        except (ValueError, TypeError) as e:
            return err(e)

    @app.get("/api/bench")
    def bench_state():
        try:
            return jsonify(bench.state().to_json())
        except BenchUnavailable as e:
            return err(e, 409)

    @app.post("/api/bench")
    def bench_set():
        d = request.get_json(force=True, silent=True) or {}
        try:
            if "all" in d:
                return jsonify(bench.set_all(bool(d["all"])).to_json())
            return jsonify(bench.set_pin(int(d["pin"]), bool(d["on"])).to_json())
        except BenchUnavailable as e:
            return err(e, 409)
        except (KeyError, TypeError, ValueError) as e:
            return err(e)

    return app
