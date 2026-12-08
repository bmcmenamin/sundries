"""Web control panel + JSON API for the tower. Plain HTTP on the local network.

  GET  /                          the control page
  GET  /api/status                teensy, clock, now playing, queue, history, profile, firmware events
  POST /api/stop | /api/skip | /api/panic
  POST /api/queue                 {"song": name, "front": false, "source": "web"}
  DEL  /api/queue/<id>
  GET  /api/songs                 songs in <data>/songs (copy files there; there is no upload)
  GET  /api/songs/<name>          full validation report
  GET  /api/schedules             POST {"song", "at": "2026-12-24T18:00", "repeat": "once|daily"}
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
"""
from __future__ import annotations

import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from .station import Station


def create_app(station: Station) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024   # long phone recordings
    st = station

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
            return jsonify(st.add_schedule(d["song"], d["at"], d.get("repeat", "once")))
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

    return app
