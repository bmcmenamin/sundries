"""carillon command line.

  python -m carillon testseq    testseq.json
  python -m carillon default-profile profile.json [--base-midi 67]
  python -m carillon analyze    recording.m4a testseq.json profile.json
  python -m carillon arrange    song.mid [more.mid ...] [--out-dir dir/]   (thin a song down for the tower; run on your computer)
  python -m carillon fit        song.mid [more.mid ...] --profile profile.json [-o out.mid | --out-dir dir/]
  python -m carillon validate   song.mid [more.mid ...] --profile profile.json
  python -m carillon soundbank  profile.json dongtower.sf2 [--sfz folder/]
  python -m carillon render     song.mid preview.wav --profile profile.json
  python -m carillon serve      [--data ~/carillon-data] [--port 80] [--fake]
  python -m carillon simulate   testseq.json out.wav [--truth truth.json]   (fake tower, for testing)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def https_redirect(app, https_port, cert_path):
    """Plain HTTP: pages redirect to HTTPS. /api/* still answers on HTTP (for local
    scripts like the phone line), and /tower.crt hands out the certificate."""
    def wsgi(environ, start_response):
        path = environ.get("PATH_INFO", "/")
        if path.startswith("/api/"):
            return app(environ, start_response)
        if path == "/tower.crt":
            data = Path(cert_path).read_bytes()
            start_response("200 OK", [("Content-Type", "application/x-x509-ca-cert"),
                                      ("Content-Disposition", "attachment; filename=tower.crt"),
                                      ("Content-Length", str(len(data)))])
            return [data]
        host = (environ.get("HTTP_HOST") or environ.get("SERVER_NAME", "")).split(":")[0]
        port = "" if https_port == 443 else f":{https_port}"
        qs = environ.get("QUERY_STRING")
        start_response("301 Moved Permanently",
                       [("Location", f"https://{host}{port}{path}{'?' + qs if qs else ''}")])
        return [b""]
    return wsgi


def main(argv=None):
    ap = argparse.ArgumentParser(prog="carillon")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("testseq", help="write the fixed test sequence")
    a.add_argument("out")
    a.add_argument("--repeats", type=int, default=4)

    a = sub.add_parser("default-profile", help="assumed chromatic profile until a real test is done")
    a.add_argument("out")
    a.add_argument("--base-midi", type=int, default=67, help="MIDI note of wire 1 (67 = G4)")

    a = sub.add_parser("analyze", help="recording of the test sequence -> profile")
    a.add_argument("recording")
    a.add_argument("testseq")
    a.add_argument("profile_out")
    a.add_argument("--base-midi", type=int, help="MIDI note wire 1 should play; wires climb chromatically (67 = G4)")

    a = sub.add_parser("arrange", help="auto-arrange songs for a carillon: thin chords and fast repeats (see simplify.py)")
    a.add_argument("midi", nargs="+")
    a.add_argument("--out-dir", default="arranged", help="write <name>.mid files here (default: ./arranged)")

    a = sub.add_parser("fit", help="rewrite songs into new MIDI files the tower can play")
    a.add_argument("midi", nargs="+")
    a.add_argument("--profile", required=True)
    g = a.add_mutually_exclusive_group()
    g.add_argument("-o", "--out", help="output file (one input only)")
    g.add_argument("--out-dir", help="write <name>.auto-arranged.mid files here")
    a.add_argument("--transpose", type=int, help="use this transposition instead of searching")

    a = sub.add_parser("validate", help="check songs as written; changes nothing")
    a.add_argument("midi", nargs="+")
    a.add_argument("--profile", required=True)
    a.add_argument("--max-seconds", type=float)
    a.add_argument("--json", help="write all results as JSON")

    a = sub.add_parser("soundbank", help="tower sounds for MIDI software, from a profile")
    a.add_argument("profile")
    a.add_argument("out_sf2")
    a.add_argument("--sfz", help="also write an SFZ instrument + WAVs into this folder")

    a = sub.add_parser("render", help="render a song to WAV exactly as the tower will play it")
    a.add_argument("midi")
    a.add_argument("out_wav")
    a.add_argument("--profile", required=True)

    a = sub.add_parser("serve", help="run the Pi control server")
    a.add_argument("--data", default="~/carillon-data")
    a.add_argument("--base-midi", type=int, default=67, help="MIDI note wire 1 should play, for the tower test (67 = G4; ignored with --fake)")
    a.add_argument("--host", default="0.0.0.0")
    a.add_argument("--port", type=int, default=80)
    a.add_argument("--serial-port", help="default: find the Teensy automatically")
    a.add_argument("--fake", action="store_true", help="no hardware: simulated Teensy")
    a.add_argument("--https-port", type=int, default=443,
                   help="HTTPS port, needed for recording on the phone (0 = off)")

    a = sub.add_parser("simulate", help="render a fake tower recording")
    a.add_argument("testseq")
    a.add_argument("out_wav")
    a.add_argument("--truth")
    a.add_argument("--seed", type=int, default=1)

    args = ap.parse_args(argv)

    if args.cmd == "testseq":
        from . import testseq
        m = testseq.save(args.out, repeats=args.repeats)
        print(f"{len(m['events'])} strikes, {m['duration_s']:.0f}s -> {args.out}")

    elif args.cmd == "default-profile":
        from .profile import default_profile
        default_profile(args.base_midi).save(args.out)
        print(f"assumed profile -> {args.out}")

    elif args.cmd == "analyze":
        from .analyze import analyze
        _, rep = analyze(args.recording, args.testseq, args.profile_out, args.base_midi)
        print(rep)

    elif args.cmd == "arrange":
        from .simplify import simplify_file
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        worst = 0
        for path in args.midi:
            src, dst = Path(path), out / f"{Path(path).stem}.mid"
            if dst.resolve() == src.resolve():
                print(f"{src.name}: ERROR output would overwrite the original"); worst = 2; continue
            try:
                print(f"{src.name}: {simplify_file(src, dst)} notes -> {dst}")
            except Exception as e:  # corrupt/odd MIDI files are common in big catalogs
                print(f"{src.name}: ERROR {e}"); worst = 2
        return worst

    elif args.cmd == "fit":
        from .profile import Profile
        from . import validate as v
        prof = Profile.load(args.profile)
        if args.out and len(args.midi) > 1:
            ap.error("-o takes one input; use --out-dir for several")
        worst = 0
        for path in args.midi:
            src = Path(path)
            if args.out:
                dst = Path(args.out)
            else:
                d = Path(args.out_dir) if args.out_dir else src.parent
                d.mkdir(parents=True, exist_ok=True)
                dst = d / f"{src.stem}.auto-arranged.mid"
            if dst.resolve() == src.resolve():
                print(f"{src.name}: ERROR output would overwrite the original"); worst = 2; continue
            try:
                fr = v.fit(src, prof, dst, args.transpose)
            except Exception as e:  # corrupt/odd MIDI files are common in big catalogs
                print(f"{src.name}: ERROR {e}"); worst = 2; continue
            print(v.fit_summary(fr, src.name, dst.name))
            if fr.check.status == "FAIL":
                worst = 2
        return worst

    elif args.cmd == "validate":
        from .profile import Profile
        from . import validate as v
        prof = Profile.load(args.profile)
        results, worst = {}, 0
        for path in args.midi:
            try:
                r = v.validate(path, prof, args.max_seconds)
            except Exception as e:  # corrupt/odd MIDI files are common in big catalogs
                print(f"{path}: ERROR {e}")
                results[path] = {"status": "ERROR", "error": str(e)}
                worst = 2
                continue
            print(v.summary(r, Path(path).name))
            results[path] = {"status": r.status, "strikes": len(r.strikes),
                             "duration_s": round(r.duration_s, 2), "issues": r.issues}
            if r.status == "FAIL":
                worst = 2
        if args.json:
            Path(args.json).write_text(json.dumps(results, indent=1))
        return worst

    elif args.cmd == "soundbank":
        from .profile import Profile
        from . import soundbank as sb
        prof = Profile.load(args.profile)
        sb.write_sf2(prof, args.out_sf2)
        print(f"{len(sb.key_map(prof))} keys -> {args.out_sf2}"
              + (" (no tower test in this profile: generic tine sound)" if prof.assumed else ""))
        if args.sfz:
            print(f"sfz -> {sb.write_sfz(prof, args.sfz)}")

    elif args.cmd == "render":
        import soundfile as sf
        from .profile import Profile
        from . import soundbank as sb
        from .validate import summary
        y, r = sb.preview_song(args.midi, Profile.load(args.profile))
        print(summary(r, Path(args.midi).name))
        if r.status == "FAIL":
            print("not rendered: the tower won't play this file as written")
            return 2
        sf.write(args.out_wav, y, sb.SR, subtype="PCM_16")
        print(f"-> {args.out_wav}")

    elif args.cmd == "serve":
        import logging
        from .station import Station
        from .teensy import FakeLink, SerialLink
        from .web import create_app
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
        link = FakeLink() if args.fake else SerialLink(args.serial_port)
        station = Station(Path(args.data).expanduser(), link, base_midi=None if args.fake else args.base_midi)
        app = create_app(station)
        http_app = app
        if args.https_port:
            import threading
            from werkzeug.serving import make_server
            from .tls import ensure_cert
            pair = ensure_cert(station.dir / "tls")
            if pair:
                try:
                    srv = make_server(args.host, args.https_port, app, threaded=True,
                                      ssl_context=(str(pair[0]), str(pair[1])))
                    threading.Thread(target=srv.serve_forever, daemon=True, name="https").start()
                    app.config["HTTPS_PORT"] = args.https_port
                    app.config["CERT_PATH"] = str(pair[0])
                    http_app = https_redirect(app, args.https_port, pair[0])
                    logging.getLogger("carillon").info("HTTPS on port %d; HTTP redirects there", args.https_port)
                except OSError as e:
                    logging.getLogger("carillon").warning("HTTPS disabled: %s", e)
        app = http_app
        try:
            from waitress import serve
            serve(app, host=args.host, port=args.port, threads=8)
        except ImportError:
            from werkzeug.serving import run_simple
            run_simple(args.host, args.port, app, threaded=True)

    elif args.cmd == "simulate":
        from . import sim
        m = json.loads(Path(args.testseq).read_text())
        t = sim.make_tower(args.seed)
        sim.render(m, t, args.out_wav)
        if args.truth:
            sim.save_truth(t, args.truth)
        print(f"fake recording -> {args.out_wav}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
