"""Browser test of the one-button tower test, with simulated tower audio as the microphone.

Needs: pip install playwright && playwright install chromium
  python3 -m carillon simulate <data>/testseq.json /tmp/mic_raw.wav
  ffmpeg -i /tmp/mic_raw.wav -ac 1 -ar 48000 -c:a pcm_s16le /tmp/mic.wav
  python3 -m carillon serve --fake --data <data> --port 8099 --https-port 8443 &
  python3 tests/test_record_browser.py        (takes ~3 minutes: the test runs in real time)
"""
import time
LAN_IP = "127.0.0.1"
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                                "--use-file-for-fake-audio-capture=/tmp/mic.wav", "--autoplay-policy=no-user-gesture-required"])
    # 1. plain-http address redirects to the secure page
    ctx = b.new_context(viewport={"width": 400, "height": 900}, device_scale_factor=2, ignore_https_errors=True)
    pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto("http://localhost:8099/")
    print("http redirected to:", pg.url)
    # 2. https page: one-button test
    pg.wait_for_timeout(2500)
    print("https: secure ctx =", pg.evaluate("window.isSecureContext"), "| record btn visible =", pg.is_visible("#recBtn"))
    pg.on("dialog", lambda d: d.accept())
    pg.click("#recBtn")
    pg.wait_for_timeout(20000)
    print("20s in:", pg.inner_text("#recState"), "| meter:", pg.evaluate("document.getElementById('meterFill').style.width"))
    pg.locator("#testPanel").screenshot(path="/tmp/recording.png")
    t0 = time.time()
    pg.wait_for_function("document.querySelector('.headline') || document.getElementById('anaMsg').textContent.includes('fail')", timeout=300000)
    print("finished after", round(time.time() - t0 + 20), "s", pg.inner_text("#anaMsg"))
    pg.wait_for_timeout(1500)
    print("headline:", pg.inner_text(".headline"), "|", pg.inner_text(".chips").replace("\n", ", "))
    print("js errors:", errs)
    b.close()
