"""A self-signed certificate so the page can be opened over HTTPS.

Phone browsers only allow microphone access on HTTPS pages. A self-signed
certificate makes the browser show a one-time "not private" warning that you
tap through; after that the record button works. (For no warning at all, put a
real certificate -- e.g. Let's Encrypt for a domain you own -- at the same
paths, and it's used instead.)
"""
from __future__ import annotations

import logging
import shutil
import socket
import subprocess
from pathlib import Path

log = logging.getLogger("carillon.tls")
TOWER_NAME = "dongtower"          # -> https://dongtower.local
OUR_CN = "carillon tower"         # marks a certificate this module made (safe to replace)


def local_names() -> tuple[list[str], list[str]]:
    """(DNS names, IP addresses) this machine is likely reached by on the LAN."""
    host = socket.gethostname()
    dns = sorted({host, f"{host}.local", TOWER_NAME, f"{TOWER_NAME}.local", "localhost"})
    ips = {"127.0.0.1"}
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout
        ips.update(a for a in out.split() if ":" not in a)
    except Exception:
        pass
    try:  # fallback: the address used for outbound traffic
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    return dns, sorted(ips)


def ensure_cert(tls_dir: Path) -> tuple[Path, Path] | None:
    tls_dir.mkdir(parents=True, exist_ok=True)
    cert, key = tls_dir / "cert.pem", tls_dir / "key.pem"
    if cert.exists() and key.exists():
        stale = _stale_self_made(cert)
        if not stale:
            return cert, key
        log.info("certificate doesn't cover %s; making a new one", ", ".join(stale))
    if not shutil.which("openssl"):
        log.warning("openssl not found; HTTPS (and in-page recording) disabled")
        return None
    dns, ips = local_names()
    san = ",".join([f"DNS:{d}" for d in dns] + [f"IP:{i}" for i in ips])
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                    "-keyout", str(key), "-out", str(cert), "-subj", f"/CN={OUR_CN}",
                    "-addext", f"subjectAltName={san}"],
                   check=True, capture_output=True)
    key.chmod(0o600)
    log.info("made self-signed certificate for %s", san)
    return cert, key


def _stale_self_made(cert: Path) -> list[str]:
    """Names/addresses this machine now has that our own certificate doesn't list.
    Always [] for a certificate someone else issued (e.g. Let's Encrypt): never replace those."""
    try:
        text = subprocess.run(["openssl", "x509", "-in", str(cert), "-noout", "-subject", "-ext", "subjectAltName"],
                              capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    if OUR_CN not in text:
        return []
    dns, ips = local_names()
    return [d for d in dns if f"DNS:{d}" not in text] + [i for i in ips if f"IP Address:{i}" not in text]
