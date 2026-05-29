"""
BamboID Mock Inference Server
==============================
Starts a lightweight HTTP server on a background thread.  Opening
``http://<device-ip>:<port>`` in any browser on the same Wi-Fi network
shows a mobile-friendly page where you can:

  • Select any registered species → all future identify() calls instantly
    return that species at 100% confidence (no camera / DINO inference).
  • Disable the mock → restore real inference.

Useful for:
  - Demo / presentation (guarantee a clean result without pointing the camera)
  - UI / navigation testing (no bamboo sample needed)
  - Confidence-threshold tuning (compare labels vs UI colouring)

Usage (from MainWindow in bamboo_app.py):
    from bamboo.mock_server import MockServer
    self._mock_server = MockServer(self._db, self._model, port=8765)
    self._mock_server.start()
    ...
    self._mock_server.stop()          # called in closeEvent

REST endpoints (all local-LAN only — no auth):
    GET  /               → HTML control page
    GET  /api/status     → JSON  {"mock": <id|null>, "scientific_name": ..., ...}
    POST /api/set?id=N   → set mock to species id N; returns 200 "ok"
    POST /api/clear      → clear mock; returns 200 "ok"
"""

from __future__ import annotations

import html
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger(__name__)

# Import the sentinel so this module never hard-codes the magic value
from bamboo.model import UNIDENTIFIED_ID

# ---------------------------------------------------------------------------
# HTML page  (static shell; dynamic parts injected via simple placeholder swap)
# ---------------------------------------------------------------------------

_PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>BamboID Mock Control</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: system-ui, -apple-system, sans-serif;
      background: #0f0f0f; color: #e0e0e0;
      padding: 16px; max-width: 540px; margin: 0 auto;
    }
    h1  { font-size: 20px; font-weight: 700; color: #81c784; margin-bottom: 4px; }
    .sub { font-size: 13px; color: #555; margin-bottom: 20px; }

    /* ── status bar ── */
    .status {
      background: #161616; border: 1px solid #252525; border-radius: 10px;
      padding: 14px 16px; margin-bottom: 14px;
      display: flex; align-items: center; gap: 12px;
    }
    .status-dot {
      width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0;
      background: #555;
    }
    .status-dot.active { background: #f9a825; box-shadow: 0 0 6px #f9a82588; }
    .status-label { font-size: 11px; color: #666; font-weight: 700;
                    letter-spacing: .8px; text-transform: uppercase; }
    .status-value { font-size: 15px; color: #fff; font-style: italic;
                    margin-top: 2px; }
    .status-value.none { color: #555; font-style: normal; font-size: 14px; }

    /* ── clear button ── */
    .btn-clear {
      display: block; width: 100%; margin-bottom: 18px;
      padding: 11px; border-radius: 8px;
      background: #2a1010; color: #ef9a9a;
      border: 1px solid #4a2020; font-size: 14px; font-weight: 600;
      cursor: pointer; text-align: center;
    }
    .btn-clear:hover { background: #3a1818; }

    /* ── section header ── */
    .sec { font-size: 11px; color: #555; font-weight: 700;
           letter-spacing: .8px; text-transform: uppercase; margin-bottom: 10px; }

    /* ── species cards ── */
    .card {
      display: block; background: #161616;
      border: 1px solid #252525; border-radius: 10px;
      padding: 13px 16px; margin-bottom: 8px;
      cursor: pointer; text-decoration: none; color: inherit;
      transition: background 0.12s, border-color 0.12s;
    }
    .card:hover { background: #1c2a1c; border-color: #2e3e2e; }
    .card.active { background: #1a2e1a; border-color: #3a6a3a; }
    .card .sci { font-size: 15px; font-style: italic; }
    .card .com { font-size: 12px; color: #888; margin-top: 3px; }
    .card.active .sci { color: #81c784; }
    .badge {
      display: inline-block; background: #2e7d32; color: #c8e6c9;
      font-size: 10px; font-weight: 700; padding: 1px 7px;
      border-radius: 4px; vertical-align: middle; margin-left: 8px;
      letter-spacing: .4px;
    }
    .card.unident {
      border-color: #4a2020; background: #1a1010;
    }
    .card.unident:hover { background: #251515; border-color: #6a2525; }
    .card.unident.active { background: #2e1010; border-color: #8a2020; }
    .card.unident .sci { color: #ef9a9a; font-style: normal; }
    .card.unident .com { color: #7a5050; }
    .card.unident.active .sci { color: #ff5252; }
    .badge.red { background: #b71c1c; color: #ffcdd2; }
  </style>
</head>
<body>
  <h1>🎋 BamboID Mock Control</h1>
  <p class="sub">Override inference result for demos &amp; testing</p>

  <!-- STATUS -->
  <div class="status">
    <div class="status-dot %%DOT_CLASS%%"></div>
    <div>
      <div class="status-label">Current Mock</div>
      <div class="status-value %%VALUE_CLASS%%">%%MOCK_LABEL%%</div>
    </div>
  </div>

  <!-- CLEAR BUTTON (only when active) -->
  %%CLEAR_BTN%%

  <!-- UNIDENTIFIED OPTION -->
  <div class="sec">Special result</div>
  %%UNIDENT_CARD%%

  <!-- SPECIES LIST -->
  <div class="sec" style="margin-top:16px">Select species to mock</div>
  %%SPECIES_CARDS%%

  <script>
    // Intercept all links/buttons, POST instead of GET, then reload
    document.querySelectorAll('[data-action]').forEach(el => {
      el.addEventListener('click', e => {
        e.preventDefault();
        fetch(el.dataset.action, { method: 'POST' }).then(() => location.reload());
      });
    });
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    """Minimal request handler — attaches to server.db and server.model."""

    def log_message(self, fmt, *args):  # silence default Apache-style log
        logger.debug("MockServer %s " + fmt, self.address_string(), *args)

    # ── routing ──────────────────────────────────────────────────────────────

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self._serve_page()
        elif path == "/api/status":
            self._api_status()
        else:
            self._text(404, b"Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path   = parsed.path
        if path == "/api/set":
            qs = parse_qs(parsed.query)
            try:
                sid = int(qs["id"][0])
            except (KeyError, ValueError, IndexError):
                self._text(400, b"Missing or invalid ?id=")
                return
            self.server.model.set_mock(sid)
            self._text(200, b"ok")
        elif path == "/api/clear":
            self.server.model.clear_mock()
            self._text(200, b"ok")
        else:
            self._text(404, b"Not found")

    # ── helpers ──────────────────────────────────────────────────────────────

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _text(self, code: int, body: bytes):
        self._send(code, "text/plain; charset=utf-8", body)

    # ── API ──────────────────────────────────────────────────────────────────

    def _api_status(self):
        mid = self.server.model.get_mock()
        if mid is None:
            payload = {"mock": None}
        elif mid == UNIDENTIFIED_ID:
            payload = {"mock": UNIDENTIFIED_ID, "scientific_name": "Cannot be identified", "common_name": ""}
        else:
            sp = self.server.db.get_species_by_id(mid)
            payload = {
                "mock": mid,
                "scientific_name": sp.get("scientific_name", "?") if sp else "?",
                "common_name":     sp.get("common_name",     "")  if sp else "",
            }
        self._send(200, "application/json", json.dumps(payload).encode())

    # ── HTML page ────────────────────────────────────────────────────────────

    def _serve_page(self):
        db    = self.server.db
        model = self.server.model
        mid   = model.get_mock()

        # ── Status bar ────────────────────────────────────────────────────
        if mid is None:
            mock_label  = "None — real inference active"
            dot_class   = ""
            value_class = "none"
            clear_btn   = ""
        elif mid == UNIDENTIFIED_ID:
            mock_label  = "Cannot be identified"
            dot_class   = "active"
            value_class = ""
            clear_btn   = (
                '<button class="btn-clear" data-action="/api/clear">'
                '✕ &nbsp;Disable Mock — Restore Real Inference'
                '</button>'
            )
        else:
            sp          = db.get_species_by_id(mid)
            sci         = sp.get("scientific_name", f"Species #{mid}") if sp else f"Species #{mid}"
            mock_label  = html.escape(sci)
            dot_class   = "active"
            value_class = ""
            clear_btn   = (
                '<button class="btn-clear" data-action="/api/clear">'
                '✕ &nbsp;Disable Mock — Restore Real Inference'
                '</button>'
            )

        # ── "Cannot be identified" card ───────────────────────────────────
        unident_active = "active" if mid == UNIDENTIFIED_ID else ""
        unident_badge  = '<span class="badge red">ACTIVE</span>' if mid == UNIDENTIFIED_ID else ""
        unident_card   = (
            f'<a class="card unident {unident_active}" '
            f'href="/api/set?id={UNIDENTIFIED_ID}" '
            f'data-action="/api/set?id={UNIDENTIFIED_ID}">'
            f'<div class="sci">❓ Cannot be identified{unident_badge}</div>'
            f'<div class="com">Mock a specimen that fails identification</div>'
            f'</a>'
        )

        # ── Species cards ─────────────────────────────────────────────────
        species = db.get_all_species()
        cards   = []
        for sp in species:
            sid    = sp["id"]
            sci    = html.escape(sp.get("scientific_name") or "Unknown")
            com    = html.escape(sp.get("common_name")     or "")
            active = "active" if sid == mid else ""
            badge  = '<span class="badge">ACTIVE</span>' if sid == mid else ""
            cards.append(
                f'<a class="card {active}" href="/api/set?id={sid}" '
                f'data-action="/api/set?id={sid}">'
                f'<div class="sci">{sci}{badge}</div>'
                f'<div class="com">{com}</div>'
                f'</a>'
            )
        species_html = "\n  ".join(cards) if cards else '<p style="color:#555;font-size:14px;">No species registered yet.</p>'

        page = (
            _PAGE
            .replace("%%DOT_CLASS%%",     dot_class)
            .replace("%%VALUE_CLASS%%",   value_class)
            .replace("%%MOCK_LABEL%%",    mock_label)
            .replace("%%CLEAR_BTN%%",     clear_btn)
            .replace("%%UNIDENT_CARD%%",  unident_card)
            .replace("%%SPECIES_CARDS%%", species_html)
        )
        self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))


# ---------------------------------------------------------------------------
# Server wrapper
# ---------------------------------------------------------------------------

class MockServer:
    """Background HTTP server that exposes a mock-control UI for the app.

    Args:
        db:    BambooDatabase instance (read-only: get_all_species, get_species_by_id).
        model: DinoLinearProbeModel instance (set_mock / clear_mock / get_mock).
        port:  TCP port to listen on.  Default 8765.
               Use 0 to let the OS pick a free port (check actual_port after start()).
    """

    def __init__(self, db, model, port: int = 8765):
        self._db     = db
        self._model  = model
        self._port   = port
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # ── lifecycle ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Bind the socket and start serving in a daemon thread."""
        srv = HTTPServer(("0.0.0.0", self._port), _Handler)
        srv.db    = self._db
        srv.model = self._model
        self._server = srv

        self._thread = threading.Thread(
            target=srv.serve_forever,
            name="MockServer",
            daemon=True,   # dies automatically when the main process exits
        )
        self._thread.start()
        logger.info(
            "MockServer started — http://0.0.0.0:%d  (open from any device on the LAN)",
            self.actual_port,
        )
        print(f"[MockServer] http://0.0.0.0:{self.actual_port}  — open in browser to control mock inference")

    def stop(self) -> None:
        """Shut down the server gracefully.  Safe to call even if not started."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
            logger.info("MockServer stopped")

    # ── properties ───────────────────────────────────────────────────────────

    @property
    def actual_port(self) -> int:
        """The port actually bound (useful when port=0 was passed)."""
        if self._server is None:
            return self._port
        return self._server.server_address[1]

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()
