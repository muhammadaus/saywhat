"""``hermes saywhat listen``: transcribe recordings from your phone, over your private Tailscale network.

An iPhone Shortcut posts a recording and gets back the address of a page on this server. The page
shows the text, asks about the words recognition was unsure of, and copies the result. Recordings
are kept on this machine, each next to a JSON file with its text.

There is no password: the server only listens on this machine or its Tailscale address, so Tailscale
decides which devices can reach it. Reading a transcript also needs its unguessable id.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import queue
import re
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from .align import normalize
from .confidence import confirmed_parts, confirmed_text
from .hooks import MAX_SENTENCE_CHARS, MAX_TERM_CHARS, learn_from_sentence, learn_word
from .runtime import Runtime
from .spelling import parse_spelling

log = logging.getLogger(__name__)

DEFAULT_FOLDER = "~/saywhat-recordings"
DEFAULT_PORT = 8765
MAX_AUDIO_BYTES = 100 * 1024 * 1024
MAX_JSON_BYTES = 256 * 1024
KEEP_OPEN = 200          # recent recordings whose page still works; the files themselves stay
_TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
_EXTENSIONS = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/wav": ".wav",
               "audio/x-wav": ".wav", "audio/aac": ".aac", "audio/flac": ".flac"}  # else m4a, as iPhones record
_PAGE = Path(__file__).with_name("voice_page.html")


class InboxRuntime(Runtime):
    """These are notes and messages, not Hermes prompts: a practice session left open in Hermes must
    not turn off the user's vocabulary here."""

    def practice_target(self) -> str | None:
        return None


class VoiceInbox:
    def __init__(self, rt: Runtime, transcribe: Callable[[str], dict], folder: str | Path):
        self._rt = rt
        self._transcribe = transcribe
        self._folder = Path(folder).expanduser()
        self._folder.mkdir(parents=True, exist_ok=True)
        self._folder.chmod(0o700)
        self._items: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    # -- receiving -------------------------------------------------------------
    def receive(self, audio: bytes, content_type: str = "") -> str:
        """Keep a recording and queue it for recognition. Returns its id at once, so a long
        recording can't time out the phone."""
        rid = secrets.token_urlsafe(16)
        ext = _EXTENSIONS.get(content_type.split(";")[0].strip().lower(), ".m4a")
        path = self._folder / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{secrets.token_hex(3)}{ext}"
        self._write(path, audio)
        with self._lock:
            while len(self._items) >= KEEP_OPEN:
                self._items.pop(next(iter(self._items)))
            self._items[rid] = {"status": "working", "path": path}
        self._queue.put(rid)
        return rid

    def _work(self) -> None:
        while True:
            item = self._items.get(self._queue.get())
            if item is None:
                continue
            try:
                utt = self._transcribe(str(item["path"]))
                if not utt["text"].strip():
                    item.update(status="failed", error="No speech was heard in that recording.")
                    continue
                item["utterance"] = utt
                if utt["spans"] or utt.get("garbled"):
                    self._save_text(item, utt["text"], {})
                    item["status"] = "review"
                else:
                    self._finish(item, utt["text"], {})
            except Exception:
                log.warning("saywhat could not transcribe %s", item["path"].name, exc_info=True)
                item.update(status="failed", error="That recording could not be transcribed. It is saved on your "
                                                   "server, and the server's log says why.")

    # -- answering ---------------------------------------------------------------
    def settle(self, rid: str, text: str | None, answers: dict[str, str]) -> dict | None:
        """The user is done with the page. ``answers`` maps a flagged word, as heard, to what they
        tapped; ``text`` is the whole text if they edited it by hand. Only flagged words can teach."""
        item = self._items.get(rid)
        if item is None:
            return None
        with self._lock:
            if item["status"] != "review":
                return self.view(rid)
            utt, rt = item["utterance"], self._rt
            spans = {normalize(sp["heard"]): sp for sp in utt["spans"]}
            picked = {}
            for heard, answer in answers.items():
                answer = parse_spelling(answer.strip()) or answer.strip()
                if normalize(heard) in spans and 0 < len(answer) <= MAX_TERM_CHARS:
                    picked[normalize(heard)] = answer
            if text is not None and text.strip():
                final = text.strip()
                if len(final) <= MAX_SENTENCE_CHARS and spans and not utt.get("garbled"):
                    learn_from_sentence(rt, utt, final)
            else:
                for key, answer in picked.items():
                    learn_word(rt, spans[key], answer)
                final = confirmed_text(utt, picked)
            self._finish(item, final, {spans[k]["heard"]: v for k, v in picked.items()})
        return self.view(rid)

    def _finish(self, item: dict, text: str, answers: dict[str, str]) -> None:
        self._rt.mark(item["utterance"], resolved=True)
        self._save_text(item, text, answers)
        item.update(status="done", text=text)

    def _save_text(self, item: dict, text: str, answers: dict[str, str]) -> None:
        utt = item["utterance"]
        self._write(item["path"].with_suffix(".json"), json.dumps(
            {"text": text, "heard": utt["raw_text"], "answers": answers,
             "unclear": [{"heard": sp["heard"], "confidence": sp["p"], "start": sp["s"], "end": sp["e"]}
                         for sp in utt["spans"]]}, ensure_ascii=False, indent=2).encode())

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as handle:
            handle.write(data)

    # -- showing -----------------------------------------------------------------
    def view(self, rid: str) -> dict | None:
        item = self._items.get(rid)
        if item is None:
            return None
        out = {"status": item["status"]}
        if item["status"] == "failed":
            out["error"] = item["error"]
        elif item["status"] == "done":
            out["text"] = item["text"]
        elif item["status"] == "review":
            utt, questions = item["utterance"], {}
            for sp in utt["spans"]:
                questions.setdefault(normalize(sp["heard"]), {
                    "heard": sp["heard"], "sure": round(sp["p"] * 100),
                    "choices": [c["text"] for c in sp["candidates"]]})
            out.update(parts=confirmed_parts(utt), garbled=bool(utt.get("garbled")),
                       questions=list(questions.values()))
        return out


def make_server(inbox: VoiceInbox, host: str, port: int) -> ThreadingHTTPServer:
    page = _PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))),
                                ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"),
                                ("X-Content-Type-Options", "nosniff"),
                                ("Content-Security-Policy",
                                 "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                 "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def _refuse(self, status: int, message: str) -> None:
            self.close_connection = True  # the body may be unread
            self._json(status, {"error": message})

        def _body(self, limit: int) -> bytes | None:
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or not 0 < int(length) <= limit:
                self._refuse(413 if length.isdigit() and int(length) else 400, "The recording is empty or too large.")
                return None
            return self.rfile.read(int(length))

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, b"saywhat is listening.\n", "text/plain; charset=utf-8")
            match = re.fullmatch(r"/r/([\w-]+)(/state)?", path)
            view = inbox.view(match[1]) if match else None
            if match and not match[2]:
                return self._send(200, page, "text/html; charset=utf-8")
            if view is None:
                return self._json(404, {"error": "This page has expired. The recording is still on your server."})
            return self._json(200, view)

        def do_POST(self):
            path = urlparse(self.path).path
            origin = self.headers.get("Origin")
            here = self.headers.get("Host", "")
            if path == "/voice":
                if origin:  # a website open on one of your devices, not the Shortcut
                    return self._refuse(403, "Recordings can't be sent from a web page.")
                audio = self._body(MAX_AUDIO_BYTES)
                if audio is None:
                    return None
                rid = inbox.receive(audio, self.headers.get("Content-Type", ""))
                scheme = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
                return self._json(200, {"page": f"{scheme}://{here}/r/{rid}"})
            match = re.fullmatch(r"/r/([\w-]+)/done", path)
            if not match or not origin or urlparse(origin).netloc != here:
                return self._refuse(404, "Not found.")
            body = self._body(MAX_JSON_BYTES)
            if body is None:
                return None
            try:
                data = json.loads(body)
                text, answers = data.get("text"), data.get("answers") or {}
                if not (text is None or isinstance(text, str)) or not all(isinstance(v, str) for v in answers.values()):
                    raise ValueError
            except (ValueError, AttributeError):
                return self._json(400, {"error": "Malformed request."})
            view = inbox.settle(match[1], text, answers)
            return self._json(200, view) if view else self._json(404, {"error": "This page has expired."})

        def log_message(self, format, *args):  # noqa: A002 - ids in the log would open transcripts
            line = re.sub(r"/r/[\w-]+", "/r/...", format % args)
            print(f"{time.strftime('%H:%M:%S')} {self.address_string()} {line}", flush=True)

    server_class = ThreadingHTTPServer
    if ":" in host:
        import socket
        server_class = type("V6Server", (ThreadingHTTPServer,), {"address_family": socket.AF_INET6})
    return server_class((host, port), Handler)


# -- command line ----------------------------------------------------------------
def private_address(host: str) -> str:
    """``host`` if only this machine or its tailnet can reach it. There is no password, so nothing else is allowed."""
    try:
        address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
    except ValueError:
        address = None
    if address is None or not (address.is_loopback or any(address in net for net in _TAILNET)):
        raise ValueError("--host must be this machine's Tailscale address (100.x.y.z) or 127.0.0.1.")
    return str(address)


def tailscale_address() -> str:
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=10, check=True).stdout
        return out.split()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        raise ValueError("Could not find this machine's Tailscale address. Pass it with --host, e.g. --host 100.x.y.z")


def setup_cli(parser) -> None:
    sub = parser.add_subparsers(dest="saywhat_command", required=True)
    listen = sub.add_parser("listen", help="transcribe recordings sent from your phone over Tailscale")
    listen.add_argument("--host", default="", help="address to listen on (default: this machine's Tailscale address)")
    listen.add_argument("--port", type=int, default=DEFAULT_PORT)
    listen.add_argument("--folder", default=DEFAULT_FOLDER, help=f"where recordings are kept (default: {DEFAULT_FOLDER})")


def make_cli_handler(make_inbox: Callable[[str], VoiceInbox]):
    def handler(args):
        try:
            host = private_address(args.host or tailscale_address())
        except ValueError as exc:
            raise SystemExit(str(exc))
        server = make_server(make_inbox(args.folder), host, args.port)
        shown = f"[{host}]" if ":" in host else host
        print(f"saywhat is listening. In the Shortcut, use: http://{shown}:{args.port}/voice", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return handler
