"""``hermes saywhat listen``: transcribe recordings from your phone, over your private Tailscale network.

An iPhone Shortcut posts a recording to ``/voice`` and gets back what to ask about the words
recognition was unsure of. It shows those as lists, posts what the user picked to ``next``, and gets
the finished text to copy. No browser is involved. Recordings are kept on this machine, each next to
a JSON file with its text.

There is no password: the server only listens on this machine or its Tailscale address, so Tailscale
decides which devices can reach it. Reading a transcript also needs its unguessable id, and requests
from web pages are refused.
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
from .confidence import confirmed_text, span_in_context
from .hooks import MAX_QUESTIONS, MAX_TERM_CHARS, learn_word
from .runtime import Runtime
from .spelling import parse_spelling

log = logging.getLogger(__name__)

DEFAULT_FOLDER = "~/saywhat-recordings"
DEFAULT_PORT = 8765
MAX_AUDIO_BYTES = 100 * 1024 * 1024
MAX_JSON_BYTES = 256 * 1024
KEEP_OPEN = 200          # recent recordings that can still be answered; the files themselves stay
HEARTBEAT_SECONDS = 10   # how often a phone waiting for a long recording hears from the server
OTHER = "Something else"  # the Shortcut may ask the user to type when this is picked
_TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
_EXTENSIONS = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/wav": ".wav",
               "audio/x-wav": ".wav", "audio/aac": ".aac", "audio/flac": ".flac"}  # else m4a, as iPhones record


class InboxRuntime(Runtime):
    """These are notes and messages, not Hermes prompts: a practice session left open in Hermes must
    not turn off the user's vocabulary here."""

    source = "phone"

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
        """Keep a recording and queue it for recognition. Returns its id at once."""
        rid = secrets.token_urlsafe(16)
        ext = _EXTENSIONS.get(content_type.split(";")[0].strip().lower(), ".m4a")
        path = self._folder / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{secrets.token_hex(3)}{ext}"
        self._write(path, audio)
        with self._lock:
            while len(self._items) >= KEEP_OPEN:
                self._items.pop(next(iter(self._items)))
            self._items[rid] = {"status": "working", "path": path, "ready": threading.Event()}
        self._queue.put(rid)
        return rid

    def wait(self, rid: str, seconds: float) -> bool:
        """Whether the recording has been transcribed, or has failed, within ``seconds``."""
        item = self._items.get(rid)
        return item is None or item["ready"].wait(seconds)

    def _work(self) -> None:
        while True:
            item = self._items.get(self._queue.get())
            if item is None:
                continue
            try:
                self._recognize(item)
            except Exception:
                log.warning("saywhat could not transcribe %s", item["path"].name, exc_info=True)
                item.update(status="failed", error="That recording could not be transcribed. It is saved on your "
                                                   "server, and the server's log says why.")
            item["ready"].set()

    def _recognize(self, item: dict) -> None:
        utt = self._transcribe(str(item["path"]))
        if not utt["text"].strip():
            item.update(status="failed", error="No speech was heard in that recording.")
            return
        item["utterance"] = utt
        if not utt["spans"] and not utt.get("garbled"):
            return self._finish(item, utt["text"], {})
        # Ask about the least certain words, each once, in the order they were said.
        asked = {}
        for sp in sorted(utt["spans"], key=lambda sp: sp["p"]):
            asked.setdefault(normalize(sp["heard"]), sp)
        item["asked"] = [] if utt.get("garbled") else sorted(list(asked.values())[:MAX_QUESTIONS], key=lambda sp: sp["i"])
        self._save_text(item, utt["text"], {})  # kept even if the phone never answers
        item["status"] = "review"

    # -- asking and answering ------------------------------------------------------
    def questions(self, rid: str) -> list[dict] | None:
        """What the Shortcut should ask, as lists to pick from. Cancelling a list stops the Shortcut,
        so nothing is copied."""
        item = self._items.get(rid)
        if item is None:
            return None
        if item["status"] == "failed":
            return [{"prompt": item["error"] + " Tap Cancel.", "choices": ["OK"]}]
        if item["status"] != "review":
            return []
        utt = item["utterance"]
        if utt.get("garbled"):
            return [{"prompt": "Most of that was unclear. Tap Cancel to say it again, or copy it as heard: " + utt["text"][:200],
                     "choices": ["Copy as heard"]}]
        return [{"prompt": f'Unsure about "{sp["heard"]}" in: {span_in_context(utt, sp)}',
                 "choices": [c["text"] for c in sp["candidates"]] + [OTHER]} for sp in item["asked"]]

    def settle(self, rid: str, answers: list[str]) -> str | None:
        """The finished text. ``answers`` are the user's picks, one for each question, in order."""
        item = self._items.get(rid)
        if item is None:
            return None
        with self._lock:
            if item["status"] == "review":
                picked, asked = {}, item["asked"]
                # A missing answer would shift the rest onto the wrong words, so then none of them count.
                for sp, answer in zip(asked, answers if len(answers) == len(asked) else ()):
                    answer = parse_spelling(answer.strip()) or answer.strip()
                    if 0 < len(answer) <= MAX_TERM_CHARS and answer != OTHER:
                        picked[normalize(sp["heard"])] = answer
                        learn_word(self._rt, sp, answer)
                self._rt.words.confirm(item["utterance"]["id"], picked)
                self._finish(item, confirmed_text(item["utterance"], picked),
                             {sp["heard"]: picked[normalize(sp["heard"])] for sp in asked
                              if normalize(sp["heard"]) in picked})
        return item.get("text") or item.get("error") or ""

    def _finish(self, item: dict, text: str, answers: dict[str, str]) -> None:
        self._rt.mark(item["utterance"], resolved=True)
        self._save_text(item, text, answers)
        item.update(status="done", text=text)

    def _save_text(self, item: dict, text: str, answers: dict[str, str]) -> None:
        utt = item["utterance"]
        self._write(item["path"].with_suffix(".json"), json.dumps(
            {"text": text, "heard": utt["raw_text"], "answers": answers,
             "unclear": [{"heard": sp["heard"], "confidence": sp["p"], "start": sp["s"], "end": sp["e"]}
                         for sp in sorted(utt["spans"] + (utt.get("settled") or []), key=lambda sp: sp["i"])]},
            ensure_ascii=False, indent=2).encode())

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as handle:
            handle.write(data)


def make_server(inbox: VoiceInbox, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def _send(self, status: int, body: bytes | None, kind: str = "application/json") -> None:
            """Without a ``body``, its length isn't known yet: closing the connection ends it."""
            self.send_response(status)
            self.send_header("Content-Type", kind)
            if body is not None:
                self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body or b"")

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode())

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
            if urlparse(self.path).path == "/":
                return self._send(200, b"saywhat is listening.\n", "text/plain; charset=utf-8")
            return self._json(404, {"error": "Not found."})

        def do_POST(self):
            path = urlparse(self.path).path
            if self.headers.get("Origin"):  # a website open on one of your devices, not the Shortcut
                return self._refuse(403, "Web pages can't use this.")
            if path == "/voice":
                return self._voice()
            match = re.fullmatch(r"/r/([\w-]+)", path)
            return self._answers(match[1]) if match else self._refuse(404, "Not found.")

        def _voice(self):
            audio = self._body(MAX_AUDIO_BYTES)
            if audio is None:
                return
            rid = inbox.receive(audio, self.headers.get("Content-Type", ""))
            scheme = "https" if self.headers.get("X-Forwarded-Proto") == "https" else "http"
            waiting = not inbox.wait(rid, HEARTBEAT_SECONDS)
            try:
                if waiting:
                    # A phone may give up on a server that stays silent. JSON may start with spaces,
                    # so send one now and then until the text is ready.
                    self._send(200, None)
                    while True:
                        self.wfile.write(b" ")
                        if inbox.wait(rid, HEARTBEAT_SECONDS):
                            break
                reply = {"ask": inbox.questions(rid) or [], "next": f"{scheme}://{self.headers.get('Host', '')}/r/{rid}"}
                if waiting:
                    self.wfile.write(json.dumps(reply, ensure_ascii=False).encode())
                else:
                    self._json(200, reply)
            except OSError:
                pass  # the phone hung up; the recording and its text are still saved

        def _answers(self, rid: str):
            body = self._body(MAX_JSON_BYTES)
            if body is None:
                return None
            try:
                answers = json.loads(body).get("answers") or []
                if isinstance(answers, str):  # Shortcuts puts a list into a text field one item per line
                    answers = answers.splitlines()
                if not isinstance(answers, list) or not all(isinstance(a, str) for a in answers):
                    raise ValueError
            except (ValueError, AttributeError):
                return self._json(400, {"error": "Malformed request."})
            text = inbox.settle(rid, answers)
            if text is None:
                return self._json(404, {"text": "That recording has expired. It is still on your server."})
            return self._json(200, {"text": text})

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
