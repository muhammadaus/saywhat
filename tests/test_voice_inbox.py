import http.client
import json
import threading
import time

import pytest

from saywhat import voice_inbox
from saywhat.confidence import analyze
from saywhat.dictionary import seed_lexicon
from test_confidence import WORDS


class Server:
    def __init__(self, store, folder, words=WORDS):
        self.rt = voice_inbox.InboxRuntime(store, lambda key, default: default)
        self.words, self.folder = words, folder
        self.http = voice_inbox.make_server(voice_inbox.VoiceInbox(self.rt, self.transcribe, folder), "127.0.0.1", 0)
        self.host = f"127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def transcribe(self, path):
        if self.words is None:
            raise RuntimeError("broken audio")
        utt = analyze(self.words, vocabulary=seed_lexicon(), corrections={}, auto={}, threshold=0.6)
        self.rt.remember(utt)
        return utt

    def call(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection(self.host, timeout=5)
        conn.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, json.loads(data) if "json" in response.headers["Content-Type"] else data.decode()

    def record(self):
        """What the Shortcut does; returns the page's path."""
        status, out = self.call("POST", "/voice", b"audio", Content_Type="audio/x-m4a")
        assert status == 200 and out["page"].startswith(f"http://{self.host}/r/")
        return out["page"].removeprefix(f"http://{self.host}")

    def state(self, page):
        for _ in range(100):
            _, view = self.call("GET", page + "/state")
            if view["status"] != "working":
                return view
            time.sleep(0.02)
        raise AssertionError("still working")

    def done(self, page, **body):
        return self.call("POST", page + "/done", json.dumps(body), Origin=f"http://{self.host}")


@pytest.fixture
def make(store, tmp_path):
    servers = []

    def start(**kwargs):
        servers.append(Server(store, tmp_path / "recordings", **kwargs))
        return servers[-1]
    yield start
    for s in servers:
        s.http.shutdown()
        s.http.server_close()


def saved(server):
    audio = list(server.folder.glob("*.m4a"))
    assert len(audio) == 1
    return audio[0], audio[0].with_suffix(".json")


def test_record_pick_words_and_copy(make):
    s = make()
    page = s.record()
    view = s.state(page)
    assert view["status"] == "review" and view["questions"]
    picks = {q["heard"]: q["choices"][0] for q in view["questions"]}
    shown = " ".join(p if isinstance(p, str) else picks[p["heard"]] + p["tail"] for p in view["parts"])
    status, out = s.done(page, answers={**picks, "never flagged": "rm -rf"})
    assert status == 200 and out == {"status": "done", "text": shown}  # the page copied exactly this
    learned = {c for counts in s.rt.dictionary.corrections().values() for c in counts}
    assert learned == {c for heard, c in picks.items() if c.lower() != heard.lower()}

    audio, text = saved(s)
    assert audio.read_bytes() == b"audio" and audio.stat().st_mode & 0o777 == 0o600
    record = json.loads(text.read_text())
    assert record["text"] == shown and record["answers"] == picks and record["heard"]


def test_copying_again_does_not_learn_twice(make):
    s = make()
    page = s.record()
    picks = {q["heard"]: q["choices"][0] for q in s.state(page)["questions"]}
    s.done(page, answers=picks)
    before = s.rt.dictionary.corrections()
    s.done(page, answers=picks)
    assert s.rt.dictionary.corrections() == before


def test_hand_edited_text_wins(make):
    s = make()
    page = s.record()
    s.state(page)
    assert s.done(page, text=" Something else. ")[1]["text"] == "Something else."
    assert json.loads(saved(s)[1].read_text())["text"] == "Something else."


def test_clear_recording_needs_no_questions(make):
    s = make(words=[{**w, "p": 0.99} for w in WORDS])
    view = s.state(s.record())
    assert view["status"] == "done" and view["text"]
    assert saved(s)[1].exists()


def test_failed_recognition_keeps_the_recording(make):
    s = make(words=None)
    assert "saved on your server" in s.state(s.record())["error"]
    assert saved(s)[0].read_bytes() == b"audio"


def test_dictated_notes_are_not_prompts_to_coach(make):
    s = make()
    page = s.record()
    s.state(page)
    s.done(page, answers={})
    assert s.rt.prompts.last() is None


def test_web_pages_cannot_send_or_settle(make):
    s = make()
    assert s.call("POST", "/voice", b"audio", Origin="https://evil.example")[0] == 403
    page = s.record()
    s.state(page)
    assert s.call("POST", page + "/done", "{}", Origin="https://evil.example")[0] == 404
    assert s.call("POST", page + "/done", "{}")[0] == 404
    assert s.call("GET", "/r/guess/state")[0] == 404


def test_empty_and_oversized_uploads_are_refused(make, monkeypatch):
    s = make()
    assert s.call("POST", "/voice", b"")[0] == 400
    monkeypatch.setattr(voice_inbox, "MAX_AUDIO_BYTES", 3)
    assert s.call("POST", "/voice", b"audio")[0] == 413
    assert list(s.folder.iterdir()) == []


@pytest.mark.parametrize("host", ["127.0.0.1", "100.101.102.103", "fd7a:115c:a1e0::1"])
def test_private_addresses_are_allowed(host):
    assert voice_inbox.private_address(host) == host


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "8.8.8.8", "example.com"])
def test_anything_wider_is_refused(host):
    with pytest.raises(ValueError):
        voice_inbox.private_address(host)
