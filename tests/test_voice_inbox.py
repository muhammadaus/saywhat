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
        self.recognizing = threading.Event()  # cleared by a test that needs recognition to be slow
        self.recognizing.set()
        self.http = voice_inbox.make_server(voice_inbox.VoiceInbox(self.rt, self.transcribe, folder), "127.0.0.1", 0)
        self.host = f"127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def transcribe(self, path):
        self.recognizing.wait(5)
        if self.words is None:
            raise RuntimeError("broken audio")
        utt = analyze(self.words, vocabulary=seed_lexicon(), corrections={}, auto={}, threshold=0.6,
                      unfamiliar_below=0.45)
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
        """The Shortcut's first request."""
        status, out = self.call("POST", "/voice", b"audio", Content_Type="audio/x-m4a")
        assert status == 200 and out["next"].startswith(f"http://{self.host}/r/")
        return out["ask"], out["next"].removeprefix(f"http://{self.host}")

    def answer(self, path, picks):
        """Its second: Shortcuts joins a list with line breaks when it goes into a text field."""
        status, out = self.call("POST", path, json.dumps({"answers": "\n".join(picks)}), Content_Type="application/json")
        assert status == 200
        return out["text"]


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


CLEAR = [{**w, "p": 0.99} for w in WORDS]
HEARD = " ".join(w["w"] for w in WORDS)


def test_pick_from_lists_and_get_the_text(make):
    s = make()
    ask, path = s.record()
    assert ask and all(q["choices"][-1] == voice_inbox.OTHER and len(q["choices"]) > 1 for q in ask)
    picks = [q["choices"][0] for q in ask]
    text = s.answer(path, picks)
    assert text != HEARD and all(pick in text for pick in picks)
    learned = {c for counts in s.rt.dictionary.corrections().values() for c in counts}
    assert learned and learned <= set(picks)

    audio, sidecar = saved(s)
    assert audio.read_bytes() == b"audio" and audio.stat().st_mode & 0o777 == 0o600
    record = json.loads(sidecar.read_text())
    assert record["text"] == text and list(record["answers"].values()) == picks and record["heard"]


def test_question_shows_the_word_in_its_sentence(make):
    ask, _ = make().record()
    heard = ask[0]["prompt"].split('"')[1]
    assert heard in HEARD and ask[0]["prompt"].count(heard) == 2


def test_typed_answer_is_used_and_learned(make):
    s = make()
    ask, path = s.record()
    picks = ["z o g l i n"] + [voice_inbox.OTHER] * (len(ask) - 1)
    assert "zoglin" in s.answer(path, picks)
    assert "zoglin" in {c for counts in s.rt.dictionary.corrections().values() for c in counts}


def test_something_else_untyped_keeps_what_was_heard_and_teaches_nothing(make):
    s = make()
    ask, path = s.record()
    assert s.answer(path, [voice_inbox.OTHER] * len(ask)) == HEARD
    assert s.rt.dictionary.corrections() == {}


def test_answers_that_do_not_line_up_are_ignored(make):
    s = make()
    ask, path = s.record()
    assert s.answer(path, [q["choices"][0] for q in ask] + ["rm -rf"]) == HEARD
    assert s.rt.dictionary.corrections() == {}


def test_answering_again_does_not_learn_twice(make):
    s = make()
    ask, path = s.record()
    picks = [q["choices"][0] for q in ask]
    text = s.answer(path, picks)
    before = s.rt.dictionary.corrections()
    assert s.answer(path, picks) == text and s.rt.dictionary.corrections() == before


def test_clear_recording_asks_nothing(make):
    s = make(words=CLEAR)
    ask, path = s.record()
    assert ask == [] and s.answer(path, []) == HEARD
    assert saved(s)[1].exists()


def test_asks_only_about_the_least_certain_words(make):
    names = ["brontal", "quixel", "zarfund", "mipple", "dwongo", "fleptic", "yurnish"]
    words = [w for n, name in enumerate(names) for w in
             [{"w": name, "p": 0.1 + n / 100, "s": n, "e": n + 1}] + [{"w": "and", "p": 0.99, "s": n, "e": n + 1}] * 3]
    ask, _ = make(words=words).record()
    assert [q["prompt"].split('"')[1] for q in ask] == names[:voice_inbox.MAX_QUESTIONS]


def test_garbled_recording_offers_one_way_out(make):
    s = make(words=[{**w, "p": 0.05} for w in WORDS])
    ask, path = s.record()
    assert len(ask) == 1 and "Tap Cancel" in ask[0]["prompt"]
    assert s.answer(path, ask[0]["choices"]) == HEARD and s.rt.dictionary.corrections() == {}


def test_failed_recognition_keeps_the_recording_and_says_so(make):
    s = make(words=None)
    ask, _ = s.record()
    assert len(ask) == 1 and "saved on your server" in ask[0]["prompt"]
    assert saved(s)[0].read_bytes() == b"audio"


def test_long_recording_keeps_the_phone_waiting(make, monkeypatch):
    """The phone's timeout is for silence, so it must hear something before the text is ready."""
    monkeypatch.setattr(voice_inbox, "HEARTBEAT_SECONDS", 0.05)
    s = make(words=CLEAR)
    s.recognizing.clear()
    conn = http.client.HTTPConnection(s.host, timeout=5)
    conn.request("POST", "/voice", b"audio")
    response = conn.getresponse()
    assert response.read(3) == b"   "
    s.recognizing.set()
    assert json.loads(response.read())["ask"] == []
    conn.close()


def test_phone_that_hangs_up_still_leaves_the_text(make, monkeypatch):
    monkeypatch.setattr(voice_inbox, "HEARTBEAT_SECONDS", 0.05)
    s = make(words=CLEAR)
    s.recognizing.clear()
    conn = http.client.HTTPConnection(s.host, timeout=5)
    conn.request("POST", "/voice", b"audio")
    conn.getresponse().read(1)
    conn.close()
    s.recognizing.set()
    for _ in range(100):
        if list(s.folder.glob("*.json")):
            break
        time.sleep(0.02)
    assert json.loads(saved(s)[1].read_text())["text"] == HEARD


def test_dictated_notes_are_not_prompts_to_coach(make):
    s = make()
    s.answer(s.record()[1], [])
    assert s.rt.prompts.last() is None


def test_web_pages_and_guesses_are_refused(make):
    s = make()
    _, path = s.record()
    for target in ("/voice", path):
        assert s.call("POST", target, b"{}", Origin="https://evil.example")[0] == 403
        assert s.call("POST", target, b"{}", Origin=f"http://{s.host}")[0] == 403
    assert s.call("POST", "/r/guess", b"{}")[0] == 404
    assert s.call("GET", path)[0] == 404
    assert s.call("POST", path, b'{"answers": [1]}')[0] == 400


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
