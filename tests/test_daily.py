"""The daily report: it fills the pronunciation part from saved recordings, and explains an empty one."""

import sqlite3
import stat
import sys
import time
from contextlib import closing

import pytest

from saywhat import daily, recap
from saywhat.daily import DailyQueue
from saywhat.runtime import Runtime
from saywhat.shared_state import SharedCoachingStore
from test_recap import SETTINGS, Listener, needs_numpy, utterance

pytestmark = needs_numpy


@pytest.fixture(autouse=True)
def engines(monkeypatch):
    import numpy as np
    from saywhat import prosody
    monkeypatch.setattr(recap, "missing", lambda: None)
    monkeypatch.setattr(prosody, "load_audio", lambda path: np.zeros(prosody.SR * 60, dtype=np.float32))


def clip(tmp_path, name="note.ogg"):
    path = tmp_path / name
    path.write_bytes(b"fixture audio")
    return str(path)


def waiting(queue):
    with closing(sqlite3.connect(queue.path)) as db:
        return [r[0] for r in db.execute("SELECT id FROM clips WHERE audio IS NOT NULL ORDER BY queued")]


def test_recordings_need_no_answer_to_be_checked(tmp_path, store):
    queue = DailyQueue(tmp_path / "queue.sqlite3")
    utt = utterance("very heavy rivers never overflow")
    assert queue.save(clip(tmp_path), utt, **SETTINGS) and not queue.save(clip(tmp_path), utt, **SETTINGS)
    assert queue.process(Listener(), store) == 1
    assert recap.recap(store)["clear_words"] == 5
    with closing(sqlite3.connect(queue.path)) as db:  # the audio and the words are gone
        assert db.execute("SELECT audio, note FROM clips").fetchall() == [(None, "")]
    assert not queue.save(clip(tmp_path), utt, **SETTINGS) and queue.process(Listener(), store) == 0


def test_a_full_inbox_keeps_the_newest_recordings(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "MAX_PENDING", 3)
    queue = DailyQueue(tmp_path / "queue.sqlite3")
    for n in range(5):
        assert queue.save(clip(tmp_path), utterance("hello", id=f"u{n}"), **SETTINGS)
    assert waiting(queue) == ["u2", "u3", "u4"]


def test_a_failing_recognizer_keeps_the_audio_and_says_so(tmp_path, store):
    queue = DailyQueue(tmp_path / "queue.sqlite3")
    queue.save(clip(tmp_path), utterance("very heavy rivers"), **SETTINGS)

    class Broken:
        def posteriors(self, samples):
            raise RuntimeError("weights_only")
    assert queue.process(Broken(), store) == 0 and waiting(queue) == ["u1"]
    recap.note_status(store, mode="daily", queue="x")
    assert "RuntimeError: weights_only" in recap.text(store)
    assert queue.process(Listener(), store) == 1
    assert "weights_only" not in recap.text(store)


def test_recordings_from_an_older_version_are_dropped(tmp_path, store):
    queue = DailyQueue(tmp_path / "queue.sqlite3")
    with closing(queue._open()) as db, db:
        db.execute("INSERT INTO clips VALUES ('old', x'00', '{\"suffix\": \".ogg\"}', ?)", (time.time(),))
    assert queue.process(Listener(), store) == 0 and waiting(queue) == []


def report(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["daily.py", *map(str, args)])
    daily.main()
    return capsys.readouterr().out


def test_the_report_has_a_pronunciation_part_without_being_told_the_inbox(tmp_path, monkeypatch, capsys):
    from saywhat import pronunciation
    monkeypatch.setattr(pronunciation, "PronunciationAnalyzer", Listener)
    history, reports = tmp_path / "coaching.json", tmp_path / "reports"
    shared, queue = SharedCoachingStore(history), DailyQueue(tmp_path / "queue.sqlite3")
    now = int(time.time())
    shared.set("prompt_reviews", [{"ts": now, "score": 78, "habits": ["fillers"], "nuance": ["mixed_intent"]}])

    out = report(monkeypatch, capsys, "--coaching-store", history)
    assert "Separate the objectives" in out and "has not transcribed a voice message" in out

    recap.note_status(shared, mode="daily", queue=str(queue.path))
    for n in range(10):
        queue.save(clip(tmp_path), utterance("very heavy rivers never overflow", id=f"u{n}"), **SETTINGS)
    out = report(monkeypatch, capsys, "--coaching-store", history, "--report-dir", reports)
    assert "'v' as in very often came out closer to 'w' as in wet" in out and "Separate the objectives" in out
    assert "very heavy rivers" not in out  # words, never sentences
    (file,) = reports.glob("*.txt")
    assert file.read_text() == out and stat.S_IMODE(file.stat().st_mode) == 0o600
    assert "'v' as in very" in report(monkeypatch, capsys, "--coaching-store", history, "--latest")

    recap.note_status(shared, mode="off")
    assert "pronunciation" not in report(monkeypatch, capsys, "--coaching-store", history).lower()


def test_dictation_in_daily_mode_goes_to_the_inbox(tmp_path, store):
    from saywhat.provider import _pronunciation
    queue = DailyQueue(tmp_path / "queue.sqlite3")
    rt = Runtime(store, lambda key, default: "daily" if key == "pronunciation_analysis" else default, daily_queue=queue)
    utt = utterance("very heavy rivers")
    _pronunciation(rt, utt, clip(tmp_path), utt["words"], None, "en")
    assert waiting(queue) == ["u1"] and "pronunciation" not in utt
    assert recap.status(store)["queue"] == str(queue.path)
    _pronunciation(rt, utterance("bonjour", id="u2"), clip(tmp_path), [], None, "fr")
    assert waiting(queue) == ["u1"] and recap.status(store)["other_language"] == "fr"
