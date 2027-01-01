"""Doubtful words are kept with their sentence, and stay unconfirmed until the user says what they meant."""

import time

import pytest

from saywhat import provider as saywhat_provider
from saywhat.daily import main as daily_main
from saywhat.hooks import (REPEAT_CHOICE, SENTENCE_Q, make_post_tool_call, make_pre_llm_call)
from saywhat.runtime import Runtime
from saywhat.shared_state import SharedCoachingStore
from saywhat.tools import Tools
from conftest import asked
from test_hooks import clarify_result
from test_sentence_model import Model

SAID = "my sister is learning how to write this summer"


class Setup:
    def __init__(self, store, fits=None, **settings):
        self.rt = Runtime(store, lambda key, default: settings.get(key, default))
        self.rt.sentences = Model(**(fits or {}))
        self.tools = Tools(self.rt, lambda *a: None, lambda *a: "{}")

    def say(self, text, doubtful=(), p=0.3):
        class Recognizer:
            def words(self, *a, **k):
                return [{"w": w, "p": p if w.strip(",.") in doubtful else 0.97, "s": float(i), "e": i + 1.0}
                        for i, w in enumerate(text.split())]
        utt = saywhat_provider.transcribe_utterance(self.rt, Recognizer(), "a.wav")
        make_pre_llm_call(self.rt)(user_message=utt["text"])
        return utt

    def reply(self, *answers):
        make_post_tool_call(self.rt)(tool_name="clarify", result=clarify_result(*answers))

    def states(self):
        return [(e["heard"], e["how"], e["status"], e["meant"]) for e in self.rt.words.entries()]


def test_a_word_settled_without_asking_is_kept_as_unconfirmed(store):
    s = Setup(store, {"write": -2})
    assert s.say(SAID, ["write"])["spans"] == []
    assert s.states() == [("write", "settled", "unconfirmed", None)]
    text = s.tools.command("review")
    assert '1. "write"  in: … sister is learning how to write this summer' in text and "Misread" not in text
    assert s.rt.dictionary.terms() == {} and s.rt.dictionary.corrections() == {}


def test_the_user_corrects_it_from_the_review(store):
    s = Setup(store, {"write": -2})
    s.say(SAID, ["write"])
    s.tools.command("review")
    assert 'you said "drive"' in s.tools.command("review 1 = drive")
    assert s.states() == [("write", "settled", "misread", "drive")]
    assert s.rt.dictionary.corrections() == {"write": {"drive": 1}}
    text = s.tools.command("review")
    assert '"write" -> "drive"  in: ' in text and "Not confirmed" not in text
    assert s.say(SAID, ["write"])["spans"]  # asked about from now on


def test_the_user_says_it_was_right(store):
    s = Setup(store, {"write": -2})
    s.say(SAID, ["write"])
    s.tools.command("review")
    assert "was right" in s.tools.command("review 1 ok")
    assert s.states()[0][2] == "right" and s.rt.dictionary.corrections() == {}
    assert "sounded unclear: write" in s.tools.command("review")


def test_numbers_refer_to_the_list_that_was_shown(store):
    s = Setup(store, {"write": -2, "read": -2})
    s.say(SAID, ["write"])
    s.tools.command("review")
    s.say("please read the last three messages to me", ["read"])
    s.tools.command("review 1 = drive")
    assert [e[2] for e in s.states()] == ["misread", "unconfirmed"]
    assert "not in the list" in s.tools.command("review 7 ok") and "Use /saywhat" in s.tools.command("review what")


def test_answers_to_questions_are_kept(store):
    s = Setup(store)
    utt = s.say("apply the cubectal patch to the zorblax server", ["cubectal", "zorblax"])
    s.reply((SENTENCE_Q, "apply the kubectl patch to the zorblax server"), (asked(utt, "zorblax"), "Zorbex"))
    assert [e[2:] for e in s.states()] == [("misread", "kubectl"), ("misread", "Zorbex")]
    groups = s.rt.words.misread(7)
    assert {g["meant"] for g in groups} == {"kubectl", "Zorbex"} and all(g["tip"] and g["context"] for g in groups)


def test_an_unanswered_question_stays_unconfirmed(store):
    s = Setup(store)
    s.say("ping the zorblax server now", ["zorblax"])
    assert s.states() == [("zorblax", "asked", "unconfirmed", None)]


def test_saying_a_word_again_is_not_a_second_entry(store):
    s = Setup(store)
    utt = s.say("ping the zorblax server now", ["zorblax"])
    s.reply((asked(utt, "zorblax"), REPEAT_CHOICE))
    s.say("zorbex")
    assert s.states() == [("zorblax", "asked", "misread", "zorbex")]


def test_a_taught_fix_is_counted_as_misread(store):
    s = Setup(store)
    for _ in range(3):
        s.rt.dictionary.record_correction("cubectal", "kubectl")
    s.say("run cubectal, please", ["cubectal,", "cubectal"])
    s.say("run cubectal again", ["cubectal"])
    assert s.states() == [("cubectal", "fixed", "misread", "kubectl")] * 2
    assert '"cubectal" -> "kubectl" (2 times)' in s.tools.command("review")


def test_practice_and_old_entries_are_left_out(store, monkeypatch):
    s = Setup(store)
    s.rt.set_practice_target("ping the zorblax")
    s.say("ping the zorblax server now", ["zorblax"])
    assert s.states() == []
    s.rt.set_practice_target(None)
    s.say("ping the zorblax server now", ["zorblax"])
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 31 * 86400)
    assert s.states() == []


def test_clear(store):
    s = Setup(store)
    s.say("ping the zorblax server now", ["zorblax"])
    assert "Cleared" in s.tools.command("review clear") and "No doubtful words" in s.tools.command("review")


def test_a_failing_log_does_not_cost_the_dictation(store, monkeypatch):
    s = Setup(store)
    monkeypatch.setattr(s.rt.words, "log", lambda *a: 1 / 0)
    assert s.say("ping the zorblax server now", ["zorblax"])["text"]


def test_daily_report_names_words_but_never_their_sentence(tmp_path, monkeypatch, capsys):
    shared = SharedCoachingStore(tmp_path / "shared.json")
    s = Setup(shared)
    utt = s.say("ping the zorblax server now", ["zorblax"])
    s.reply((asked(utt, "zorblax"), "Zorbex"))
    s.say("open the quixel drawer now", ["quixel"])
    monkeypatch.setattr("sys.argv", ["daily.py", "--coaching-store", str(shared.path)])
    daily_main()
    out = capsys.readouterr().out
    assert '"zorblax" -> "Zorbex"' in out and "1 more not confirmed" in out
    assert "server" not in out and "quixel" not in out


@pytest.mark.parametrize("pick, state", [("zorbex", ("misread", "zorbex")), ("Something else", ("unconfirmed", None))])
def test_phone_recordings_are_reviewed_too(store, tmp_path, pick, state):
    import json
    from saywhat import voice_inbox
    from saywhat.provider import transcribe_utterance
    rt = voice_inbox.InboxRuntime(store, lambda key, default: default)
    rt.sentences = Model(write=-2)
    text = "please write a note about the big zorblax server for my team today"

    class Recognizer:
        def words(self, *a, **k):
            return [{"w": w, "p": 0.3 if w in ("write", "zorblax") else 0.97, "s": float(i), "e": i + 1.0}
                    for i, w in enumerate(text.split())]
    inbox = voice_inbox.VoiceInbox(rt, lambda path: transcribe_utterance(rt, Recognizer(), path), tmp_path)
    rid = inbox.receive(b"audio")
    assert inbox.wait(rid, 5)
    assert len(inbox.questions(rid)) == 1
    inbox.settle(rid, [pick])
    entries = rt.words.entries()
    assert [(e["heard"], e["status"], e["source"]) for e in entries][0] == ("write", "unconfirmed", "phone")
    assert (entries[1]["status"], entries[1]["meant"]) == state
    (saved,) = tmp_path.glob("*.json")
    assert [u["heard"] for u in json.loads(saved.read_text())["unclear"]] == ["write", "zorblax"]
