"""The provider's two-pass flow with a stand-in recognizer (no audio or model needed)."""

import pytest

from saywhat.runtime import Runtime
from test_confidence import WORDS
from test_inferred import ALT


class FakeRecognizer:
    def __init__(self, *passes):
        self.passes = list(passes)
        self.calls = []

    def words(self, file_path, **kw):
        self.calls.append(kw)
        out = self.passes.pop(0)
        return out if isinstance(out, list) else [{"w": w, "p": 0.9, "s": 0, "e": 0} for w in out.split()]


@pytest.fixture
def provider(monkeypatch):
    from saywhat import provider
    monkeypatch.setattr(provider, "is_faster_whisper_model", lambda name: False)
    return provider


def test_relisten_lets_strong_evidence_correct_without_asking(store, provider):
    rt = Runtime(store, lambda key, default: default)
    rt.dictionary.add_term("pgvector")
    u = provider.transcribe_utterance(rt, FakeRecognizer(WORDS, ALT), "a.wav")
    assert [a["chosen"] for a in u["auto"] if a.get("inferred")] == ["kubectl", "pgvector"]
    assert [sp["heard"] for sp in u["spans"]] == ["x"]
    assert rt.calibrator.report()["auto_inferred"] == 2
    assert rt.dictionary.terms()["pgvector"]["seen"] == 1  # heard in use: reinforced


def test_setting_turns_inferred_corrections_off(store, provider):
    rt = Runtime(store, lambda key, default: 1.0 if key == "auto_correct_confidence" else default)
    u = provider.transcribe_utterance(rt, FakeRecognizer(WORDS, ALT), "a.wav")
    assert u["auto"] == [] and len(u["spans"]) == 3


def test_practice_neither_infers_nor_asks_about_unknown_words(store, provider):
    rt = Runtime(store, lambda key, default: default)
    rt.set_practice_target("ping the zorblax server")
    ws = [{"w": w, "p": p, "s": 0, "e": 0} for w, p in [("ping", .9), ("the", .9), ("zorblax", .3), ("server", .9)]]
    u = provider.transcribe_utterance(rt, FakeRecognizer(ws), "a.wav")
    assert u["auto"] == [] and u["spans"] == [] and not u["garbled"]
