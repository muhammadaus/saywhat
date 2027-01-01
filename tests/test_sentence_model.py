"""Everyday words that fit their sentence are not asked about (confidence.settle_by_context)."""

import time

import pytest

from saywhat import provider as saywhat_provider
from saywhat.confidence import analyze, drop_recited_hint, settle_by_context
from saywhat.context import SentenceModel
from saywhat.dictionary import seed_lexicon
from saywhat.hooks import make_pre_llm_call
from saywhat.runtime import Runtime

SAID = "please read the last three messages to me now"


class Model:
    def __init__(self, **fits):
        self.fits = fits

    def fit(self, left, text, right):
        return self.fits.get(text, -20.0)

    def ordinary(self, text):
        return text in self.fits


def heard(text, doubtful, vocabulary=(), **kw):
    words = [{"w": w, "p": 0.3 if w.strip(".,") in doubtful else 0.97, "s": i, "e": i + 1}
             for i, w in enumerate(text.split())]
    return analyze(words, vocabulary=vocabulary, corrections=kw.pop("corrections", {}), auto={}, threshold=0.6,
                   unfamiliar_below=0.45, **kw)


def left_to_ask(utt, model, own=()):
    settle_by_context(utt, model, own)
    return [sp["heard"] for sp in utt["spans"]]


def test_an_everyday_word_that_fits_is_not_asked():
    utt = heard(SAID, ["read"])
    assert utt["spans"] and left_to_ask(utt, Model(read=-2)) == []
    assert [sp["heard"] for sp in utt["settled"]] == ["read"] and utt["text"] == SAID and utt["readings"] == []


def test_a_word_that_does_not_fit_or_cannot_be_judged_is_asked():
    assert left_to_ask(heard(SAID, ["read"]), Model(read=-12)) == ["read"]
    assert left_to_ask(heard(SAID, ["read"]), Model(read=None)) == ["read"]


def test_a_technical_sound_alike_needs_a_better_fit():
    def ask(fit, own=()):
        return left_to_ask(heard("open the store page and check it", ["store"], [("S3", ())]), Model(store=fit), own)
    assert ask(-4) == [] and ask(-6) == ["store"] and ask(-4, own=["S3"]) == ["store"]


def test_another_everyday_word_must_fit_clearly_worse():
    def ask(other):
        utt = heard(SAID, ["read"], alt_text=SAID.replace("read", "send"))
        return left_to_ask(utt, Model(read=-3, send=other))
    assert ask(-9) == [] and ask(-4) == ["read"]


def test_what_the_user_taught_is_still_asked():
    utt = heard(SAID, ["read"], corrections={"read": {"rename": 1}})
    assert left_to_ask(utt, Model(read=-1, rename=-15)) == ["read"]


def test_an_unclear_message_is_no_evidence():
    utt = heard("bring three apples and pears home", ["bring", "apples", "pears"])
    assert len(utt["spans"]) == 3
    assert len(left_to_ask(utt, Model(bring=-1, apples=-1, pears=-1))) == 3


@pytest.mark.parametrize("text", ["to Cloudflare", "webhook"])
def test_a_known_term_heard_exactly_is_not_unfamiliar(text):
    assert heard(f"{text} it goes", text.split(), seed_lexicon())["spans"] == []


@pytest.mark.parametrize("said, kept", [
    ("see you Monday. token, pull request, EKS,", "see you Monday."),
    ("see you Monday. pull request, EKS, slot, gas", "see you Monday."),
    ("see you Monday. token, pull request, EKS, slot,", "see you Monday."),
    ("store the token, pull request", "store the token, pull request"),
    ("compare EKS, token, slot", "compare EKS, token, slot"),
    ("token, pull request, EKS are my terms", "token, pull request, EKS are my terms")])
def test_a_recited_dictionary_is_removed(said, kept):
    words = [{"w": w, "p": 0.9, "s": 0, "e": 1} for w in said.split()]
    left = drop_recited_hint(words, ["token", "pull request", "EKS", "slot machine", "gas"]
                             if "slot," in said and "gas" not in said else ["token", "pull request", "EKS", "slot", "gas"])
    assert " ".join(w["w"] for w in left) == kept


@pytest.mark.parametrize("settings, asked", [({}, False), ({"ask_back": "always"}, True), ({"language": "de"}, True)])
def test_settings(store, settings, asked):
    class Recognizer:
        def words(self, *a, **k):
            return [{"w": w, "p": 0.3 if w == "read" else 0.97, "s": i, "e": i + 1} for i, w in enumerate(SAID.split())]
    rt = Runtime(store, lambda key, default: settings.get(key, default))
    rt.sentences = Model(read=-2)
    rt.store.set("setup_offered", True)
    utt = saywhat_provider.transcribe_utterance(rt, Recognizer(), "a.wav")
    assert bool(utt["spans"]) is asked
    context = make_pre_llm_call(rt)(user_message=SAID)["context"]
    assert ("clarify" in context) is asked
    if not asked:
        assert 'fitting the sentence: "read"' in context


def test_dictation_does_not_wait_for_the_download(monkeypatch):
    def slow(local):
        if local:
            raise FileNotFoundError
        time.sleep(0.2)
        raise OSError("offline")
    monkeypatch.setattr(SentenceModel, "_open", staticmethod(slow))
    model, start = SentenceModel(), time.time()
    assert model.fit(["a"], "b", ["c"]) is None and model.ordinary("b") is False
    assert time.time() - start < 0.15
    model._download.join()
    assert model._loaded is False and model.fit(["a"], "b", ["c"]) is None
