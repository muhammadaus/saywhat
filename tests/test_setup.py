"""Making your own dictionary: the first-use suggestion, bulk adding, and what it does for recognition."""

import json

import pytest

from saywhat.confidence import analyze
from saywhat.dictionary import HINT_TERMS, PersonalDictionary, recognizer_hint
from saywhat.hooks import make_pre_llm_call
from saywhat.runtime import Runtime
from test_provider import FakeRecognizer, provider  # noqa: F401  (fixture)
from test_tools import call, make


def words(text, p=0.97):
    return [{"w": w, "p": p, "s": float(i), "e": i + 0.5} for i, w in enumerate(text.split())]


def run(store, text, p=0.97, **kw):
    d = PersonalDictionary(store)
    return analyze(words(text, p), vocabulary=d.vocabulary(), corrections=d.corrections(), auto=d.auto_corrections(3),
                   threshold=0.6, rejected=d.rejected(), personal=d.prompt_terms(40), known=tuple(d.terms()), **kw)


def say(rt, text, p=0.97):
    rt.remember(analyze(words(text, p), vocabulary=[], corrections={}, auto={}, threshold=0.6))
    return make_pre_llm_call(rt)(user_message=text)


def test_nothing_is_preset(store, provider):  # noqa: F811
    rt = Runtime(store, lambda key, default: default)
    rec = FakeRecognizer("open the full request")
    u = provider.transcribe_utterance(rt, rec, "a.wav")
    assert rec.calls[0]["hotwords"] is None and u["spans"] == [] and rt.dictionary.terms() == {}


def test_setup_is_suggested_once_on_the_first_dictation(store):
    rt = Runtime(store, lambda key, default: default)
    assert make_pre_llm_call(rt)(user_message="typed text") is None
    assert "/saywhat setup" in say(rt, "deploy the service")["context"]
    assert say(rt, "now restart it") is None


def test_setup_is_not_suggested_to_someone_with_a_dictionary(store):
    rt = Runtime(store, lambda key, default: default)
    rt.dictionary.add_terms(["pull request"])
    assert say(rt, "deploy the service") is None


def test_setup_command(store):
    rt, tools, _ = make(store)
    assert "separated by commas" in tools.command("setup") and rt.dictionary.terms() == {}
    assert "make your own dictionary" in tools.command("")
    out = tools.command("setup pull request, pgvector,, pgvector, " + "x" * 65)
    assert "Added 2" in out and "Skipped 1" in out
    assert list(rt.dictionary.terms()) == ["pull request", "pgvector"]
    assert "make your own dictionary" not in tools.command("")


def test_agent_can_add_the_terms_the_user_agreed_to(store):
    rt, tools, _ = make(store)
    assert call(tools.dictionary, action="add", terms=["EKS", 5, "EKS"])["new"] == ["EKS"]
    assert call(tools.dictionary, action="add", terms="EKS")["success"] is False
    assert call(tools.dictionary, action="add", term="Helm")["added"] == "Helm"


def test_hint_is_one_short_sentence():
    assert recognizer_hint([]) is None
    assert recognizer_hint(["pgvector", "EKS"]) == "Vocabulary: EKS, pgvector."
    assert recognizer_hint([f"t{i}" for i in range(99)]).count(",") == HINT_TERMS - 1
    assert len(recognizer_hint(["x" * 60] * 40)) < 620


@pytest.mark.parametrize("heard, meant", [("full request", "pull request"), ("polar requests", "pull requests"),
                                          ("poor request", "pull request"), ("poll requests", "pull requests")])
def test_near_misses_of_your_phrases_are_asked_about_even_when_confident(store, heard, meant):
    PersonalDictionary(store).add_terms(["pull request"])
    u = run(store, f"please open the {heard} now")  # issue #8
    assert [sp["heard"] for sp in u["spans"]] == [heard]
    assert u["readings"][0] == f"please open the {meant} now" and u["auto"] == []


@pytest.mark.parametrize("text", ["open the pull requests", "send a request", "handle the new request",
                                  "that was taken from the texts", "one more full, request it"])
def test_ordinary_words_are_not_questioned(store, text):
    PersonalDictionary(store).add_terms(["pull request", "token", "test"])
    assert run(store, text)["spans"] == []


def test_phrase_is_asked_not_rewritten_until_confirmed(store):
    d = PersonalDictionary(store)
    d.add_terms(["pull request"])
    u = run(store, "log the full request body", p=0.5, alt_text="log the pull request body", infer_above=0.5)
    assert u["text"] == "log the full request body"
    for _ in range(3):
        d.record_correction("full request", "pull request")
    assert run(store, "open the full request")["text"] == "open the pull request"
    d.reject("full request", "pull request")
    u = run(store, "log the full request body")
    assert u["text"] == "log the full request body" and u["spans"] == []


def test_your_own_words_need_less_certainty(store):
    PersonalDictionary(store).add_terms(["merge conflict"])
    assert run(store, "merge", p=0.2, unfamiliar_below=0.45)["spans"] == []
    assert run(store, "merge", p=0.05, unfamiliar_below=0.45)["spans"]
    assert run(store, "zorblax", p=0.2, unfamiliar_below=0.45)["spans"]


def test_the_hint_is_sent_once(store, provider):  # noqa: F811
    from saywhat.hooks import make_pre_transcription
    rt = Runtime(store, lambda key, default: default)
    rt.dictionary.add_terms(["pull request", "pgvector"])
    rec = FakeRecognizer("open it", "open it")
    provider.transcribe_utterance(rt, rec, "a.wav", prompt=make_pre_transcription(rt)(prompt="Team chat.")["prompt"])
    assert rec.calls[0]["prompt"] == "Team chat." and "pull request" in rec.calls[0]["hotwords"]
