"""Asking back only when the whole message leaves the meaning unclear (the ask_back setting)."""

import pytest

from saywhat.confidence import analyze
from saywhat.hooks import SENTENCE_Q, make_pre_llm_call
from saywhat.runtime import Runtime


def context(store, text, doubtful=(), **settings):
    """What the agent is told about a dictated ``text`` whose ``doubtful`` words were heard at 30%."""
    rt = Runtime(store, lambda key, default: settings.get(key, default))
    d = rt.dictionary
    words = [{"w": w, "p": 0.3 if w in doubtful else 0.97, "s": float(i), "e": i + 0.5}
             for i, w in enumerate(text.split())]
    rt.remember(analyze(words, vocabulary=d.vocabulary(), corrections=d.corrections(), auto=d.auto_corrections(3),
                        threshold=0.6, personal=d.prompt_terms(40), known=tuple(d.terms()), rejected=d.rejected(),
                        unfamiliar_below=0.45))
    return make_pre_llm_call(rt)(user_message=text)["context"]


def test_the_whole_message_is_read_before_asking(store):
    Runtime(store, lambda k, d: d).dictionary.add_terms(["pull request"])
    text = context(store, "review the full request and merge it")
    assert text.index("read the whole message") < text.index("Call the `clarify` tool")
    assert "do not call `clarify`" in text and "Before doing anything else" not in text
    assert SENTENCE_Q in text  # the questions are ready for when it is still unclear


def test_dictionary_terms_are_marked_as_evidence(store):
    d = Runtime(store, lambda k, dflt: dflt).dictionary
    d.add_terms(["pull request"])
    assert "pull requests (in the user's dictionary) | full requests\n" in context(store, "review the full requests")


def test_a_term_the_model_suggested_is_not_marked(store):
    Runtime(store, lambda k, d: d).dictionary.suggest_correction("cubectal", "kubectl")
    text = context(store, "run cubectal now", doubtful=["cubectal"])
    assert "kubectl" in text and "(in the user's dictionary)" not in text


def test_an_unknown_word_can_be_settled_by_context_too(store):
    text = context(store, "book the zorblax room", doubtful=["zorblax"])
    assert "nothing similar is known\n" in text and "What did you mean by 'zorblax' in: book the zorblax room" in text


@pytest.mark.parametrize("value", ["always", "Always"])
def test_always_asks_about_every_doubtful_word(store, value):
    Runtime(store, lambda k, d: d).dictionary.add_terms(["pull request"])
    text = context(store, "review the full request and merge it", ask_back=value)
    assert "Confirm before acting on it." in text and "Before doing anything else, call the `clarify`" in text
    assert "whole message" not in text and "(in the user's dictionary)" not in text
