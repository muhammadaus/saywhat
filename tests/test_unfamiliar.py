"""Asking about words nothing is known for: repeat or spell, then learn them."""

import json

from saywhat.calibration import Calibrator
from saywhat.confidence import analyze
from saywhat.hooks import (REPEAT_CHOICE, SENTENCE_Q, make_post_tool_call, make_pre_llm_call,
                           word_question)
from saywhat.runtime import Runtime
from saywhat.tools import Tools
from test_hooks import clarify_result


def words(*pairs):
    return [{"w": w, "p": p, "s": float(i), "e": i + 0.5} for i, (w, p) in enumerate(pairs)]


MSG = words(("Ping", .97), ("the", .99), ("zorblax", .31), ("server", .95), ("now.", .93))


def utterance(rt, ws, alt=None):
    """What the provider builds, with the runtime's settings."""
    d = rt.dictionary
    u = analyze(ws, vocabulary=d.vocabulary(), corrections=d.corrections(),
                auto=d.auto_corrections(rt.setting("auto_correct_after")), threshold=rt.setting("threshold"),
                alt_text=alt, known=tuple(d.terms()), unfamiliar_below=rt.setting("ask_unfamiliar_below"),
                infer_above=rt.setting("auto_correct_confidence"), calibrator=rt.calibrator,
                rejected=d.rejected())
    rt.remember(u)
    return u


def setup(store):
    rt = Runtime(store, lambda key, default: default)
    u = utterance(rt, MSG)
    ctx = make_pre_llm_call(rt)(user_message=u["text"])
    return rt, u, ctx


def test_unfamiliar_word_without_candidates_is_asked(store):
    rt, u, ctx = setup(store)
    assert [(sp["heard"], sp["kind"]) for sp in u["spans"]] == [("zorblax", "unfamiliar")]
    text = ctx["context"]
    assert word_question("zorblax") in text and REPEAT_CHOICE in text and "spell" in text
    assert SENTENCE_Q not in text  # nothing to choose between: no sentence question


def test_disabled_it_passes_as_heard(store):
    u = analyze(MSG, vocabulary=[], corrections={}, auto={}, threshold=0.6)
    assert u["spans"] == []


def test_unclear_function_words_and_fillers_are_not_asked(store):
    u = analyze(words(("so", .2), ("um", .1), ("deploy", .95), ("the", .3), ("app", .9)),
                vocabulary=[], corrections={}, auto={}, threshold=0.6, unfamiliar_below=0.45)
    assert u["spans"] == []


def test_spelled_answer_is_learned(store):
    rt, u, _ = setup(store)
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), "z-o-r-b-l-a-x-x")))
    assert rt.dictionary.corrections() == {"zorblax": {"zorblaxx": 1}}
    assert rt.last_utterance()["confirmed_text"] == "Ping the zorblaxx server now."
    assert rt.last_utterance()["resolved"]


def test_confirming_the_word_as_heard_adds_it_to_the_dictionary(store):
    rt, u, _ = setup(store)
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), "zorblax")))
    assert rt.dictionary.terms()["zorblax"]["source"] == "confirmed"
    assert utterance(rt, MSG)["spans"] == []  # never asked about again


def test_say_it_again_then_repeat_by_voice(store):
    rt, u, _ = setup(store)
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), REPEAT_CHOICE)))
    assert not rt.last_utterance()["resolved"] and rt.awaiting_repeat() is u
    again = utterance(rt, words(("Zorblacks.", .91)))
    ctx = make_pre_llm_call(rt)(user_message=again["text"])["context"]
    assert "not a new request" in ctx and '"Ping the Zorblacks server now."' in ctx
    assert u["resolved"] and u["confirmed_text"] == "Ping the Zorblacks server now."
    assert rt.dictionary.corrections() == {"zorblax": {"Zorblacks": 1}}
    assert rt.awaiting_repeat() is None


def test_repeat_by_spelling_it_out_loud(store):
    rt, u, _ = setup(store)
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), REPEAT_CHOICE)))
    spelled = utterance(rt, words(("Z.", .5), ("O.", .6), ("R.", .5), ("B.", .7), ("L.", .4), ("E.", .6), ("X.", .5)))
    ctx = make_pre_llm_call(rt)(user_message=spelled["text"])["context"]
    assert "spelled out" in ctx and u["confirmed_text"] == "Ping the zorblex server now."


def test_unclear_repeat_offers_both_hearings(store):
    rt, u, _ = setup(store)
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), REPEAT_CHOICE)))
    again = utterance(rt, words(("sorbacks", .3)))
    ctx = make_pre_llm_call(rt)(user_message=again["text"])["context"]
    assert json.dumps([{"question": word_question("zorblax"), "choices": ["sorbacks", "zorblax"]}]) in ctx
    assert not u["resolved"]
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), "Zorbex")))
    assert u["resolved"] and u["confirmed_text"] == "Ping the Zorbex server now."


def test_a_new_long_message_ends_the_wait(store):
    rt, u, _ = setup(store)
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((word_question("zorblax"), REPEAT_CHOICE)))
    new = utterance(rt, words(*[(w, .95) for w in "never mind, list the open pull requests instead".split()]))
    assert make_pre_llm_call(rt)(user_message=new["text"]) is None
    assert rt.awaiting_repeat() is None and new["consumed"]


def test_mixed_message_asks_sentence_and_unfamiliar_word_together(store):
    rt = Runtime(store, lambda key, default: default)
    u = utterance(rt, words(("Apply", .95), ("the", .99), ("cubectal", .54), ("patch", .95), ("to", .99),
                            ("zorblax", .3)))
    assert [sp["kind"] for sp in u["spans"]] == ["ambiguous", "unfamiliar"]
    ctx = make_pre_llm_call(rt)(user_message=u["text"])["context"]
    assert SENTENCE_Q in ctx and word_question("zorblax") in ctx
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result(
        (SENTENCE_Q, "Apply the kubectl patch to zorblax"), (word_question("zorblax"), "Zorbex")))
    assert u["confirmed_text"] == "Apply the kubectl patch to Zorbex"
    assert rt.dictionary.corrections() == {"cubectal": {"kubectl": 1}, "zorblax": {"Zorbex": 1}}


def test_mostly_unclear_audio_asks_for_the_whole_message(store):
    rt = Runtime(store, lambda key, default: default)
    u = utterance(rt, words(("grm", .2), ("deploy", .9), ("flarb", .3), ("nurt", .25), ("zib", .2)))
    ctx = make_pre_llm_call(rt)(user_message=u["text"])["context"]
    assert u["garbled"] and "say it again" in ctx and "clarify" not in ctx
    assert u["resolved"]


def test_kept_word_is_remembered_and_calibrates(store):
    """Choosing the word as heard over saywhat's best guess makes that pair ask-only."""
    rt = Runtime(store, lambda key, default: default)
    u = utterance(rt, words(("plot", .97), ("the", .99), ("x", .34), ("axis", .9)))
    make_pre_llm_call(rt)(user_message=u["text"])
    make_post_tool_call(rt)(tool_name="clarify", result=clarify_result((SENTENCE_Q, "plot the x axis")))
    assert rt.dictionary.rejected() == {"x": ["EKS"]}
    assert Calibrator(store).report()["best_guess_right"] == 0.0


def test_reject_tool_undoes_trust(store):
    rt = Runtime(store, lambda key, default: default)
    from test_inferred import ALT
    from test_confidence import WORDS
    u = utterance(rt, WORDS, alt=ALT)
    assert any(a.get("inferred") for a in u["auto"])
    ctx = make_pre_llm_call(rt)(user_message=u["text"])["context"]
    assert "saywhat_dictionary" in ctx and "reject" in ctx
    tools = Tools(rt, lambda path: {}, lambda *a, **k: "{}")
    out = json.loads(tools.dictionary({"action": "reject", "term": "pgvector", "heard_as": "vector"}))
    assert out["success"] and rt.dictionary.rejected() == {"vector": ["pgvector"]}
    assert rt.calibrator.report()["auto_rejected"] == 1
    assert "vector" in [sp["heard"] for sp in utterance(rt, WORDS, alt=ALT)["spans"]]


def test_word_by_word_with_an_unfamiliar_answer_waits_for_the_word_round(store):
    rt = Runtime(store, lambda key, default: default)
    u = utterance(rt, words(("Apply", .95), ("the", .99), ("cubectal", .54), ("patch", .95), ("to", .99),
                            ("zorblax", .3)))
    make_pre_llm_call(rt)(user_message=u["text"])
    post = make_post_tool_call(rt)
    from saywhat.hooks import WORD_BY_WORD
    post(tool_name="clarify", result=clarify_result((SENTENCE_Q, WORD_BY_WORD), (word_question("zorblax"), "Zorbex")))
    assert not u["resolved"]
    post(tool_name="clarify", result=clarify_result((word_question("cubectal"), "kubectl")))
    assert u["resolved"] and u["confirmed_text"] == "Apply the kubectl patch to Zorbex"
