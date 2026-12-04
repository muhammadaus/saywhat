import json

from saywhat.coaching import PromptLog, review_prompt
from saywhat.confidence import analyze
from saywhat.hooks import SENTENCE_Q, make_post_tool_call, make_pre_llm_call
from saywhat.runtime import Runtime
from saywhat.tools import Tools
from test_confidence import WORDS

CLEAN = "Fix the Safari export button without changing the public API, and add a regression test."
RAMBLING = ("So um I was looking at the the login page and it kind of breaks on Safari, you know, "
            "and the button does nothing. Maybe you could fix it?")


def habits(review):
    return {h["habit"] for h in review["habits"]}


def runtime(store, **settings):
    return Runtime(store, lambda key, default: settings.get(key, default))


def tools_for(rt):
    return Tools(rt, lambda path: None, lambda name, args: json.dumps({"success": False}))


def test_clean_prompt_scores_full_marks():
    r = review_prompt(CLEAN)
    assert r["score"] == 100 and r["habits"] == []
    assert "Led with the ask." in r["strengths"]


def test_rambling_prompt_names_its_habits_with_evidence():
    r = review_prompt(RAMBLING)
    assert {"fillers", "restarts", "buried_ask"} <= habits(r)
    fillers = next(h for h in r["habits"] if h["habit"] == "fillers")
    assert {"um", "you know", "kind of"} <= set(fillers["evidence"]) and fillers["tip"]
    assert r["score"] < 80


def test_vague_prompt_without_an_ask():
    r = review_prompt("It is broken again. The thing from yesterday. I think the cache.")
    assert {"no_clear_ask", "vague_reference"} <= habits(r)


def test_self_correction_and_chained_steps():
    r = review_prompt("Use Postgres for this, no wait, use SQLite, and then add a migration and then "
                      "update the README and also write tests and then push it")
    assert {"self_corrections", "many_steps"} <= habits(r)
    assert "many_steps" not in habits(review_prompt(
        "First add a migration, then update the README, then write tests, and also push it."))


def test_long_prompt_without_constraints_or_short_sentences():
    r = review_prompt("I have been working on the payments service for a while and there are a lot of "
                      "retries happening in the worker queue which is backed by redis and I noticed latency "
                      "spikes during peak hours. Can you investigate why?")
    assert {"run_on", "no_constraints", "buried_ask"} <= habits(r)


def test_words_inside_other_words_are_not_flagged():
    r = review_prompt("Summarize the umbrella insurance erratum and the likelihood table.")
    assert "fillers" not in habits(r)


def test_pacing_from_word_timings():
    words = [{"w": w, "p": 0.9, "s": i * 0.25, "e": i * 0.25 + 0.2} for i, w in enumerate(
        "Deploy the staging build and then".split())]
    words += [{"w": "restart", "p": 0.9, "s": 4.45, "e": 4.7}, {"w": "nginx.", "p": 0.9, "s": 4.8, "e": 5.2}]
    r = review_prompt("Deploy the staging build and then restart nginx.", words)
    pauses = next(h for h in r["habits"] if h["habit"] == "long_pauses")
    assert pauses["evidence"] == ['3.0s after "then"']
    # zeroed timings (as in tests and some providers) say nothing about pace
    assert "long_pauses" not in habits(review_prompt("Deploy the staging build and then restart nginx.",
                                                     [{**w, "s": 0.0, "e": 0.0} for w in words]))


def test_short_replies_are_not_reviewed():
    assert review_prompt("yes do it") is None


def test_log_keeps_only_the_latest_text(store):
    log = PromptLog(store)
    log.record(review_prompt(RAMBLING), RAMBLING, "voice")
    log.record(review_prompt(CLEAN), CLEAN, "voice")
    assert log.last()["text"] == CLEAN
    assert all("text" not in r for r in store.get("prompt_reviews"))
    s = log.summary()
    assert s["prompts_reviewed"] == 2 and s["average"] == (review_prompt(RAMBLING)["score"] + 100) // 2


def test_recurring_habits_need_two_prompts(store):
    log = PromptLog(store)
    for _ in range(3):
        log.record(review_prompt(RAMBLING), RAMBLING, "voice")
    log.record(review_prompt(CLEAN), CLEAN, "voice")
    recurring = {r["habit"]: r for r in log.summary()["recurring"]}
    assert recurring["fillers"]["in_prompts"] == 3 and recurring["fillers"]["of"] == 4


def test_dictated_prompt_is_reviewed_without_changing_the_turn(store):
    rt = runtime(store)
    utt = analyze([{"w": w, "p": 0.95, "s": 0.0, "e": 0.0} for w in RAMBLING.split()],
                  vocabulary=[], corrections={}, auto={}, threshold=0.6)
    rt.remember(utt)
    assert make_pre_llm_call(rt)(user_message=utt["text"]) is None  # confident dictation: no context added
    last = rt.prompts.last()
    assert last["source"] == "voice" and "fillers" in {h["habit"] for h in last["habits"]}


def test_typed_prompts_only_when_enabled(store):
    rt = runtime(store)
    make_pre_llm_call(rt)(user_message=RAMBLING)
    assert rt.prompts.last() is None
    rt = runtime(store, coach_prompts="all")
    make_pre_llm_call(rt)(user_message=RAMBLING)
    make_pre_llm_call(rt)(user_message=RAMBLING)  # the same message again is not counted twice
    assert rt.prompts.last()["source"] == "typed" and rt.prompts.summary()["prompts_reviewed"] == 1
    rt = runtime(store, coach_prompts="off")
    make_pre_llm_call(rt)(user_message=CLEAN)
    assert rt.prompts.last()["text"] == RAMBLING


def test_confirmed_sentence_replaces_the_heard_review(store):
    rt = runtime(store)
    d = rt.dictionary
    utt = analyze(WORDS, vocabulary=d.vocabulary(), corrections={}, auto={}, threshold=0.6)
    assert utt["spans"]
    rt.remember(utt)
    make_pre_llm_call(rt)(user_message=utt["text"])
    meant = "Apply the kubectl manifest to the EKS cluster, then rerun the terraform plan with pgvector enabled."
    make_post_tool_call(rt)(tool_name="clarify", result=json.dumps({"responses": [
        {"question": SENTENCE_Q, "status": "answered", "user_response": meant}]}))
    assert rt.prompts.last()["text"] == meant
    assert rt.prompts.summary()["prompts_reviewed"] == 1


def test_practice_attempts_are_not_coached(store):
    rt = runtime(store)
    rt.set_practice_target("Apply the kubectl manifest")
    utt = analyze(WORDS, vocabulary=[], corrections={}, auto={}, threshold=0.6)
    rt.remember(utt)
    make_pre_llm_call(rt)(user_message=utt["text"])
    assert rt.prompts.last() is None


def test_prompt_coach_tool_and_command(store):
    rt = runtime(store)
    tools = tools_for(rt)
    assert not json.loads(tools.prompt_coach({"action": "last"}))["success"]
    rt.prompts.record(review_prompt(RAMBLING), RAMBLING, "voice")
    out = json.loads(tools.prompt_coach({"action": "last"}))
    assert out["success"] and out["review"]["text"] == RAMBLING and "tighter version" in out["coach"]
    assert json.loads(tools.prompt_coach({"action": "summary"}))["prompts_reviewed"] == 1
    assert json.loads(tools.progress({}))["prompting"]["prompts_reviewed"] == 1
    text = tools.command("coach")
    assert "Filler words" in text and "clarity" in text
    assert "prompts reviewed: 1" in tools.command("")
    assert tools.command("coach clear").startswith("Cleared")
    assert rt.prompts.last() is None
