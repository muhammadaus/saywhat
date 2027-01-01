import json

from saywhat.coaching import PromptLog, review_prompt
from saywhat.confidence import analyze
from saywhat.hooks import (SENTENCE_Q, WORD_BY_WORD, make_post_tool_call,
                           make_pre_llm_call)
from conftest import asked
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
    store.set("setup_offered", True)  # the one-time first-use suggestion is tested in test_setup.py
    utt = analyze([{"w": w, "p": 0.95, "s": 0.0, "e": 0.0} for w in RAMBLING.split()],
                  vocabulary=[], corrections={}, auto={}, threshold=0.6)
    rt.remember(utt)
    assert make_pre_llm_call(rt)(user_message=utt["text"]) is None  # confident dictation: no context added
    last = rt.prompts.last()
    assert last["source"] == "voice" and "fillers" in {h["habit"] for h in last["habits"]}


def test_typed_prompts_are_coached_by_default(store):
    rt = runtime(store)
    assert make_pre_llm_call(rt)(user_message=RAMBLING) is None  # typed text passes through untouched
    make_pre_llm_call(rt)(user_message=RAMBLING)  # the same message again is not counted twice
    assert rt.prompts.last()["source"] == "typed" and rt.prompts.summary()["prompts_reviewed"] == 1
    assert rt.pending_clarification() is None  # no recognition questions for typed text
    assert rt.prompts.summary()["sources"] == {"typed": 1}
    rt = runtime(store, coach_prompts="voice")
    make_pre_llm_call(rt)(user_message=CLEAN)
    assert rt.prompts.last()["text"] == RAMBLING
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


def test_coaching_request_preserves_previous_prompt(store):
    rt = runtime(store)
    pre = make_pre_llm_call(rt)
    pre(user_message=RAMBLING)
    pre(user_message="How could I have phrased that better?")
    out = json.loads(tools_for(rt).prompt_coach({"action": "last"}))
    assert out["review"]["text"] == RAMBLING
    assert rt.prompts.summary()["prompts_reviewed"] == 1
    pre(user_message=CLEAN)
    assert rt.prompts.last()["text"] == CLEAN


def test_word_confirmation_replaces_review(store):
    rt = runtime(store)
    words = [{"w": w, "p": p, "s": 0.0, "e": 0.0} for w, p in
             [("Deploy", .99), ("to", .99), ("the", .99), ("x", .34),
              ("cluster,", .99), ("then", .99), ("restart", .99), ("nginx.", .99)]]
    utt = analyze(words, vocabulary=rt.dictionary.vocabulary(), corrections={}, auto={}, threshold=.6)
    assert any(sp["heard"] == "x" for sp in utt["spans"])
    rt.remember(utt)
    make_pre_llm_call(rt)(user_message=utt["text"])
    post = make_post_tool_call(rt)
    post(tool_name="clarify", result=json.dumps({"responses": [
        {"question": SENTENCE_Q, "status": "answered", "user_response": WORD_BY_WORD}]}))
    post(tool_name="clarify", result=json.dumps({"responses": [
        {"question": asked(utt, "x"), "status": "answered", "user_response": "EKS"}]}))
    assert rt.prompts.last()["text"] == "Deploy to the EKS cluster, then restart nginx."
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
    assert out["success"] and out["review"]["text"] == RAMBLING and "record_nuance" in out["coach"]
    assert {h["habit"] for h in out["review"]["word_level"]} >= {"fillers"}
    assert {h["habit"] for h in out["review"]["prompt_level"]} >= {"restarts", "buried_ask"}
    assert json.loads(tools.prompt_coach({"action": "summary"}))["prompts_reviewed"] == 1
    text = tools.command("coach")
    assert "Filler words" in text and "prompt score" in text and "Word level:" in text
    assert "prompt coaching: 1 prompts reviewed" in tools.command("")
    assert tools.command("coach clear").startswith("Cleared")
    assert rt.prompts.last() is None


def test_word_level_nuance_checks():
    r = review_prompt("Just quickly handle the errors in the uploader and make it a bit faster. "
                      "It should never fail. Sorry if this is a dumb question.")
    by = {h["habit"]: h for h in r["habits"]}
    assert {"minimizers", "fuzzy_verbs", "absolutes", "undercutting"} <= by.keys()
    assert all(by[k]["level"] == "words" for k in ("minimizers", "fuzzy_verbs", "absolutes", "undercutting"))
    assert "handle" in by["fuzzy_verbs"]["evidence"] and "never" in by["absolutes"]["evidence"]
    assert "Precise wording" not in " ".join(r["strengths"])


def test_coach_shows_prompt_quality_and_latest_pronunciation_without_daily_mode(store):
    rt = runtime(store)
    tools = tools_for(rt)
    rt.prompts.record(review_prompt(RAMBLING), RAMBLING, "typed")
    heard = "I think so. Are you sure?"
    rt.remember({"id": "voice1", "raw_text": heard, "text": heard, "spans": [],
                 "pronunciation": {"text": "I think so.", "phoneme_accuracy": 85, "words": []}})
    out = tools.command("coach")
    assert "prompt score" in out
    assert "Pronunciation (latest voice note)" in out
    assert f"I heard: {heard}" in out and "85/100" in out
    assert "85/100" in tools.command("coach summary")
    assert tools.command("coach clear") == "Cleared your prompt coaching history."
    out = tools.command("coach")
    assert "No prompt reviewed yet" in out and "85/100" in out


def test_coach_daily_offers_opt_in_options_without_changing_state(store):
    rt = runtime(store)
    tools = tools_for(rt)
    before = dict(store.data)
    out = tools.command("coach daily")
    assert "Would you like" in out and "off" in out and "local" in out
    assert "Telegram" in out and "Discord" in out and "exact destination" in out
    assert store.data == before and rt.practice_target() is None


def test_every_habit_has_a_level_label_and_tip():
    from saywhat.coaching import LABELS, TIPS, WEIGHTS
    assert set(LABELS) == set(TIPS) == set(WEIGHTS)


def test_nuance_read_records_known_tags_only(store):
    rt = runtime(store)
    tools = tools_for(rt)
    assert json.loads(tools.prompt_coach({"action": "record_nuance", "tags": ["loaded_word"]}))["recorded"] == []
    for _ in range(2):
        rt.prompts.record(review_prompt(CLEAN), CLEAN, "voice")
        out = json.loads(tools.prompt_coach({"action": "record_nuance",
                                             "tags": ["tone_too_soft", "made_up", "tone_too_soft", 3]}))
        assert out["recorded"] == ["tone_too_soft"]
    assert rt.prompts.last()["nuance"][0]["level"] == "words"
    recurring = {r["habit"]: r for r in rt.prompts.summary()["recurring"]}
    assert recurring["tone_too_soft"]["in_prompts"] == 2
    assert recurring["tone_too_soft"]["found_by"] == "agent's nuance read"
    assert "from the agent's nuance read" in tools.command("coach")


def test_coaching_stays_out_of_recognition_and_practice(store):
    """Phrasing coaching never reports pronunciation/pace, never touches the dictionary, and keeps its
    own score name and report, so it can't be confused with practice or recognition."""
    from saywhat import schemas
    rt = runtime(store)
    tools = tools_for(rt)
    words = [{"w": w, "p": 0.2, "s": i * 0.1, "e": i * 0.1 + 0.08} for i, w in enumerate(CLEAN.split())]
    utt = analyze(words, vocabulary=[], corrections={}, auto={}, threshold=0.6)
    rt.remember(utt)
    make_pre_llm_call(rt)(user_message=utt["text"])
    last = rt.prompts.last()
    assert "wpm" not in last and not any(h["habit"] in {"fast_pace"} for h in last["habits"])
    assert rt.dictionary.terms() == {}
    assert "prompting" not in json.loads(tools.progress({}))
    assert "clarity" not in tools.command("coach")
    assert set(schemas.PROMPT_COACH["parameters"]["properties"]["tags"]["items"]["enum"]) == set(
        __import__("saywhat.coaching", fromlist=["NUANCE_TAGS"]).NUANCE_TAGS)


def test_word_confirmation_keeps_learned_corrections(store):
    from saywhat.confidence import confirmed_text
    words = [{"w": w, "p": p, "s": 0.0, "e": 0.0} for w, p in
             [("Run", .99), ("cube", .5), ("cuddle", .5), ("on", .99), ("the", .99), ("x", .34),
              ("cluster.", .99)]]
    utt = analyze(words, vocabulary=runtime(store).dictionary.vocabulary(), corrections={},
                  auto={"cube cuddle": "kubectl"}, threshold=.6)
    assert utt["auto"] and any(sp["heard"] == "x" for sp in utt["spans"])
    assert confirmed_text(utt, {"x": "EKS"}) == "Run kubectl on the EKS cluster."
    assert confirmed_text(utt, {}) == utt["text"]
