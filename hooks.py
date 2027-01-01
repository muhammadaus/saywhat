"""Hermes hooks: bias recognition, ask before acting on uncertain dictation, learn from answers."""

from __future__ import annotations

import json
import re
import sqlite3

from .align import norm, normalize, replacements, tokens
from .confidence import confirmed_text, span_in_context
from .dictionary import HINT_TERMS, recognizer_hint
from .runtime import Runtime
from .spelling import parse_spelling

SENTENCE_Q = "saywhat: Which did you say?"
WORD_BY_WORD = "None of these: let me pick word by word"
REPEAT_CHOICE = "I'll say it again"
MAX_QUESTIONS = 5          # clarify asks at most this many questions per call
MAX_REPEAT_WORDS = 6       # a longer recording while waiting for a repeat is a new message
_WORD_Q = re.compile(r"^saywhat: What did you mean by '(.+?)'(?:\?| in: .*)$")
MAX_TERM_CHARS = 64        # longest word-level answer saywhat will learn
MAX_SENTENCE_CHARS = 1000  # longest sentence answer saywhat will diff against what it heard


def word_question(utt: dict, sp: dict) -> str:
    """Names the doubtful word and shows it between the words said before and after it."""
    around = span_in_context(utt, sp)
    if normalize(around) == normalize(sp["heard"]):  # nothing else was said
        return f"saywhat: What did you mean by '{sp['heard']}'?"
    return f"saywhat: What did you mean by '{sp['heard']}' in: {around}"


def make_pre_transcription(rt: Runtime):
    def pre_transcription(prompt=None, **kwargs):
        """Put the personal vocabulary in the recognizer prompt (most important last)."""
        terms = rt.dictionary.prompt_terms(HINT_TERMS)
        if not terms or rt.practice_target():  # practice is scored by a neutral listener
            return None
        vocab = recognizer_hint(terms)  # the saywhat provider recognizes this and does not send it twice
        return {"prompt": f"{prompt.strip()} {vocab}" if prompt and prompt.strip() else vocab}
    return pre_transcription


def _fixes_line(utt: dict) -> list[str]:
    lines = []
    learned = [a for a in utt["auto"] if not a.get("inferred")]
    inferred = [a for a in utt["auto"] if a.get("inferred")]
    if learned:
        lines.append("Already corrected from what the user taught saywhat before: "
                     + ", ".join(f'"{a["heard"]}" -> "{a["chosen"]}"' for a in learned))
    if inferred:
        lines.append("Corrected without asking because the evidence was strong ("
                     + ", ".join(f'"{a["heard"]}" -> "{a["chosen"]}" ({round(a["confidence"] * 100)}%)' for a in inferred)
                     + "). Mention these in one short line when you reply so the user can object. If the user "
                     "says one is wrong, call `saywhat_dictionary` with action \"reject\", term=<the correction> "
                     "and heard_as=<what was heard>, then use their wording.")
    return lines


def _settled_line(utt: dict) -> list[str]:
    """Words the sentence model cleared. The agent should not ask about them, but it knows what acting on one would do."""
    if not utt.get("settled"):
        return []
    return ["Heard faintly, but fitting the sentence: " + ", ".join(f'"{w}"' for w in dict.fromkeys(sp["heard"] for sp in utt["settled"]))
            + ". Do not ask about or mention these, unless the word decides what gets deleted, overwritten, sent, "
              "paid for, published or deployed."]


def _offer_setup(rt: Runtime, out: dict | None) -> dict | None:
    """Suggest once, on the first dictated message, that the user makes their own dictionary."""
    if rt.store.get("setup_offered", None) or not rt.dictionary.needs_setup():
        return out
    rt.store.set("setup_offered", True)
    offer = (
        "[saywhat] First dictation with saywhat. After you have dealt with the message, add one short line "
        "suggesting the user makes their own voice dictionary: about 10 to 40 words and phrases they say often and "
        "that get misheard, with `/saywhat setup pull request, pgvector, ...`. They can also ask you to suggest "
        "terms from their project. Do not add any terms unless they ask. Say this only once.")
    return {"context": f'{out["context"]}\n\n{offer}' if out else offer}


def _garbled_context(utt: dict) -> str:
    return "\n".join([
        "[saywhat] The user's message was dictated by voice and most of it could not be made out "
        "reliably, so do not act on it.", f'Heard (unreliable): "{utt["text"]}"',
        "Tell the user in one short line that you could not make out most of the message, show what was "
        "heard, and ask them to say it again (a little slower, or closer to the microphone) or type it."])


def _unfamiliar_question(utt: dict, sp: dict) -> dict:
    return {"question": word_question(utt, sp), "choices": [sp["heard"], REPEAT_CHOICE]}


CONTEXT_CHECK = (
    "First read the whole message, together with the conversation so far, and decide what the user most likely said. "
    "The recognizer judged each word by sound alone; you can judge the meaning. For every uncertain word:\n"
    "- Settle it yourself, without asking, when only one candidate makes sense in this message, or when every "
    "candidate would have you do the same thing. Choose a listed candidate or the words as heard. A term marked "
    "\"in the user's dictionary\" is one they really use, so prefer it when it fits the meaning, but not when the "
    "words as heard fit just as well.\n"
    "- It is still unclear when two candidates both make sense and would lead to different actions, or when you would "
    "be guessing at a word that matters. A low recognizer score is never by itself a reason to ask about an everyday "
    "word that fits. It is also unclear, however likely one candidate looks, when the word decides "
    "what gets deleted, overwritten, sent, paid for, published or deployed, unless the conversation already "
    "names that exact target.\n"
    "If every word is settled, do not call `clarify`. Carry on with the message, and start your reply with one short "
    "line saying how you read the words you changed, so the user can object. If the user says a reading was wrong, "
    "use their wording and call `saywhat_dictionary`: action \"reject\" with term=<your reading> and "
    "heard_as=<what was heard> if the words were right as heard, or action \"teach\" with term=<the right word> "
    "and heard_as=<what was heard> if they meant something else.\n"
    "If any word is still unclear, ask before acting on the message. ")


def _in_dictionary(rt: Runtime, text: str) -> bool:
    """A term the user added or confirmed themselves. One the model suggested is not evidence yet."""
    key = norm(text)
    return any(e.get("source") != "suggested" and key in (norm(t), norm(t) + "s")
               for t, e in rt.dictionary.terms().items())


def _clarify_context(rt: Runtime, utt: dict) -> str:
    by_context = rt.asks_by_context()
    ambiguous = [sp for sp in utt["spans"] if sp["kind"] == "ambiguous"]
    unfamiliar = [sp for sp in utt["spans"] if sp["kind"] == "unfamiliar"]
    lines = ["[saywhat] The user's message was dictated by voice and speech recognition was unsure "
             "of some words." + ("" if by_context else " Confirm before acting on it."), f'Heard: "{utt["text"]}"']
    lines += _fixes_line(utt) + _settled_line(utt)
    lines.append("Uncertain words (recognizer confidence, then candidates best first):")
    for n, sp in enumerate(utt["spans"], 1):
        if sp["kind"] == "unfamiliar":
            lines.append(f'  {n}. "{sp["heard"]}" ({round(sp["p"] * 100)}%): no other candidate'
                         + ("" if by_context else "; ask the user"))
        else:
            cands = " | ".join(
                c["text"] + (" (in the user's dictionary)" if by_context and _in_dictionary(rt, c["text"]) else "")
                for c in sp["candidates"])
            lines.append(f'  {n}. "{sp["heard"]}" ({round(sp["p"] * 100)}%): {cands}')
    first = []
    if ambiguous:
        first.append({"question": SENTENCE_Q, "choices": utt["readings"] + [WORD_BY_WORD]})
    first += [_unfamiliar_question(utt, sp) for sp in unfamiliar][:MAX_QUESTIONS - len(first)]
    lines += [CONTEXT_CHECK + "Call the `clarify` tool with exactly:" if by_context else
              "Before doing anything else, call the `clarify` tool with exactly:",
              "  questions=" + json.dumps(first, ensure_ascii=False)]
    if ambiguous:
        words = [{"question": word_question(utt, sp), "choices": [c["text"] for c in sp["candidates"]]}
                 for sp in ambiguous[:MAX_QUESTIONS]]
        lines += [
            "- If the sentence answer is one of the sentences, or a sentence the user typed, treat it as the "
            "user's real message and carry on with that.",
            f'- If the sentence answer is "{WORD_BY_WORD}", call `clarify` once more with exactly:',
            "  questions=" + json.dumps(words, ensure_ascii=False),
            "  then rebuild the sentence from the answers, repeat it back in one short line, and carry on."]
    if unfamiliar:
        lines += [
            "- The questions about single words are words saywhat could not match to anything. The user may "
            "pick the word as heard, type the right word, or spell it (for example \"k-u-b-e-c-t-l\") under "
            "Other. Put each answer in place of that word.",
            f'- If a word answer is "{REPEAT_CHOICE}", ask the user to record just that word again with voice '
            "mode, or to spell it out letter by letter, and wait. Do not act on the message yet: saywhat will "
            "tell you what it heard in the next recording."]
    lines += [
        "Once the words are settled, repeat the full message back in one short line and carry on.",
        "Keep the question texts exactly as given: saywhat learns the user's vocabulary from these answers. "
        "You may reorder the sentence choices only if conversation context makes the first one clearly wrong.",
        "If clarify is unavailable (an unattended run), act on the first sentence (or the words as heard) "
        "and say you assumed it.",
    ]
    return "\n".join(lines)


def _meant(utt: dict, answers: dict[str, str]) -> str:
    """The message the user confirmed: their chosen sentence with word answers patched in, or the
    words rebuilt from the answers."""
    sentence = utt.get("sentence_answer")
    if not sentence:
        return confirmed_text(utt, answers)
    for heard_key, chosen in answers.items():
        heard = next((sp["heard"] for sp in utt["spans"] if normalize(sp["heard"]) == heard_key), None)
        if heard and normalize(heard) != normalize(chosen):
            sentence = re.sub(rf"(?<![\w-]){re.escape(heard)}(?![\w-])", lambda _m: chosen, sentence,
                              count=1, flags=re.IGNORECASE)
    return sentence


def _resolve(rt: Runtime, utt: dict) -> None:
    answers = utt.get("answers") or {}
    if answers or utt.get("sentence_answer"):
        meant = _meant(utt, answers)
        # Re-review what the user actually meant, replacing the review of what was heard
        # (same utterance id, so PromptLog swaps rather than appends).
        rt.mark(utt, confirmed_text=meant)
        pairs = replacements(utt["text"], utt["sentence_answer"]) if utt.get("sentence_answer") else None
        said = {normalize(sp["heard"]): _span_choice(sp, pairs) for sp in utt["spans"]} if pairs is not None else {}
        rt.words.confirm(utt["id"], {**said, **answers})
        rt.coach(meant, utterance=utt)
        queue = rt.daily_queue()
        if queue and answers:
            counts = {}
            for sp in utt['spans']:
                key = normalize(sp['heard'])
                counts[key] = counts.get(key, 0) + 1
            spans = []
            for sp in utt['spans']:
                key = normalize(sp['heard'])
                term = answers.get(key, '')
                if counts[key] == 1 and re.fullmatch(r"[A-Za-z][A-Za-z'-]{1,39}", term):
                    spans.append({'term': term, 'start': sp['s'], 'end': sp['e']})
            try:
                queue.confirm(utt['id'], spans)
            except (OSError, sqlite3.Error):
                pass  # scheduled feedback must not block dictation

    rt.mark(utt, resolved=True, awaiting_repeat=None)
    stats = rt.store.get("stats", None) or {}
    stats["clarified"] = stats.get("clarified", 0) + 1
    rt.store.set("stats", stats)


def _handle_repeat(rt: Runtime, orig: dict, new: dict) -> dict | None:
    """The user said an unclear word again (or spelled it) after choosing REPEAT_CHOICE."""
    spelled = parse_spelling(new["raw_text"])
    if spelled is None and len(tokens(new["raw_text"])) > MAX_REPEAT_WORDS:
        rt.mark(orig, awaiting_repeat=None, resolved=True)  # they moved on to a new message
        return None
    key = orig["awaiting_repeat"]
    span = next((sp for sp in orig["spans"] if normalize(sp["heard"]) == key), None)
    rt.mark(new, consumed=True, resolved=True, repeat_of=orig["id"])
    rt.words.forget(new["id"])
    if span is None:
        rt.mark(orig, awaiting_repeat=None)
        return None
    heard = span["heard"]
    said = spelled or new["text"].strip().strip(",.!?;:\"'")
    clear = spelled is not None or (not new["spans"] and not new.get("garbled")
                                    and min((w["p"] for w in new["words"]), default=0) >= rt.setting("threshold"))
    if not clear or not said or len(said) > MAX_TERM_CHARS:
        # Still not clear: let the user choose between the two hearings, or type / spell it.
        rt.mark(orig, awaiting_repeat=None)
        choices = [c for c in dict.fromkeys([said, heard]) if c]
        return {"context": (
            f'[saywhat] This voice message is the user saying "{heard}" again (from their previous message), '
            f'not a new request, and it is still unclear: this time saywhat heard "{new["text"]}". Call '
            "`clarify` with exactly:\n  questions="
            + json.dumps([{"question": word_question(orig, span), "choices": choices}], ensure_ascii=False)
            + "\nTell the user they can also type the word or spell it under Other. Then repeat the full "
              "message back in one short line and carry on with it.")}
    if normalize(said) != key:
        rt.dictionary.record_correction(heard, said)
    else:
        rt.dictionary.confirm_term(heard)
    answers = dict(orig.get("answers") or {}, **{key: said})
    rt.mark(orig, answers=answers)
    _resolve(rt, orig)
    how = "spelled out" if spelled else "said again"
    return {"context": (
        f'[saywhat] This voice message is the user saying "{heard}" again (from their previous message), '
        f'not a new request. They {how}: "{said}". Their message is: "{orig["confirmed_text"]}". Repeat it '
        "back in one short line and carry on with it.")}


def make_pre_llm_call(rt: Runtime):
    def pre_llm_call(user_message="", **kwargs):
        utt = rt.match(user_message or "")
        if utt is None:
            rt.coach(user_message or "")  # typed prompts are coached too (coach_prompts "all", the default)
            return None
        target = rt.practice_target()
        if target:
            rt.mark(utt, consumed=True, resolved=True, practice=True)
            return {"context": (
                f'[saywhat practice] The user is practising saying: "{target}". This voice message is a '
                "practice attempt, not a request: do not act on its content. Call `saywhat_practice` with "
                'action "score" now, then coach them briefly on the words (and any sounds, stress or intonation) it flags.')}
        waiting = rt.awaiting_repeat()
        if waiting is not None and waiting is not utt:
            out = _handle_repeat(rt, waiting, utt)
            if out is not None:
                return out
        rt.mark(utt, consumed=True)
        if utt.get("garbled"):
            rt.mark(utt, resolved=True)
            return {"context": _garbled_context(utt)}
        rt.coach(user_message, utterance=utt)  # reviewed for later coaching; the turn is untouched
        if not utt["spans"]:
            rt.mark(utt, resolved=True)
            notes = _fixes_line(utt) + _settled_line(utt)
            if notes:
                return _offer_setup(rt, {"context": "\n".join(["[saywhat] Dictated by voice."] + notes)})
            return _offer_setup(rt, None)
        return _offer_setup(rt, {"context": _clarify_context(rt, utt)})
    return pre_llm_call


def _span_choice(sp: dict, pairs: list[tuple[str, str]]) -> str:
    """What the user's chosen sentence has where this span was heard."""
    mine = {normalize(t) for t in tokens(sp["heard"])}
    for heard, chosen in pairs:
        if {normalize(t) for t in tokens(heard)} & mine:
            return chosen
    return sp["heard"]


def _learn_outcome(rt: Runtime, sp: dict, chosen: str) -> None:
    """Calibrate the best guess against the user's answer; remember a kept word as not-that-term."""
    if sp["kind"] != "ambiguous" or "confidence" not in sp:
        return
    top = sp["candidates"][0]["text"]
    rt.calibrator.record(sp["confidence"], normalize(chosen) == normalize(top))
    if normalize(chosen) == normalize(sp["heard"]) and normalize(top) != normalize(sp["heard"]):
        rt.dictionary.reject(sp["heard"], top)


def learn_word(rt: Runtime, sp: dict, answer: str) -> None:
    """Learn from the user's own answer about one word saywhat flagged."""
    heard = sp["heard"]
    if normalize(heard) != normalize(answer):
        rt.dictionary.record_correction(heard, answer)
    elif sp["kind"] == "unfamiliar":
        rt.dictionary.confirm_term(heard)  # a new word the user really said: learn it
    _learn_outcome(rt, sp, answer)


def _learn_from_sentence(rt: Runtime, utt: dict, answer: str) -> int:
    """Learn the span-level differences between what was heard and the sentence the user chose."""
    flagged = {normalize(t) for sp in utt["spans"] for t in tokens(sp["heard"])}
    pairs = replacements(utt["text"], answer)
    learned = 0
    for heard, chosen in pairs:
        if {normalize(t) for t in tokens(heard)} & flagged:
            rt.dictionary.record_correction(heard, chosen)
            learned += 1
    for sp in utt["spans"]:
        _learn_outcome(rt, sp, _span_choice(sp, pairs))
    return learned


def make_post_tool_call(rt: Runtime):
    def post_tool_call(tool_name="", result=None, **kwargs):
        if tool_name != "clarify" or not result:
            return None
        try:
            responses = json.loads(result).get("responses") or []
        except (TypeError, ValueError, AttributeError):
            return None
        ours = [r for r in responses if str(r.get("question", "")).startswith("saywhat: ")]
        utt = rt.pending_clarification()
        if not ours or utt is None:
            return None
        # Only words saywhat itself flagged can be taught; a question naming anything else
        # (a drifting or prompt-injected model) must not write to the persistent dictionary.
        spans = {normalize(sp["heard"]): sp for sp in utt["spans"]}
        done = repeat = False  # repeat: still waiting on the user (a re-recording or word questions)
        word_answers: dict[str, str] = dict(utt.get("answers") or {})
        for resp in ours:
            answer = resp.get("user_response")
            if resp.get("status") != "answered" or not isinstance(answer, str) or not answer.strip():
                continue
            answer = answer.strip()
            if resp["question"] == SENTENCE_Q:
                if answer == WORD_BY_WORD:
                    repeat = True  # word questions follow in a second call: not settled yet
                    continue
                if len(answer) > MAX_SENTENCE_CHARS:
                    continue
                _learn_from_sentence(rt, utt, answer)
                rt.mark(utt, sentence_answer=answer)
                done = True
                continue
            m = _WORD_Q.match(resp["question"])
            sp = spans.get(normalize(m.group(1))) if m else None
            if sp is None:
                continue
            if answer == REPEAT_CHOICE:
                rt.mark(utt, awaiting_repeat=normalize(sp["heard"]))
                repeat = True
                continue
            answer = parse_spelling(answer) or answer
            if len(answer) > MAX_TERM_CHARS:
                continue
            learn_word(rt, sp, answer)
            word_answers[normalize(sp["heard"])] = answer
            done = True  # a same-word answer confirms it was heard right
        if word_answers:
            rt.mark(utt, answers=word_answers)
        if done and not repeat:
            _resolve(rt, utt)
        return None
    return post_tool_call
