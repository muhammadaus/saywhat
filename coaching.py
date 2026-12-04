"""Prompt coaching: after a prompt is sent, review *how* it was put, not which words were heard.

Nothing here runs in the conversation's critical path or changes what the agent receives. Each
prompt is reviewed locally with plain heuristics (no LLM, no network), the result is kept in a small
rolling log, and the user asks for coaching when they want it (``saywhat_prompt_coach`` or
``/saywhat coach``). Habits that keep coming back across prompts are what the coaching leads with.
"""

from __future__ import annotations

import re
import time
from itertools import pairwise

from .align import norm, tokens

_REVIEWS_KEY = "prompt_reviews"
_HABITS_KEY = "prompt_habits"
_LAST_KEY = "last_prompt_review"
_MAX_REVIEWS = 50
MIN_WORDS = 4  # "yes", "do it", "thanks": too short to coach

FILLERS = ("um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mm", "you know", "i mean", "like,",
           "basically", "literally", "sort of", "kind of")
HEDGES = ("maybe", "i guess", "i think maybe", "probably", "perhaps", "if possible", "if you can",
          "or something", "or whatever", "not sure", "just")
SELF_CORRECTIONS = ("no wait", "wait no", "actually no", "no actually", "scratch that", "sorry i mean",
                    "i meant", "let me rephrase", "or rather", "never mind")
VAGUE = ("the thing", "that thing", "this thing", "stuff", "something", "somehow", "whatever",
         "etc", "and so on", "you know what i mean")
ASK_OPENERS = ("can you", "could you", "would you", "will you", "please", "i want", "i need", "i'd like",
               "i would like", "let's", "lets", "help me", "how", "what", "why", "where", "when", "which",
               "who", "is there", "are there", "should", "do you", "does", "make sure", "go ahead")
ACTION_VERBS = {
    "add", "analyze", "apply", "build", "change", "check", "clean", "commit", "compare", "convert",
    "create", "debug", "delete", "deploy", "describe", "design", "document", "draft", "edit", "explain",
    "find", "fix", "generate", "give", "implement", "improve", "install", "investigate", "list", "look",
    "make", "merge", "migrate", "move", "open", "optimize", "plan", "push", "read", "refactor", "remove",
    "rename", "replace", "rerun", "research", "restart", "review", "rewrite", "run", "search", "send",
    "set", "show", "simplify", "sort", "split", "start", "stop", "summarize", "summarise", "tell", "test",
    "translate", "try", "turn", "update", "upgrade", "use", "write",
}
CONSTRAINT_MARKERS = ("so that", "should", "must", "without", "only", "don't", "do not", "make sure",
                      "until", "done when", "at most", "at least", "no more than", "instead of",
                      "keep", "never", "always", "before", "after", "format", "in under", "limit")
_LEAD_INS = {"so", "ok", "okay", "now", "and", "alright", "hey", "right", "well", "um", "uh", "hi", "then"}
VAGUE_OPENERS = {"it", "this", "that", "those", "these", "them", "they"}
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")

LONG_SENTENCE_WORDS = 35
BURIED_AFTER_WORDS = 20
CONSTRAINT_MIN_WORDS = 30
PAUSE_SECONDS = 1.5
FAST_WPM = 190

TIPS = {
    "fillers": "Pause silently instead of filling the gap. A beat of silence reads as a full stop; "
               "\"um\" and \"you know\" read as noise the model has to work around.",
    "restarts": "When you start over, start the whole sentence over. Half-sentences and doubled words "
                "leave the model to guess which version you meant.",
    "self_corrections": "If you change your mind mid-prompt, say the final version on its own "
                        "(\"Correction: use SQLite\"), so the earlier choice doesn't linger as a second instruction.",
    "hedging": "State the ask plainly. \"Maybe try to...\" invites a half-hearted attempt; \"Do X\" "
               "(plus \"if X isn't possible, do Y\") gets a decision.",
    "vague_reference": "Name the thing. Opening with \"it\" or \"that\", or saying \"the thing\", only works "
                       "if the model already knows exactly what you mean.",
    "no_clear_ask": "Say what you want done. Lead with a verb (\"Fix\", \"Explain\", \"Compare\") or a "
                    "direct question, so the request isn't left to inference.",
    "buried_ask": "Lead with the ask, then give the background. When the request comes last, everything "
                  "before it is read without knowing what it's for.",
    "run_on": "Break long sentences up. One instruction per sentence, or number the steps "
              "(\"First..., second..., then...\").",
    "many_steps": "You chained several actions. Number them or say them as a list, so none gets dropped.",
    "no_constraints": "Add how you'll judge the result: a constraint (\"without changing the API\"), a "
                      "format (\"as a table\"), or a done-when (\"until the tests pass\").",
    "long_pauses": "You paused for a while mid-sentence. Decide the shape of the request first "
                   "(goal, then details), then say it in one go; you can always add a follow-up.",
    "fast_pace": "You spoke quickly. Slowing down a little helps recognition and gives you time to "
                 "choose the precise word.",
}
WEIGHTS = {"fillers": 8, "restarts": 8, "self_corrections": 10, "hedging": 6, "vague_reference": 12,
           "no_clear_ask": 20, "buried_ask": 10, "run_on": 10, "many_steps": 8, "no_constraints": 8,
           "long_pauses": 6, "fast_pace": 4}
LABELS = {"fillers": "Filler words", "restarts": "Restarts and repeated words",
          "self_corrections": "Mid-prompt corrections", "hedging": "Hedged ask",
          "vague_reference": "Vague references", "no_clear_ask": "No clear ask",
          "buried_ask": "Ask buried at the end", "run_on": "Run-on sentences",
          "many_steps": "Many chained steps", "no_constraints": "No constraints or done-when",
          "long_pauses": "Long pauses", "fast_pace": "Fast pace"}


def _phrase_hits(lowered: str, phrases) -> list[str]:
    """Each phrase found in ``lowered`` as whole words, once per occurrence."""
    hits = []
    for ph in phrases:
        pattern = r"(?<![a-z0-9'])" + re.escape(ph) + (r"(?![a-z0-9'])" if ph[-1].isalnum() else "")
        hits += [ph.rstrip(",")] * len(re.findall(pattern, lowered))
    return hits


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text or "") if tokens(s)]


def _is_ask(sentence: str) -> bool:
    low = sentence.lower().strip()
    if low.endswith("?"):
        return True
    words = [norm(t) for t in tokens(low)]
    while words and words[0] in _LEAD_INS:
        words = words[1:]
    if not words:
        return False
    if words[0] in ACTION_VERBS:
        return True
    rest = " ".join(words)
    # Single-word openers ("how", "please") only count at the start; phrases count anywhere.
    return any(rest.startswith(norm_op) or (" " in norm_op and f" {norm_op} " in f" {rest} ")
               for norm_op in (" ".join(norm(t) for t in op.split()) for op in ASK_OPENERS))


def _restarts(text: str) -> list[str]:
    toks = [norm(t) for t in tokens(text)]
    found = [toks[i] for i in range(1, len(toks)) if toks[i] and toks[i] == toks[i - 1]
             and toks[i] not in {"that", "had", "very", "no", "bye"}]  # "that that", "had had" can be grammatical
    found += [m.group(0).strip() for m in re.finditer(r"\b\w+(?:-{1,2}|—|…|\.\.\.)\s", text or "")]
    return found


def _pacing(words: list[dict] | None) -> dict:
    """Pauses and speaking rate from recognizer word timings, when they are real."""
    if not words or not any(w.get("e") for w in words):
        return {}
    pauses = []
    for prev, cur in pairwise(words):
        gap = (cur.get("s") or 0.0) - (prev.get("e") or 0.0)
        if gap >= PAUSE_SECONDS and not str(prev.get("w", "")).rstrip().endswith((".", "?", "!")):
            pauses.append({"after": str(prev.get("w", "")).strip(), "seconds": round(gap, 1)})
    span = (words[-1].get("e") or 0.0) - (words[0].get("s") or 0.0)
    wpm = round(len(words) / span * 60) if span > 0 else None
    return {"pauses": pauses, "wpm": wpm}


def review_prompt(text: str, words: list[dict] | None = None) -> dict | None:
    """Coach one prompt: habits found (with evidence and a tip), strengths, and a 0-100 clarity score.

    ``words`` are recognizer words with ``s``/``e`` timings when the prompt was dictated. Returns
    None for prompts too short to say anything useful about.
    """
    text = (text or "").strip()
    n_words = len(tokens(text))
    if n_words < MIN_WORDS:
        return None
    low = " ".join(text.lower().split())
    sentences = _sentences(text)
    found: dict[str, list] = {}

    if hits := _phrase_hits(low, FILLERS):
        found["fillers"] = hits
    if hits := _restarts(text):
        found["restarts"] = hits
    if hits := _phrase_hits(low, SELF_CORRECTIONS):
        found["self_corrections"] = hits
    hedges = _phrase_hits(low, HEDGES)
    if len(hedges) >= 2 or (hedges and n_words < 25):
        found["hedging"] = hedges

    vague = _phrase_hits(low, VAGUE)
    first = norm(tokens(text)[0])
    if first in VAGUE_OPENERS:
        vague.insert(0, f'opens with "{tokens(text)[0]}"')
    if vague:
        found["vague_reference"] = vague

    asks = [i for i, s in enumerate(sentences) if _is_ask(s)]
    if not asks:
        found["no_clear_ask"] = []
    elif asks[0] == len(sentences) - 1 and sum(len(tokens(s)) for s in sentences[:-1]) >= BURIED_AFTER_WORDS:
        found["buried_ask"] = [sentences[-1]]

    long_ones = [s for s in sentences if len(tokens(s)) > LONG_SENTENCE_WORDS]
    if long_ones:
        found["run_on"] = [f"{len(tokens(s))} words: \"{' '.join(tokens(s)[:8])}...\"" for s in long_ones]

    chains = _phrase_hits(low, ("then", "after that", "also"))
    if len(chains) >= 3 and not re.search(r"\b(first|second|third|1\.|2\.|step)\b", low):
        found["many_steps"] = chains

    if n_words >= CONSTRAINT_MIN_WORDS and not _phrase_hits(low, CONSTRAINT_MARKERS):
        found["no_constraints"] = []

    pacing = _pacing(words)
    if pacing.get("pauses"):
        found["long_pauses"] = [f'{p["seconds"]}s after "{p["after"]}"' for p in pacing["pauses"]]
    if pacing.get("wpm") and pacing["wpm"] > FAST_WPM and n_words >= 12:
        found["fast_pace"] = [f'{pacing["wpm"]} words per minute']

    habits = [{"habit": k, "label": LABELS[k], "evidence": v[:5], "tip": TIPS[k]}
              for k, v in sorted(found.items(), key=lambda kv: -WEIGHTS[kv[0]])]
    strengths = []
    if asks and asks[0] == 0:
        strengths.append("Led with the ask.")
    if n_words >= CONSTRAINT_MIN_WORDS and "no_constraints" not in found:
        strengths.append("Said how the result should look or what to avoid.")
    if not ({"fillers", "restarts", "self_corrections"} & found.keys()):
        strengths.append("Clean delivery: no fillers, restarts or mid-prompt corrections.")
    score = max(0, 100 - sum(WEIGHTS[k] for k in found))
    return {"score": score, "words": n_words, "sentences": len(sentences), "habits": habits,
            "strengths": strengths, **({"wpm": pacing["wpm"]} if pacing.get("wpm") else {})}


class PromptLog:
    """Rolling history of prompt reviews and a tally of recurring habits.

    Only the most recent prompt's text is kept (so its review can be shown); older entries keep
    scores and habit names, never the prompt itself.
    """

    def __init__(self, store):
        self._store = store

    def record(self, review: dict, text: str, source: str, utterance_id: str | None = None) -> None:
        reviews = self._store.get(_REVIEWS_KEY, None) or []
        habits = self._store.get(_HABITS_KEY, None) or {}
        last = self._store.get(_LAST_KEY, None)
        keys = [h["habit"] for h in review["habits"]]
        entry = {"ts": int(time.time()), "score": review["score"], "habits": keys, "source": source,
                 **({"utterance": utterance_id} if utterance_id else {})}
        if utterance_id and last and last.get("utterance") == utterance_id and reviews:
            # The same dictation, re-reviewed after the user confirmed what they actually said.
            for k in reviews[-1]["habits"]:
                if habits.get(k):
                    habits[k] -= 1
            reviews[-1] = entry
        else:
            reviews = (reviews + [entry])[-_MAX_REVIEWS:]
        for k in keys:
            habits[k] = habits.get(k, 0) + 1
        self._store.set(_REVIEWS_KEY, reviews)
        self._store.set(_HABITS_KEY, {k: v for k, v in habits.items() if v > 0})
        self._store.set(_LAST_KEY, {**review, "text": text, "source": source, "ts": entry["ts"],
                                    **({"utterance": utterance_id} if utterance_id else {})})

    def last(self) -> dict | None:
        return self._store.get(_LAST_KEY, None)

    def summary(self, recent: int = 20) -> dict:
        reviews = self._store.get(_REVIEWS_KEY, None) or []
        if not reviews:
            return {"prompts_reviewed": 0, "recurring": [], "trend": []}
        window = reviews[-recent:]
        counts: dict[str, int] = {}
        for r in window:
            for k in r["habits"]:
                counts[k] = counts.get(k, 0) + 1
        recurring = [{"habit": k, "label": LABELS.get(k, k), "in_prompts": n, "of": len(window),
                      "tip": TIPS.get(k, "")}
                     for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], -WEIGHTS.get(kv[0], 0)))
                     if n >= 2 or len(window) < 3]
        scores = [r["score"] for r in window]
        half = len(scores) // 2
        change = (round(sum(scores[half:]) / len(scores[half:]) - sum(scores[:half]) / half)
                  if half else None)
        return {"prompts_reviewed": len(reviews), "average": round(sum(scores) / len(scores)),
                "change": change, "trend": scores[-10:], "recurring": recurring[:5]}

    def clear(self) -> None:
        for key in (_REVIEWS_KEY, _HABITS_KEY, _LAST_KEY):
            self._store.set(key, None)
