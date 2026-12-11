"""Prompt coaching: after a prompt is sent, review how it was *phrased*, at two levels.

* **Word level**: word choice and nuance. Fuzzy verbs, vague amounts and times, minimizers that
  shrink the ask, absolutes, hedges, self-undercutting tone, vague references, fillers.
* **Prompt level**: how the whole prompt is put. Is there a clear ask, does it come first, is it
  one instruction per sentence, are steps and constraints stated, did the speaker restart or stop
  to think mid-sentence.

Boundaries with the rest of saywhat (so the features never overlap):
* Recognition (``clarify`` questions, the dictionary) owns *which words were heard*. Coaching
  reviews the final text and never flags recognition confidence or teaches the dictionary.
* Practice owns *how words are pronounced* (sounds, pace, being understood). Coaching gives no
  pronunciation or pace advice, and its score is a "prompt score", not practice's clarity score.

The local pass below is plain heuristics (no LLM, no network) and runs quietly after each prompt.
The deeper nuance read (tone, connotation, implied assumptions) is done by the user's own agent
model, and only when the user asks for coaching; it reports back with fixed tags (NUANCE_TAGS) so
recurring nuance habits can be tracked without storing free text.
"""

from __future__ import annotations

import re
import time
from contextlib import nullcontext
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
          "or something", "or whatever", "not sure", "i suppose", "might want to")
FUZZY_VERBS = ("handle", "deal with", "look into", "look at", "take care of", "clean up", "sort out",
               "mess with", "play with", "work on", "tweak", "improve", "make it better", "make it work",
               "fix it up", "do something")
VAGUE_AMOUNTS = ("some", "a few", "a bit", "a little", "a lot", "a couple", "soon", "later", "asap",
                 "better", "faster", "nicer", "cleaner", "properly", "correctly", "good enough", "reasonable")
MINIMIZERS = ("just", "simply", "quickly", "real quick", "quick", "obviously", "easy", "only need",
              "small change", "tiny")
ABSOLUTES = ("always", "never", "everything", "every single", "all of", "nothing", "completely", "totally",
             "entirely")
UNDERCUTTING = ("sorry", "dumb question", "stupid question", "i'm probably wrong", "i might be wrong",
                "if it's not too much trouble", "no pressure", "if you don't mind", "not sure if this makes sense",
                "this might be silly")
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
    "long_pauses": "You stopped to think mid-sentence, which usually means the request was still taking "
                   "shape. Decide the shape first (goal, then details), then say it in one go; you can "
                   "always add a follow-up.",
    "fuzzy_verbs": "Swap fuzzy verbs for the actual operation. \"Handle the errors\" could mean log, retry, "
                   "or swallow them; \"retry failed requests twice, then log\" can't be misread.",
    "vague_amounts": "Put a number or a yardstick on it. \"Faster\", \"a few\" and \"soon\" mean "
                     "different things to you and to the model; \"under 200 ms\" or \"three examples\" don't.",
    "minimizers": "Drop words that shrink the ask (\"just\", \"simply\", \"quick\"). They signal the task "
                  "is trivial, which invites a shallow answer when the real work isn't.",
    "absolutes": "Check the absolutes. \"Always\", \"never\" and \"everything\" are taken literally; if you "
                 "mean \"usually\" or \"in this file\", say so.",
    "undercutting": "Leave out apologies and self-doubt (\"sorry\", \"probably a dumb question\"). They "
                    "add nothing to the request and can make the reply hedge to match.",
}
WEIGHTS = {"fillers": 6, "restarts": 8, "self_corrections": 10, "hedging": 6, "vague_reference": 12,
           "no_clear_ask": 20, "buried_ask": 10, "run_on": 10, "many_steps": 8, "no_constraints": 8,
           "long_pauses": 6, "fuzzy_verbs": 8, "vague_amounts": 6, "minimizers": 4, "absolutes": 4,
           "undercutting": 4}
WORD_LEVEL = {"fillers", "hedging", "vague_reference", "fuzzy_verbs", "vague_amounts", "minimizers",
              "absolutes", "undercutting"}
LABELS = {"fillers": "Filler words", "restarts": "Restarts and repeated words",
          "self_corrections": "Mid-prompt corrections", "hedging": "Hedged ask",
          "vague_reference": "Vague references", "no_clear_ask": "No clear ask",
          "buried_ask": "Ask buried at the end", "run_on": "Run-on sentences",
          "many_steps": "Many chained steps", "no_constraints": "No constraints or done-when",
          "long_pauses": "Stopped to think mid-sentence", "fuzzy_verbs": "Fuzzy verbs",
          "vague_amounts": "Vague amounts and times", "minimizers": "Minimizing words",
          "absolutes": "Absolutes", "undercutting": "Apologies and self-doubt"}

# What the agent's nuance read may report back. Fixed tags keep the log free of model-written text
# and stop a confused or prompt-injected model from writing anything else into the user's profile.
NUANCE_TAGS = {
    "loaded_word": ("words", "A word with a connotation you may not have meant"),
    "ambiguous_word": ("words", "A word with two plausible readings"),
    "tone_too_soft": ("words", "Tone softer than the request needs"),
    "tone_too_harsh": ("words", "Tone harsher than you likely meant"),
    "register_mismatch": ("words", "Casual and formal wording mixed"),
    "implied_assumption": ("prompt", "An assumption left unsaid"),
    "missing_context": ("prompt", "Context the model needs was missing"),
    "mixed_intent": ("prompt", "Two different goals in one prompt"),
    "unclear_scope": ("prompt", "Unclear how much to change or cover"),
    "unclear_audience": ("prompt", "Unclear who the result is for"),
}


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
    """Mid-sentence pauses from recognizer word timings, when they are real."""
    if not words or not any(w.get("e") for w in words):
        return {}
    pauses = []
    for prev, cur in pairwise(words):
        gap = (cur.get("s") or 0.0) - (prev.get("e") or 0.0)
        if gap >= PAUSE_SECONDS and not str(prev.get("w", "")).rstrip().endswith((".", "?", "!")):
            pauses.append({"after": str(prev.get("w", "")).strip(), "seconds": round(gap, 1)})
    return {"pauses": pauses}


def review_prompt(text: str, words: list[dict] | None = None) -> dict | None:
    """Coach one prompt: habits found at word and prompt level (evidence and a tip each), strengths,
    and a 0-100 prompt score.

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

    for key, phrases, minimum in (("fuzzy_verbs", FUZZY_VERBS, 1), ("vague_amounts", VAGUE_AMOUNTS, 2),
                                  ("minimizers", MINIMIZERS, 1), ("absolutes", ABSOLUTES, 1),
                                  ("undercutting", UNDERCUTTING, 1)):
        if len(hits := _phrase_hits(low, phrases)) >= minimum:
            found[key] = hits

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

    habits = [{"habit": k, "level": "words" if k in WORD_LEVEL else "prompt", "label": LABELS[k],
               "evidence": list(dict.fromkeys(v))[:5], "tip": TIPS[k]}
              for k, v in sorted(found.items(), key=lambda kv: -WEIGHTS[kv[0]])]
    strengths = []
    if asks and asks[0] == 0:
        strengths.append("Led with the ask.")
    if n_words >= CONSTRAINT_MIN_WORDS and "no_constraints" not in found:
        strengths.append("Said how the result should look or what to avoid.")
    if not ({"fillers", "restarts", "self_corrections"} & found.keys()):
        strengths.append("Said in one go: no fillers, restarts or mid-prompt corrections.")
    if not (WORD_LEVEL & found.keys()):
        strengths.append("Precise wording: no fuzzy verbs, vague amounts, hedges or minimizers.")
    score = max(0, 100 - sum(WEIGHTS[k] for k in found))
    return {"score": score, "words": n_words, "sentences": len(sentences), "habits": habits,
            "strengths": strengths}


class PromptLog:
    """Rolling history of prompt reviews and a tally of recurring habits.

    Only the most recent prompt's text is kept (so its review can be shown); older entries keep
    scores and habit names, never the prompt itself.
    """

    def __init__(self, store):
        self._store = store

    def _transaction(self):
        """Use an atomic update when the backing store supports one."""
        return getattr(self._store, "transaction", nullcontext)()

    def record(self, review: dict, text: str, source: str, utterance_id: str | None = None) -> None:
        with self._transaction():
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

    def record_nuance(self, tags) -> list[str]:
        """Attach the agent's nuance read (known tags only) to the latest review; replaces an earlier read."""
        with self._transaction():
            last = self._store.get(_LAST_KEY, None)
            reviews = self._store.get(_REVIEWS_KEY, None) or []
            if not last or not reviews:
                return []
            kept = list(dict.fromkeys(t for t in (tags or []) if isinstance(t, str) and t in NUANCE_TAGS))
            last["nuance"] = [{"tag": t, "level": NUANCE_TAGS[t][0], "label": NUANCE_TAGS[t][1]} for t in kept]
            reviews[-1]["nuance"] = kept
            self._store.set(_LAST_KEY, last)
            self._store.set(_REVIEWS_KEY, reviews)
            return kept

    def summary(self, recent: int = 20) -> dict:
        reviews = self._store.get(_REVIEWS_KEY, None) or []
        if not reviews:
            return {"prompts_reviewed": 0, "recurring": [], "trend": []}
        window = reviews[-recent:]
        counts: dict[str, int] = {}
        for r in window:
            for k in r["habits"] + r.get("nuance", []):
                counts[k] = counts.get(k, 0) + 1

        def describe(k: str) -> dict:
            if k in NUANCE_TAGS:
                return {"level": NUANCE_TAGS[k][0], "label": NUANCE_TAGS[k][1], "found_by": "agent's nuance read"}
            return {"level": "words" if k in WORD_LEVEL else "prompt", "label": LABELS.get(k, k),
                    "tip": TIPS.get(k, ""), "found_by": "local review"}

        recurring = [{"habit": k, **describe(k), "in_prompts": n, "of": len(window)}
                     for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], -WEIGHTS.get(kv[0], 0)))
                     if n >= 2 or len(window) < 3]
        scores = [r["score"] for r in window]
        half = len(scores) // 2
        change = (round(sum(scores[half:]) / len(scores[half:]) - sum(scores[:half]) / half)
                  if half else None)
        sources: dict[str, int] = {}
        for r in reviews:
            sources[r.get("source", "voice")] = sources.get(r.get("source", "voice"), 0) + 1
        return {"prompts_reviewed": len(reviews), "sources": sources, "average": round(sum(scores) / len(scores)),
                "change": change, "trend": scores[-10:], "recurring": recurring[:5]}

    def clear(self) -> None:
        with self._transaction():
            for key in (_REVIEWS_KEY, _HABITS_KEY, _LAST_KEY):
                self._store.set(key, None)
