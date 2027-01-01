"""Turn word-level recognizer confidence into things the user can choose between.

Input is the recognizer's words with probabilities; output is an *utterance* record:
which spans were uncertain, ranked candidates for each, learned auto-corrections that
were applied, and whole-sentence readings to offer first.
"""

from __future__ import annotations

import time
import uuid
from difflib import SequenceMatcher

from .align import norm, normalize, opcodes, tokens
from .phonetics import letters, similarity

MIN_MATCH = 0.7          # sound-alike score needed to offer a vocabulary term
WINDOW_BONUS = 0.8       # a two-word window must score this well to widen a span
AUTO_TRUST = 0.9         # never auto-correct a word the recognizer was this sure of
MAX_READINGS = 3         # leaves the 4th clarify slot for "pick word by word"
READINGS_BEAM = MAX_READINGS * 4  # spare room for readings that dedupe to the same text
PERSONAL_HEARD = 0.995   # above every other candidate (capped at 0.99): the user's own term, heard
NEAR_MISS_SPELLING = 0.8  # and spelled about this alike
PERSONAL_NEAR_MISS = 0.9  # confident words this close to a personal term are still questioned
NEIGHBOUR_MAX_P = 0.95   # only a not-quite-sure neighbour may join a span
GARBLED_SHARE = 0.5      # more than this share of words unclear: ask for the whole message again
GARBLED_MIN = 3
OWN_WORD_MIN = 0.1       # a word from the user's own terms heard at least this clearly is not questioned
PHRASE_NEAR_MISS = 0.8   # "full request" this close to the user's "pull request" is questioned
PHRASE_SCORE = 0.98      # offered above the words as heard, however sure the recognizer was
# Log-probability per word from context.SentenceModel: how well the words as heard must fit their sentence.
FITS = -8.0              # nothing else was offered: an everyday word in a sensible place
FITS_OVER_TERM = -5.0    # a technical term sounds alike; the model hardly knows those, so be surer
FITS_OVER_OWN = -3.0     # ... and the term is in the user's own dictionary
FITS_BETTER = 2.0        # lead over another everyday word
UNRELIABLE_SHARE = 0.45  # with more of the message than this unclear, the sentence is no evidence
_FUNCTION_WORDS = frozenset(
    "a an the to of in on at for with and or but is are was were be it this that then than "
    "i you we they he she my your our their me us them do does did can could will would "
    "should please just so if as by from into".split())
_FILLERS = frozenset("um uh er erm ah hmm mm hm oh okay ok like yeah".split())


def _word(text: str, p: float, start: float = 0.0, end: float = 0.0) -> dict:
    return {"w": text.strip(), "p": round(float(p), 3), "s": round(float(start), 2), "e": round(float(end), 2)}


def words_from_segments(segments) -> list[dict]:
    """faster-whisper segments (with word_timestamps) -> plain word dicts."""
    out = []
    for seg in segments:
        for w in seg.words or []:
            if w.word.strip():
                out.append(_word(w.word, w.probability, w.start, w.end))
    return out


def drop_recited_hint(words: list[dict], terms) -> list[dict]:
    """Remove the user's dictionary from the end of a transcript. In noise or silence Whisper sometimes
    goes on to recite its hint: "... by Monday. token, array, EKS, nonce,". ``terms`` are in hint order.
    Only three or more in exactly that order are taken for a recital."""
    keys = [[norm(w) for w in t.split()] for t in terms]
    heard = [norm(w["w"]) for w in words]
    for start in range(len(heard)):
        for first in range(len(keys)):
            at, n = start, first
            while n < len(keys) and heard[at:at + len(keys[n])] == keys[n]:
                at, n = at + len(keys[n]), n + 1
            # the last term may be cut off
            cut = n < len(keys) and 0 < len(heard) - at < len(keys[n]) and heard[at:] == keys[n][:len(heard) - at]
            if n - first >= 3 and (at == len(heard) or cut):
                return words[:start]
    return words


def _join(words: list[dict]) -> str:
    return " ".join(w["w"] for w in words)


def _strip_punct(text: str) -> str:
    return text.strip().strip(",.!?;:\"'")


def _core(heard: str) -> str:
    """The key of a phrase without its plain grammar: "to Cloudflare" -> "cloudflare"."""
    return "".join(key for key in map(norm, heard.split()) if key not in _FUNCTION_WORDS)


def _match_terms(heard: str, vocabulary) -> list[tuple[str, float]]:
    scored = []
    for term, aliases in vocabulary:
        score = max([similarity(heard, term)] + [similarity(heard, a) for a in aliases])
        if score >= MIN_MATCH and norm(term) != norm(heard):
            scored.append((term, score))
    return sorted(scored, key=lambda ts: -ts[1])


def _apply_auto(words: list[dict], auto: dict[str, str], rejected=()) -> tuple[list[dict], list[dict]]:
    """Replace learned mishearings where the recognizer was not already confident. A misheard phrase
    ("full request") is made of real words, so the recognizer is often sure of it: there the user's
    confirmations are enough, unless they ever said the phrase was right as heard."""
    if not auto:
        return words, []
    out, applied, i = [], [], 0
    keyed = sorted(((k.split(), v) for k, v in auto.items()), key=lambda kv: -len(kv[0]))
    while i < len(words):
        for heard_tokens, chosen in keyed:
            n = len(heard_tokens)
            window = words[i:i + n]
            if len(window) == n and [norm(w["w"]) for w in window] == heard_tokens \
                    and (min(w["p"] for w in window) < AUTO_TRUST or (n > 1 and " ".join(heard_tokens) not in rejected)):
                tail = window[-1]["w"][len(_strip_punct(window[-1]["w"])):] if window[-1]["w"] else ""
                out.append(_word(chosen + tail, 1.0, window[0]["s"], window[-1]["e"]) | {"auto": _join(window)})
                applied.append({"heard": _strip_punct(_join(window)), "chosen": chosen})
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return out, applied


def _own_words(terms) -> frozenset[str]:
    """Every word of the user's terms, normalized, singular and plural."""
    words = {norm(w) for t in terms for w in t.split()} - {""}
    return frozenset(words | {w + "s" for w in words})


def _phrase_near_misses(words: list[dict], personal, rejected: dict) -> dict[int, tuple[int, str]]:
    """start -> (end, term) where confidently heard words are nearly one of the user's own phrases and
    share a word with it: "polar requests" for "pull request". Pairs the user kept are left alone."""
    def singular(key):
        return key[:-1] if key.endswith("s") else key

    found = {}
    for term in personal:
        want = [singular(norm(w)) for w in term.split()]
        if len(want) < 2:
            continue
        for i in range(len(words) - len(want) + 1):
            window = words[i:i + len(want)]
            have = [singular(norm(w["w"])) for w in window]
            if have == want or not set(have) & set(want) or i in found or any(w.get("auto") for w in window):
                continue
            if any(w["w"][-1] in ",.!?;:" for w in window[:-1]) or \
                    any(h != t and norm(w["w"]) in _FUNCTION_WORDS for h, t, w in zip(have, want, window)):
                continue  # a pause splits the words, or it is plain grammar ("a request")
            heard = _strip_punct(_join(window))
            if norm(term) in {norm(t) for t in rejected.get(normalize(heard), ())}:
                continue
            if similarity(" ".join(have), " ".join(want)) >= PHRASE_NEAR_MISS:
                plural = norm(heard).endswith("s") and not norm(term).endswith("s")
                found[i] = (i + len(want), term + "s" if plural else term)
    return found


def _suspect_words(words: list[dict], threshold: float, personal: tuple[str, ...],
                   own_words: frozenset = frozenset()) -> list[int]:
    """Indexes worth asking about: words the recognizer was unsure of, plus confident near-misses
    of the user's own terms ("gvector" when they say pgvector), which vocabulary biasing produces."""
    out = []
    for i, w in enumerate(words):
        key = norm(w["w"])
        if not key or w.get("auto"):
            continue
        if key in own_words:  # hearing the user's own word is evidence in itself
            if w["p"] < min(threshold, OWN_WORD_MIN):
                out.append(i)
            continue
        # Spelling must be close too: "taken" has the same consonants as "token" but is a real word.
        near_miss = any(similarity(w["w"], t) >= PERSONAL_NEAR_MISS
                        and SequenceMatcher(None, key, norm(t)).ratio() > NEAR_MISS_SPELLING for t in personal)
        if w["p"] < threshold or near_miss:
            out.append(i)
    return out


def _alt_replacement(words: list[dict], i: int, j: int, alt_text: str | None) -> str | None:
    """What the biased re-listen pass heard where the first pass heard words[i:j]."""
    if not alt_text:
        return None
    heard, alt = [w["w"] for w in words], tokens(alt_text)
    anchor = {-1: -1, len(heard): len(alt)}  # heard index -> alt index where both passes agree
    for tag, a1, a2, b1, b2 in opcodes(heard, alt):
        if tag == "equal":
            anchor.update({a1 + k: b1 + k for k in range(a2 - a1)})
    if i - 1 not in anchor or j not in anchor:
        return None  # the passes also disagree next to this span; can't attribute the change
    region = " ".join(alt[anchor[i - 1] + 1:anchor[j]])
    return region if region and normalize(region) != normalize(" ".join(heard[i:j])) else None


def _span(words, i, j, vocabulary, corrections, alt_text, max_candidates, threshold, personal=frozenset(),
          phrase: str | None = None):
    heard = _strip_punct(_join(words[i:j]))
    p = min(w["p"] for w in words[i:j])
    cands: dict[str, dict] = {}
    core = _core(heard)

    def offer(text, score, why, source):
        text = _strip_punct(text)
        key = norm(text)
        if not key or key == core:  # "to Cloudflare" is already Cloudflare
            return
        if key in cands:  # two independent signals agree: corroborate
            prev = cands[key]
            cands[key] = {"text": prev["text"], "score": round(min(max(prev["score"], score) + 0.1, 0.99), 3),
                          "why": f'{prev["why"]} + {why}', "sources": prev["sources"] + [source]}
        else:
            cands[key] = {"text": text, "score": round(min(score, 0.99), 3), "why": why, "sources": [source]}

    for chosen, count in corrections.get(normalize(heard), {}).items():
        offer(chosen, 0.8 + 0.05 * count, f"you picked this {count}x before", "learned")
    if phrase:
        offer(phrase, PHRASE_SCORE, "close to a phrase in your dictionary", "phrase")
    # The surer the recognizer was, the closer a sound-alike must be to be worth offering.
    bar = min(MIN_MATCH + (1 - MIN_MATCH) * 0.8 * min(p / threshold, 1.0), PERSONAL_NEAR_MISS)
    for term, score in _match_terms(heard, vocabulary)[:max_candidates]:
        if score >= bar:
            offer(term, score, "sounds alike", "sound")
    alt = _alt_replacement(words, i, j, alt_text)
    if alt:
        # A partial re-listen ("gvector") supports the term it resembles rather than competing.
        twin = next((c["text"] for c in cands.values() if similarity(alt, c["text"]) >= 0.85), None)
        offer(twin or alt, 0.85, "heard on a vocabulary-biased re-listen", "relisten")
    # Hearing one of the user's own terms is evidence in itself, whatever the acoustic score.
    mine = norm(heard) in personal
    as_heard = {"text": heard, "score": round(max(p, PERSONAL_HEARD) if mine else p, 3),
                "why": "as heard (in your dictionary)" if mine else "as heard", "sources": ["heard"]}
    cands.pop(norm(heard), None)
    ranked = sorted(cands.values(), key=lambda c: -c["score"])[:max(max_candidates - 1, 1)]
    ranked = sorted(ranked + [as_heard], key=lambda c: -c["score"])
    # Time range lets a later pass (re-listen, phoneme analysis) look at just this part of the audio.
    return {"i": i, "j": j, "heard": heard, "p": round(p, 3), "s": words[i]["s"], "e": words[j - 1]["e"],
            "kind": "ambiguous" if len(ranked) > 1 else "unfamiliar", "candidates": ranked}


def _widen(words, i, j, vocabulary, own_words=frozenset()):
    """Grow a span by one neighbour when the pair sounds like one term ("cooper netties")."""
    best_score = max((s for _, s in _match_terms(_join(words[i:j]), vocabulary)[:1]), default=0.0)
    for a, b in ((i - 1, j), (i, j + 1)):
        if a < 0 or b > len(words):
            continue
        neighbour = words[a] if a < i else words[b - 1]
        if norm(neighbour["w"]) in _FUNCTION_WORDS or norm(neighbour["w"]) in own_words or neighbour["p"] >= NEIGHBOUR_MAX_P:
            continue
        top = _match_terms(_strip_punct(_join(words[a:b])), vocabulary)[:1]
        if top and top[0][1] >= max(WINDOW_BONUS, best_score + 0.05):
            return a, b
    return i, j


def _readings(words: list[dict], spans: list[dict]) -> list[str]:
    """Whole-sentence options, most plausible first."""
    def render(choice: dict[int, str]) -> str:
        parts, idx = [], 0
        for sp in spans:
            parts.extend(w["w"] for w in words[idx:sp["i"]])
            tail = words[sp["j"] - 1]["w"][len(_strip_punct(words[sp["j"] - 1]["w"])):]
            parts.append(choice[sp["i"]] + tail)
            idx = sp["j"]
        parts.extend(w["w"] for w in words[idx:])
        return " ".join(parts)

    # Beam over spans: the score is a product of per-span scores, so keeping the best few partial
    # choices at each span finds the same top readings as trying every combination, in linear time.
    beam: list[tuple[float, tuple[str, ...]]] = [(1.0, ())]
    for sp in spans:
        beam = sorted(((score * c["score"], picked + (c["text"],))
                       for score, picked in beam for c in sp["candidates"][:3]),
                      key=lambda sc: -sc[0])[:READINGS_BEAM]
    readings: list[str] = []
    for _, picked in beam:
        text = render({sp["i"]: t for sp, t in zip(spans, picked)})
        if text and normalize(text) not in {normalize(r) for r in readings}:
            readings.append(text.strip())
        if len(readings) == MAX_READINGS:
            break
    return readings


def correction_prior(span: dict, threshold: float) -> float:
    """Heuristic chance (0..1) that a span's best candidate is what the user meant.

    It rewards a high candidate score, a clear lead over the runner-up (the words as heard
    included), agreement between independent signals (learned picks, sound-alike match, the
    biased re-listen), and a recognizer that was itself unsure. Very short words are discounted,
    because a re-listen biased toward a term rewrites them most easily. A single signal is capped well
    below any sensible auto-correct bar: one heuristic alone never rewrites what was heard.
    ``Calibrator.calibrated`` then adjusts this with the user's own answers.
    """
    cands = span["candidates"]
    top = cands[0]
    if "heard" in top["sources"] or len(cands) < 2:
        return 0.0
    margin = top["score"] - cands[1]["score"]
    doubt = 1.0 - min(span["p"] / threshold, 1.0) if threshold > 0 else 0.0
    agree = len(set(top["sources"]))
    prior = top["score"] * (0.62 + 0.3 * min(margin / 0.3, 1.0) + 0.08 * doubt)
    if len(letters(span["heard"])) <= 2:
        prior *= 0.93  # one- and two-letter words ("x") are what a biased re-listen most easily rewrites
    if agree < 2:
        prior = min(prior, 0.75)
    return round(min(prior, 0.99), 3)


def _unfamiliar(span: dict, below: float, personal: frozenset) -> bool:
    """A word recognition could not match to anything, and too unsure of to act on as heard."""
    key = norm(span["heard"])
    if not key or key in personal or _core(span["heard"]) in personal or span["p"] >= below:
        return False
    if all(norm(t) in _FUNCTION_WORDS or norm(t) in _FILLERS for t in span["heard"].split()):
        return False
    return any(ch.isalpha() for ch in key) or len(key) > 1


def _replace_spans(words: list[dict], spans: list[dict], chosen: dict[int, str]) -> tuple[list[dict], list[dict]]:
    """Apply chosen replacements (span start -> text) and re-index the spans that remain."""
    out, kept, idx = [], [], 0
    for sp in spans:
        out.extend(words[idx:sp["i"]])
        if sp["i"] in chosen:
            window = words[sp["i"]:sp["j"]]
            tail = window[-1]["w"][len(_strip_punct(window[-1]["w"])):]
            out.append(_word(chosen[sp["i"]] + tail, 1.0, window[0]["s"], window[-1]["e"])
                       | {"auto": _join(window), "inferred": True})
        else:
            start = len(out)
            out.extend(words[sp["i"]:sp["j"]])
            kept.append(sp | {"i": start, "j": len(out)})
        idx = sp["j"]
    out.extend(words[idx:])
    return out, kept


def analyze(words: list[dict], *, vocabulary, corrections: dict, auto: dict[str, str],
            threshold: float, max_candidates: int = 4, alt_text: str | None = None,
            source: str = "", personal=(), known=(), unfamiliar_below: float = 0.0,
            infer_above: float | None = None, calibrator=None, rejected=None) -> dict:
    """Build the utterance record for one transcription.

    Each uncertain span is classified as *ambiguous* (there are candidates to choose from) or
    *unfamiliar* (nothing sounds like it and the recognizer was below ``unfamiliar_below``; the
    user is asked to repeat or spell it). With ``infer_above`` set, an ambiguous span whose best
    candidate is strongly supported (see ``correction_prior``, calibrated by ``calibrator``) is
    corrected without asking and listed in ``auto`` with ``inferred: True``. ``personal`` are the
    user's top terms (checked for near-misses, phrases included); ``known`` is their whole dictionary, never asked
    about when heard exactly.
    """
    raw_text = _join(words)
    rejected = rejected or {}
    fixed, applied = _apply_auto(words, auto, rejected)
    personal_keys = frozenset(norm(t) for t in (*personal, *known))
    term_keys = personal_keys | {norm(t) for t, _ in vocabulary}  # hearing a known term exactly is not unfamiliar
    spans = []
    own_words = _own_words((*personal, *known))
    phrases = _phrase_near_misses(fixed, personal, rejected)
    within = {k: i for i, (j, _) in phrases.items() for k in range(i, j)}
    suspects = _suspect_words(fixed, threshold, tuple(personal), own_words)
    for idx in sorted({within.get(i, i) for i in suspects} | set(phrases)):
        if spans and idx < spans[-1]["j"]:
            continue
        if idx in phrases:
            j, term = phrases[idx]
            spans.append(_span(fixed, idx, j, vocabulary, corrections, alt_text, max_candidates, threshold,
                               personal_keys, phrase=term))
            continue
        i, j = _widen(fixed, idx, idx + 1, vocabulary, own_words)
        if spans and i < spans[-1]["j"]:
            i = spans[-1]["j"]
        spans.append(_span(fixed, i, j, vocabulary, corrections, alt_text, max_candidates, threshold,
                           personal_keys))
    unclear = [w for w in fixed if w["p"] < threshold and not w.get("auto")
               and norm(w["w"]) not in _FUNCTION_WORDS and norm(w["w"]) not in _FILLERS]
    # Part of asking about unfamiliar words: when most of the message is unclear, ask for all of it.
    garbled = unfamiliar_below > 0 and len(unclear) >= GARBLED_MIN and len(unclear) > GARBLED_SHARE * len(fixed)
    # Nothing to ask when the best choice is the user's own term exactly as heard, or when there is
    # nothing to choose between and the word is not unclear enough to be worth a question.
    spans = [sp for sp in spans
             if sp["candidates"][0]["why"] != "as heard (in your dictionary)"
             and (sp["kind"] == "ambiguous" or _unfamiliar(sp, unfamiliar_below, term_keys))]
    for sp in spans:
        if sp["kind"] == "ambiguous":
            sp["confidence"] = correction_prior(sp, threshold)
    inferred: dict[int, str] = {}
    if infer_above is not None and not garbled:
        for sp in spans:
            if sp["kind"] != "ambiguous" or sp["p"] >= threshold:
                continue  # a confident near-miss of a personal term is always asked, never rewritten
            top = sp["candidates"][0]
            if "phrase" in top["sources"]:
                continue  # as heard is plausible too ("log the full request"): only the user can tell
            if len(set(top["sources"])) < 2 or norm(top["text"]) in {norm(t) for t in rejected.get(normalize(sp["heard"]), ())}:
                continue
            if norm(sp["heard"]) in _FUNCTION_WORDS:
                continue
            sure = calibrator.calibrated(sp["confidence"]) if calibrator else sp["confidence"]
            if sure >= infer_above:
                inferred[sp["i"]] = top["text"]
                applied.append({"heard": sp["heard"], "chosen": top["text"], "inferred": True,
                                "confidence": sure, "prior": sp["confidence"], "why": top["why"]})
    if inferred:
        fixed, spans = _replace_spans(fixed, spans, inferred)
    return {
        "id": uuid.uuid4().hex[:12],
        "ts": time.time(),
        "source": source or "",
        "raw_text": raw_text,
        "text": _join(fixed),
        "words": words,
        "fixed": fixed,
        "auto": applied,
        "spans": spans,
        "garbled": garbled,
        "readings": _readings(fixed, spans) if any(sp["kind"] == "ambiguous" for sp in spans) else [],
        "resolved": False,
    }


def settle_by_context(utterance: dict, model, own=()) -> None:
    """Drop the questions the rest of the sentence already answers: the words as heard fit it, and better
    than anything else offered. It only ever keeps what was heard, never rewrites it, and leaves alone
    the user's taught mishearings and phrases. ``own`` are the user's dictionary terms."""
    words, spans = utterance["fixed"], utterance["spans"]
    doubtful = {k for sp in spans for k in range(sp["i"], sp["j"]) if sp["kind"] == "unfamiliar" or len(spans) > 1}
    if utterance["garbled"] or not spans or len(doubtful) > max(1, UNRELIABLE_SHARE * len(words)):
        return
    own = {norm(t) for t in own}

    def settled(sp) -> bool:
        left, right = [w["w"] for w in words[:sp["i"]]], [w["w"] for w in words[sp["j"]:]]
        if len(left) + len(right) < 2:
            return False  # no sentence to speak of
        last = words[sp["j"] - 1]["w"]
        right = [last[len(_strip_punct(last)):], *right] if _strip_punct(last) != last else right
        if not right or right[-1][-1:] not in (".", "?", "!"):
            right = [*right, "."]  # the model expects whole sentences
        others = [c for c in sp["candidates"] if "heard" not in c["sources"]]
        if any({"learned", "phrase"} & set(c["sources"]) for c in others):
            return False
        fit = model.fit(left, sp["heard"], right)
        if fit is None or fit < FITS:
            return False
        for c in others:
            mine = norm(c["text"]) in own
            if model.ordinary(c["text"]) and not mine:
                other = model.fit(left, c["text"], right)
                if other is None or fit < other + FITS_BETTER:
                    return False
            elif fit < (FITS_OVER_OWN if mine and norm(sp["heard"]) not in _FUNCTION_WORDS else FITS_OVER_TERM):
                return False
        return True

    obvious = [sp for sp in spans if settled(sp)]
    if obvious:
        utterance["spans"] = [sp for sp in spans if sp not in obvious]
        utterance["settled"] = [sp["heard"] for sp in obvious]
        utterance["readings"] = (_readings(words, utterance["spans"])
                                 if any(sp["kind"] == "ambiguous" for sp in utterance["spans"]) else [])


def _fixed_words(utterance: dict) -> list[dict]:
    if utterance.get("fixed") is not None:
        return utterance["fixed"]
    # Utterances recorded before "fixed" was stored: re-apply the learned corrections.
    fixed, _ = _apply_auto(utterance["words"], {normalize(a["heard"]): a["chosen"] for a in utterance["auto"]})
    return fixed


def confirmed_text(utterance: dict, answers: dict[str, str]) -> str:
    """The sentence the user confirmed word by word.

    ``answers`` maps a span's normalized ``heard`` text to the word(s) the user chose; spans
    without an answer keep what was heard. Spans index into the corrected words (learned and
    inferred corrections applied), and each span keeps its trailing punctuation.
    """
    fixed = _fixed_words(utterance)
    parts, idx = [], 0
    for sp in utterance["spans"]:
        parts.extend(w["w"] for w in fixed[idx:sp["i"]])
        chosen = answers.get(normalize(sp["heard"]))
        if chosen is None:
            parts.extend(w["w"] for w in fixed[sp["i"]:sp["j"]])
        else:
            last = fixed[sp["j"] - 1]["w"]
            tail = last[len(_strip_punct(last)):]
            parts.append(chosen if not tail or chosen.endswith(tail) else chosen + tail)
        idx = sp["j"]
    parts.extend(w["w"] for w in fixed[idx:])
    return " ".join(parts)


def span_in_context(utterance: dict, sp: dict, around: int = 3) -> str:
    """The flagged words with a few of their neighbours, to recognize the place in the sentence."""
    fixed = _fixed_words(utterance)
    start, end = max(sp["i"] - around, 0), min(sp["j"] + around, len(fixed))
    return ("… " if start else "") + _join(fixed[start:end]) + (" …" if end < len(fixed) else "")


def hotword_terms(utterance: dict, limit: int = 12) -> list[str]:
    """Vocabulary candidates worth biasing a re-listen pass toward."""
    terms = []
    for sp in utterance["spans"]:
        for c in sp["candidates"]:
            if "heard" not in c["sources"] and c["text"] not in terms:
                terms.append(c["text"])
    return terms[:limit]
