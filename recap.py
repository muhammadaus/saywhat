"""The pronunciation recap: which sounds keep coming out differently, and which misheard words were not
the speaker's doing. It always says something, including why there is nothing to report.

Evidence comes from everyday dictation. Words heard clearly say how this speaker makes each sound;
doubtful words keep a few numbers about their sounds until the user says what they meant (review.py).
No audio and no sentences are kept. Judged by accent.py, against American and British English alike.
"""

from __future__ import annotations

import sys
import threading
import time
from contextlib import nullcontext

from . import accent, phonemes
from .align import norm, normalize, tokens
from .confidence import _FILLERS, _FUNCTION_WORDS
from .review import WordReview

_KEY = "pronunciation_evidence"
_STATUS = "pronunciation_status"
KEEP_DAYS = 30
SHOW_DAYS = 7
MAX_DOUBTFUL = 150
MAX_WORDS = 40        # words remembered per sound and day
CLEAR = 0.8           # recognition confidence above which a word is taken as what was said
CHUNK_SECONDS = 20
MIN_WORDS = 40        # clearly heard words needed before sounds are judged
# A sound is reported when, over at least this many uses in this many different words, it fits this many
# spreads worse than usual, and that is unlikely to be chance. See accent.USUAL for how this was checked.
MIN_USES, MIN_DIFFERENT, MIN_GAP, MIN_SURE = 5, 4, 1.0, 3.0
MAX_SOUNDS = 3
_DAY = 86400
_busy = threading.Lock()  # one recording at a time: this is background work


def _transaction(store):
    return getattr(store, "transaction", nullcontext)()


def _date(when: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(when))


# -- collecting ------------------------------------------------------------------------------------
def describe(utt: dict, *, language: str, accent: str) -> dict:
    """What ``examine`` needs to know about a recording besides its audio. Doubtful words carry the
    same ids as in the word review, which is where the user says what they meant."""
    doubtful = {f'{utt["id"]}:{sp["i"]}': [sp["heard"], sp["s"], sp["e"]]
                for sp in utt["spans"] + (utt.get("settled") or [])}
    doubtful.update({f'{utt["id"]}:{i}': [w["auto"], w["s"], w["e"]]
                     for i, w in enumerate(utt.get("fixed") or []) if w.get("auto")})
    return {"words": [[w["w"], w["p"], w["s"], w["e"]] for w in utt["words"]], "doubtful": doubtful,
            "language": language, "accent": accent}


def english(language: str) -> bool:
    return not language or language.lower().startswith("en")


def _chunks(words: list[list]) -> list[list[list]]:
    out: list[list[list]] = []
    for w in words:
        if w[3] <= w[2] or not tokens(w[0]):
            continue
        if not out or w[3] - out[-1][0][2] > CHUNK_SECONDS:
            out.append([])
        out[-1].append(w)
    return out


def _sound() -> dict:
    return {"n": 0, "sum": 0.0, "words": {}, "as": {}}


def examine(analyzer, samples, note: dict, ordinary=None) -> dict:
    """The evidence in one recording. Raises when the phone recognizer can't be used."""
    from .prosody import SR
    voices = phonemes.espeak_voices(note["language"], note["accent"])
    evidence = {"clips": 1, "words": 0, "sounds": {}, "doubtful": {}}
    for chunk in _chunks(note["words"]):
        begin = max(chunk[0][2] - 0.15, 0.0)
        part = samples[int(begin * SR):int((chunk[-1][3] + 0.25) * SR)]
        if len(part) < SR // 4:
            continue
        post = analyzer.posteriors(part)
        spoken = [(w, t) for w in chunk for t in tokens(w[0])]
        for (w, word), row in zip(spoken, accent.word_fits(post, [t for _, t in spoken], voices)):
            key = norm(word)
            unsure = any(s < w[3] and w[2] < e for _, s, e in note["doubtful"].values())
            if w[1] < CLEAR or unsure or key in _FUNCTION_WORDS or key in _FILLERS or accent.technical(word, ordinary):
                continue
            evidence["words"] += 1
            for sound, gap, instead in row:
                _merge_sound(evidence["sounds"].setdefault(sound, _sound()),
                             {"n": 1, "sum": gap, "words": {key: [1, gap]},
                              "as": {instead: 1} if gap < -1 and instead != sound else {}})
        for key, (_, start, end) in note["doubtful"].items():
            if chunk[0][2] <= start <= chunk[-1][3]:
                evidence["doubtful"][key] = {"ts": int(time.time()),
                                             "moments": accent.window(post, start - begin, end - begin)}
    return evidence


def _merge_sound(entry: dict, add: dict) -> None:
    entry["n"] += add["n"]
    entry["sum"] = round(entry["sum"] + add["sum"], 3)
    for other, n in add["as"].items():
        entry["as"][other] = entry["as"].get(other, 0) + n
    for word, (n, gap) in add["words"].items():
        if word in entry["words"] or len(entry["words"]) < MAX_WORDS:
            old = entry["words"].get(word, [0, 0.0])
            entry["words"][word] = [old[0] + n, round(old[1] + gap, 3)]


def _merge(into: dict, add: dict) -> None:
    for count in ("clips", "words"):
        into[count] = into.get(count, 0) + add.get(count, 0)
    sounds = into.setdefault("sounds", {})
    for sound, entry in add.get("sounds", {}).items():
        _merge_sound(sounds.setdefault(sound, _sound()), entry)


def save(store, evidence: dict, now: float | None = None) -> None:
    now = now or time.time()
    since = now - KEEP_DAYS * _DAY
    with _transaction(store):
        data = store.get(_KEY, None) or {}
        days = {d: v for d, v in (data.get("days") or {}).items() if d >= _date(since)}
        _merge(days.setdefault(_date(now), {}), evidence)
        doubtful = {k: v for k, v in (data.get("doubtful") or {}).items() if v["ts"] >= since}
        doubtful.update(evidence["doubtful"])
        store.set(_KEY, {"days": days, "doubtful": dict(list(doubtful.items())[-MAX_DOUBTFUL:])})


def clear(store) -> None:
    store.set(_KEY, None)


def status(store) -> dict:
    return store.get(_STATUS, None) or {}


def note_status(store, **fields) -> None:
    """Remember how the recap is set up and what last went wrong, so an empty one can explain itself."""
    with _transaction(store):
        known = status(store)
        if any(k not in known or known[k] != v for k, v in fields.items()):
            store.set(_STATUS, {**known, **fields})


def missing() -> str | None:
    """What keeps this Python from judging sounds, if anything."""
    have = phonemes.status()["installed"]
    fixes = []
    if not have["allosaurus"]:
        fixes.append(f"Allosaurus is not installed for {sys.executable}. Fix: {sys.executable} -m pip install allosaurus.")
    if not have["espeak"]:
        fixes.append("eSpeak NG is not installed. Fix: apt install espeak-ng, or brew install espeak-ng.")
    return " ".join(fixes) or None


def collect(store, analyzer, samples, note: dict, ordinary=None) -> bool:
    """Examine one recording and keep what it shows. Problems are kept for the recap to tell, not raised."""
    problem = missing()
    if problem is None:
        try:
            with _busy:
                evidence = examine(analyzer, samples, note, ordinary)
            save(store, evidence)
        except Exception as exc:
            problem = f"Allosaurus could not analyze a recording ({type(exc).__name__}: {str(exc)[:200]})."
    note_status(store, problem=problem)
    return problem is None


# -- reporting -------------------------------------------------------------------------------------
def _evidence(store, days: int, now: float) -> dict:
    total: dict = {}
    for day, found in ((store.get(_KEY, None) or {}).get("days") or {}).items():
        if day > _date(now - days * _DAY):
            _merge(total, found)
    return total


def patterns(evidence: dict) -> list[dict]:
    """Sounds that came out differently across many words, clearest first."""
    found = []
    for sound, e in (evidence.get("sounds") or {}).items():
        gap = -e["sum"] / e["n"]
        if e["n"] < MIN_USES or len(e["words"]) < MIN_DIFFERENT or gap < MIN_GAP or gap * e["n"] ** 0.5 < MIN_SURE:
            continue
        average = {w: total / n for w, (n, total) in e["words"].items()}
        weak = sorted((w for w in average if average[w] < -1), key=average.get)
        if len(weak) < 2:
            continue
        instead, times = max(e["as"].items(), key=lambda kv: kv[1], default=("", 0))
        if times < 0.4 * sum(e["as"].values()):
            instead = ""  # no one sound took its place
        found.append({"sound": sound, "instead": instead, "gap": round(gap, 2), "uses": e["n"], "words": weak[:4]})
    return sorted(found, key=lambda f: -f["gap"])


def _misheard(store, days: int, sounds: list[dict]) -> list[dict]:
    """Words the user corrected, each with what can honestly be said about the cause."""
    moments = (store.get(_KEY, None) or {}).get("doubtful") or {}
    voices = phonemes.espeak_voices("en", status(store).get("accent", ""))
    words: dict[tuple[str, str], dict] = {}
    for e in WordReview(store).entries(days):
        if e["status"] != "misread":
            continue
        item = words.setdefault((normalize(e["heard"]), normalize(e["meant"])),
                                {"heard": e["heard"], "meant": e["meant"], "times": 0, "cause": "unclear", "sound": ""})
        item["times"] += 1
        if any(accent.technical(t) for t in tokens(e["meant"])):
            item["cause"] = "technical"
        elif e["id"] in moments and item["cause"] != "dictation":
            try:
                if accent.said_as_meant(moments[e["id"]]["moments"], e["meant"], e["heard"], voices):
                    item.update(cause="dictation", sound="")
                    continue
                meant, heard = ({p for w in phonemes.expected_phones(t.lower(), voices[0]) for p in w["phones"]}
                                for t in (e["meant"], e["heard"]))
            except Exception:  # eSpeak can't run here: the cause stays unclear
                continue
            hit = next((f["sound"] for f in sounds if f["sound"] in meant - heard), "")
            if hit:
                item.update(cause="sound", sound=hit)
    return sorted(words.values(), key=lambda w: -w["times"])


def recap(store, *, days: int = SHOW_DAYS, now: float | None = None) -> dict:
    now = now or time.time()
    evidence = _evidence(store, days, now)
    if evidence.get("words", 0) < MIN_WORDS:
        longer = _evidence(store, KEEP_DAYS, now)
        if longer.get("words", 0) > evidence.get("words", 0):
            evidence, days = longer, KEEP_DAYS
    enough = evidence.get("words", 0) >= MIN_WORDS
    sounds = patterns(evidence)[:MAX_SOUNDS] if enough else []
    return {"days": days, "recordings": evidence.get("clips", 0), "clear_words": evidence.get("words", 0),
            "enough": enough, "sounds": sounds, "misheard": _misheard(store, days, sounds)}


def _why_little(known: dict, found: dict) -> str:
    """Why sounds can't be judged yet, and what to do about it."""
    turn_on = "hermes config set plugins.entries.saywhat.settings.pronunciation_analysis all"
    mode = known.get("mode")
    if not mode:
        return ("saywhat has not transcribed a voice message since this recap was added. If that is wrong, make sure "
                "Hermes uses it: hermes config set stt.provider saywhat")
    if mode in ("practice", "off"):
        return f'pronunciation_analysis is set to "{mode}", so everyday dictation is not checked. Turn it on: {turn_on}'
    if mode == "daily" and not known.get("queue"):
        return f'pronunciation_analysis is "daily" but daily_queue_path is not set. Simplest fix: {turn_on}'
    if known.get("problem"):
        return known["problem"]
    if known.get("other_language") and not found["recordings"]:
        return (f'Only English is judged, and the last recording was taken for "{known["other_language"]}". If that is '
                "wrong, set the language: hermes config set plugins.entries.saywhat.settings.language en")
    return (f'So far {found["clear_words"]} words were heard clearly, in {found["recordings"]} recordings. It takes '
            f"about {MIN_WORDS} to tell a habit from chance, so keep dictating.")


def text(store, *, days: int = SHOW_DAYS, now: float | None = None) -> str:
    """The recap the user reads. Single words only, never sentences, as it may be sent to a chat."""
    found, known = recap(store, days=days, now=now), status(store)
    lines = [f'Your pronunciation (last {found["days"]} days)']
    if not found["enough"]:
        lines.append("Your sounds can't be judged yet. " + _why_little(known, found))
    else:
        lines.append(f'From {found["clear_words"]} clearly heard words in {found["recordings"]} recordings. American and '
                     "British pronunciations both count as right.")
        if known.get("problem"):
            lines.append("Some recordings are missing: " + known["problem"])
        if not found["sounds"]:
            lines.append("No sound stood out as different, so there is nothing to work on here.")
    for f in found["sounds"]:
        came = f'closer to {phonemes.label(f["instead"])}' if f["instead"] else "differently"
        lines.append(f'- {phonemes.label(f["sound"])} often came out {came}, for example in {", ".join(f["words"])}.')
        if f["instead"]:
            lines.append(f'    To try: {phonemes.pair_tip(f["sound"], f["instead"])}.')
        behind = [w["meant"] for w in found["misheard"] if w["sound"] == f["sound"]]
        lines.append("    It may be why these were misheard: " + ", ".join(behind[:4]) + "." if behind else
                     "    Those words were still understood, so this may simply be your accent.")
    if found["misheard"]:
        lines.append("Misheard words you corrected:")
    causes = {"dictation": "you said it as you meant it; the dictation got it wrong",
              "technical": "a name or technical term, so your pronunciation is not judged",
              "unclear": "can't tell whether it was you or the dictation"}
    for w in found["misheard"][:8]:
        cause = causes.get(w["cause"]) or f'may come from {phonemes.label(w["sound"])}, above'
        lines.append(f'- "{w["heard"]}" -> "{w["meant"]}": {cause}.')
    if found["sounds"]:
        lines.append("This comes from an automatic listener. On test speakers about 1 in 4 of the sounds it named were fine.")
    return "\n".join(lines)
