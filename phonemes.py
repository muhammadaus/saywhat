"""Phone-level pronunciation: what the speaker should have said, what they said, and where they differ.

Expected phones come from eSpeak NG (grapheme-to-phoneme, a local binary). Heard phones come
from Allosaurus, a universal phone recognizer that runs on CPU. Both emit IPA, but in different
inventories (eSpeak writes "tʃ", "eɪ", "ɚ"; Allosaurus writes "t ʃ", "e ɪ", "ə ɹ", "tʰ"), so both
sides are folded to one broad inventory before a feature-weighted alignment compares them.

Allosaurus and eSpeak are optional: nothing here imports or runs them until asked, and every
entry point reports what is missing instead of raising.
"""

from __future__ import annotations

import importlib.util
import pickle
import shutil
import subprocess
import threading
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from .align import norm, tokens
from .phonetics import is_acronym, letters

PRIMARY, SECONDARY = "ˈ", "ˌ"

# -- broad inventory -------------------------------------------------------------------------
# Marks that never change which phoneme a speaker meant: length, aspiration, syllabicity,
# retraction/lowering diacritics, tie bars, zero-width joiners eSpeak puts inside diphthongs.
_DROP = set("ːˑʰʲʷ̥̩̯̠̞̝̃͡‍‌") | {"͡", "͜", "-"}
# Sequences each recognizer writes as one symbol but the other writes as two.
_SPLIT = {
    "tʃ": ["t", "ʃ"], "dʒ": ["d", "ʒ"], "ʧ": ["t", "ʃ"], "ʤ": ["d", "ʒ"],
    "eɪ": ["e", "ɪ"], "aɪ": ["a", "ɪ"], "ɔɪ": ["ɔ", "ɪ"], "oʊ": ["o", "ʊ"], "əʊ": ["o", "ʊ"],
    "aʊ": ["a", "ʊ"], "ɪə": ["ɪ", "ə"], "eə": ["ɛ", "ə"], "ʊə": ["ʊ", "ə"],
    "ɚ": ["ə", "ɹ"], "ɝ": ["ɜ", "ɹ"],
}
# Symbols that name the same English phoneme in broad transcription.
_FOLD = {
    "r": "ɹ", "ɻ": "ɹ", "ɾ": "t", "ɫ": "l", "g": "ɡ", "ʍ": "w", "ɐ": "ə", "ɘ": "ə", "ɵ": "o",
    "ɒ": "ɑ", "ɯ": "u", "ʉ": "u", "ø": "o", "ɜ": "ə", "ɨ": "ɪ", "ᵻ": "ɪ", "ɑ̃": "ɑ", "x": "h",
    "ç": "h", "ʔ": "", "ɦ": "h",
}

VOWELS = {
    # phone: (height 0=close..3=open, backness 0=front..2=back, rounded)
    "i": (0, 0, 0), "ɪ": (0.6, 0.3, 0), "e": (1, 0, 0), "ɛ": (2, 0, 0), "æ": (2.6, 0, 0),
    "a": (3, 0.6, 0), "ə": (1.5, 1, 0), "ʌ": (2, 1.4, 0), "ɑ": (3, 2, 0), "ɔ": (2, 2, 1),
    "o": (1, 2, 1), "ʊ": (0.6, 1.7, 1), "u": (0, 2, 1), "y": (0, 0, 1),
}
CONSONANTS = {
    # phone: (place 0=lips..6=glottis, manner, voiced)
    "p": (0, "stop", 0), "b": (0, "stop", 1), "m": (0, "nasal", 1), "w": (0, "glide", 1),
    "f": (1, "fric", 0), "v": (1, "fric", 1), "θ": (2, "fric", 0), "ð": (2, "fric", 1),
    "t": (3, "stop", 0), "d": (3, "stop", 1), "n": (3, "nasal", 1), "s": (3, "fric", 0),
    "z": (3, "fric", 1), "l": (3, "lateral", 1), "ɹ": (3.5, "approx", 1),
    "ʃ": (4, "fric", 0), "ʒ": (4, "fric", 1), "j": (5, "glide", 1),
    "k": (5.5, "stop", 0), "ɡ": (5.5, "stop", 1), "ŋ": (5.5, "nasal", 1), "h": (6, "fric", 0),
}
_MANNER_GROUP = {"stop": 0, "fric": 1, "nasal": 2, "approx": 3, "lateral": 3, "glide": 3}
_SYMBOLS = sorted(set(VOWELS) | set(CONSONANTS) | set(_SPLIT) | set(_FOLD), key=len, reverse=True)

# What a phone sounds like, for people who don't read IPA.
LABELS = {
    "θ": "'th' as in think", "ð": "'th' as in this", "ɹ": "'r' as in red", "l": "'l' as in light",
    "v": "'v' as in very", "w": "'w' as in wet", "f": "'f' as in fan", "b": "'b' as in bat",
    "p": "'p' as in pat", "s": "'s' as in sip", "z": "'z' as in zip", "ʃ": "'sh' as in ship",
    "ʒ": "the 'zh' in measure", "t": "'t' as in tip", "d": "'d' as in dip", "k": "'k' as in kit",
    "ɡ": "'g' as in go", "ŋ": "'ng' as in sing", "n": "'n' as in no", "m": "'m' as in me",
    "h": "'h' as in hat", "j": "'y' as in yes", "i": "the 'ee' in sheep", "ɪ": "the 'i' in ship",
    "e": "the 'ay' in say", "ɛ": "the 'e' in bed", "æ": "the 'a' in cat", "a": "the 'i' in time",
    "ə": "the weak 'a' in about", "ʌ": "the 'u' in cup", "ɑ": "the 'a' in father",
    "ɔ": "the 'aw' in law", "o": "the 'o' in go", "ʊ": "the 'oo' in book", "u": "the 'oo' in food",
    "y": "a rounded 'ee'",
}
# Mouth-position tips for the substitutions English listeners notice most (expected, heard).
_PAIR_TIPS = {
    ("θ", "t"): "let the tongue tip rest lightly between the teeth and blow air, don't tap it",
    ("θ", "s"): "move the tongue tip forward to touch the teeth instead of hissing behind them",
    ("θ", "f"): "use the tongue against the teeth, not the lower lip",
    ("ð", "d"): "rest the tongue between the teeth and let it buzz, without a tap",
    ("ð", "z"): "move the tongue tip forward to the teeth and keep the buzz",
    ("ɹ", "l"): "curl the tongue back without touching the roof of the mouth",
    ("l", "ɹ"): "press the tongue tip on the ridge behind the top teeth",
    ("v", "w"): "touch the top teeth to the lower lip and buzz",
    ("v", "b"): "let air flow between the teeth and lip; don't close the lips",
    ("w", "v"): "round the lips without touching the teeth",
    ("ɪ", "i"): "keep it short and relaxed (ship, not sheep)",
    ("i", "ɪ"): "stretch it longer with a tighter smile (sheep, not ship)",
    ("æ", "ɛ"): "drop the jaw further (cat, not bet)",
    ("ʊ", "u"): "keep it short and relaxed (book, not food)",
    ("ʃ", "s"): "pull the tongue back a little and round the lips",
    ("z", "s"): "keep the voice on through the end: your throat should buzz",
    ("ŋ", "n"): "lift the back of the tongue, not the tip, and don't add a 'g'",
    ("h", ""): "breathe it out audibly before the vowel",
}


def broad(phone: str) -> list[str]:
    """One IPA symbol (or eSpeak/Allosaurus unit) as broad phones; stress marks removed."""
    s = unicodedata.normalize("NFD", phone.replace(PRIMARY, "").replace(SECONDARY, ""))
    s = "".join(ch for ch in s if ch not in _DROP and not unicodedata.combining(ch))
    out: list[str] = []
    i = 0
    while i < len(s):
        sym = next((x for x in _SYMBOLS if s.startswith(x, i)), s[i])
        i += len(sym)
        parts = _SPLIT.get(sym, [sym])
        for p in parts:
            p = _FOLD.get(p, p)
            if p:
                out.append(p)
    return out


def is_vowel(phone: str) -> bool:
    return phone in VOWELS


def distance(a: str, b: str) -> float:
    """0 (same phoneme) .. 1 (unrelated): how far apart two broad phones sound."""
    if a == b:
        return 0.0
    if a in VOWELS and b in VOWELS:
        (h1, b1, r1), (h2, b2, r2) = VOWELS[a], VOWELS[b]
        return min(1.0, abs(h1 - h2) / 3 * 0.55 + abs(b1 - b2) / 2 * 0.4 + 0.15 * (r1 != r2) + 0.1)
    if a in CONSONANTS and b in CONSONANTS:
        (p1, m1, v1), (p2, m2, v2) = CONSONANTS[a], CONSONANTS[b]
        manner = 0.0 if m1 == m2 else 0.25 if _MANNER_GROUP[m1] == _MANNER_GROUP[m2] else 0.45
        return min(1.0, abs(p1 - p2) / 6 * 0.5 + manner + 0.25 * (v1 != v2) + 0.05)
    if {a, b} in ({"j", "i"}, {"w", "u"}):
        return 0.4
    return 1.0


def label(phone: str) -> str:
    return LABELS.get(phone, f"/{phone}/")


def pair_tip(expected: str, heard: str) -> str:
    """A concrete mouth-position hint for saying ``expected`` where ``heard`` came out."""
    if (expected, heard) in _PAIR_TIPS:
        return _PAIR_TIPS[(expected, heard)]
    if heard == "" and expected in CONSONANTS:
        return f"say the {label(expected)} sound fully instead of dropping it"
    if heard == "":
        return f"give the vowel ({label(expected)}) its own beat"
    if expected in CONSONANTS and heard in CONSONANTS:
        (_, m1, v1), (_, m2, v2) = CONSONANTS[expected], CONSONANTS[heard]
        if m1 == m2 and v1 != v2:
            return "keep your voice buzzing through it" if v1 else "say it with breath only, no buzz"
    return f"aim for {label(expected)} rather than {label(heard)}"


# -- expected phones: eSpeak NG ----------------------------------------------------------------
def espeak_binary() -> Optional[str]:
    return shutil.which("espeak-ng") or shutil.which("espeak")


def espeak_voices(language: str, accent: str) -> list[str]:
    """The reference pronunciations a word may match. For English that is always both American and
    British, after the ``reference_accent`` setting; a word said right in any of them is right."""
    lang = (language or "").lower()
    if not lang or lang.startswith("en"):
        return list(dict.fromkeys([accent or "en-us", "en-us", "en-gb"]))
    return [lang]


@lru_cache(maxsize=4096)
def _espeak_word(word: str, voice: str) -> tuple[tuple[str, int], ...]:
    """Broad phones of one word, each with a syllable-nucleus stress level: 2 primary, 1 secondary,
    0 unstressed nucleus, -1 not a nucleus (a consonant, or the glide of a diphthong)."""
    exe = espeak_binary()
    if not exe:
        return ()
    spoken = " ".join(letters(word).upper()) if is_acronym(word) else word
    out = subprocess.run([exe, "-q", "--ipa", "--sep=_", "-v", voice, spoken], capture_output=True,
                         text=True, timeout=10, stdin=subprocess.DEVNULL).stdout
    phones: list[tuple[str, int]] = []
    for unit in out.replace("\n", " ").replace(" ", "_").split("_"):
        stress = 2 if PRIMARY in unit else 1 if SECONDARY in unit else 0
        nucleus_done = False
        for p in broad(unit):  # eSpeak writes a diphthong as one unit: its first vowel is the nucleus
            if is_vowel(p) and not nucleus_done:
                phones.append((p, stress))
                nucleus_done = True
            else:
                phones.append((p, -1))
    return tuple(phones)


def expected_phones(text: str, voice: str = "en-us") -> list[dict]:
    """Per word of ``text``: broad phones, which of them are syllable nuclei, and the syllable
    (0-based nucleus index) carrying main stress."""
    words = []
    for word in tokens(text):
        if not norm(word):
            continue
        units = _espeak_word(word, voice)
        levels = [s for _, s in units if s >= 0]
        words.append({"word": word, "phones": [p for p, _ in units],
                      "nuclei": [s >= 0 for _, s in units], "syllables": len(levels),
                      "stress": levels.index(2) if 2 in levels else None})
    return words


# -- heard phones: Allosaurus -----------------------------------------------------------------
TOPK = 5  # alternatives per phone, so near-ties are not reported as errors


class _TensorsOnly:
    """Stands in for ``pickle`` when reading Allosaurus's weights: it can build tensors and nothing else."""
    _ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor"),
                ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter")}
    __name__ = "pickle"  # torch names it in its messages

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in _TensorsOnly._ALLOWED or module == "torch" and name.endswith("Storage"):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"{module}.{name} has no place in a model's weights")

    @classmethod
    def load(cls, file, **kwargs):
        return cls.Unpickler(file, **kwargs).load()


def _open_allosaurus():
    """Allosaurus's model file dates from 2020, in a format that recent PyTorch releases refuse to read by
    default. Read it the old way, for this file only, accepting nothing but tensors."""
    from allosaurus.am import utils
    from allosaurus.app import read_recognizer
    real = utils.torch

    class Torch:
        def __getattr__(self, name):
            return getattr(real, name)

        @staticmethod
        def load(path, **kwargs):
            return real.load(path, weights_only=False, pickle_module=_TensorsOnly, **kwargs)

    utils.torch = Torch()
    try:
        return read_recognizer()
    finally:
        utils.torch = real


class PhoneRecognizer:
    """Allosaurus, loaded on first use and shared across threads. ``recognize`` takes a 16 kHz
    mono WAV and returns timed broad phones."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    @staticmethod
    def installed() -> bool:
        return importlib.util.find_spec("allosaurus") is not None

    def _load(self):
        with self._lock:
            if self._model is None:
                self._model = _open_allosaurus()
            return self._model

    def recognize(self, wav_path: str, lang: str = "eng") -> list[dict]:
        raw = self._load().recognize(wav_path, lang, topk=TOPK, timestamp=True)
        return parse_timed(raw)

    def posteriors(self, wav_path: str, lang: str = "eng") -> Posteriors:
        """What Allosaurus heard before it settles on one phone per moment."""
        import numpy as np
        from allosaurus.am.utils import move_to_ndarray, move_to_tensor
        from allosaurus.audio import read_audio
        model = self._load()
        feats = np.nan_to_num(model.pm.compute(read_audio(wav_path)))  # pure silence has no features
        batch, lengths = move_to_tensor([feats[None], np.array([len(feats)], dtype=np.int32)], model.config.device_id)
        scores = move_to_ndarray(model.am(batch, lengths))[0].astype(np.float64)
        mask = model.lm.inventory.get_mask(lang, approximation=False)
        columns = sorted(mask.unit_map)  # 0 is the blank
        scores = scores[:, columns]
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
        names = [(broad(u) or [""])[0] for u in mask.get_units(columns)[1:]]
        phones = sorted(set(names) - {""})
        member = np.array([[name == p for p in phones] for name in names], dtype=np.float64)
        return Posteriors(scores[:, 0], scores[:, 1:] @ member, phones, model.config.window_shift)


@dataclass
class Posteriors:
    """How likely each broad phone is in each 10 ms frame: ``phones`` names the columns of ``probs``."""
    blank: "object"   # (frames,)
    probs: "object"   # (frames, phones)
    phones: list[str]
    shift: float = 0.01


def parse_timed(raw: str) -> list[dict]:
    """Allosaurus ``timestamp=True`` output as broad timed phones. Each line is "start dur phone",
    or with ``topk`` > 1 "start dur phone (prob) alt (prob) ...": the alternatives are kept in
    ``alts`` (broad phone -> probability) so a close call is not mistaken for a mispronunciation.
    Allosaurus reports a fixed frame duration, so each phone ends where the next one starts."""
    rows = []
    for line in (raw or "").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            start, dur = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        alts: dict[str, float] = {}
        cands = parts[2:]
        for k, sym in enumerate(cands):
            if sym.startswith("(") or sym == "<blk>":
                continue
            nxt = cands[k + 1] if k + 1 < len(cands) else ""
            try:
                prob = float(nxt.strip("()")) if nxt.startswith("(") else 1.0
            except ValueError:
                prob = 1.0
            first = (broad(sym) or [""])[0]
            if first:
                alts[first] = alts.get(first, 0.0) + prob
        top = broad(parts[2])
        for k, p in enumerate(top):
            rows.append({"p": p, "s": start, "e": start + dur, "conf": round(alts.get(p, 1.0), 3),
                         "alts": alts if k == 0 else {p: 1.0}})
    for a, b in zip(rows, rows[1:]):
        a["e"] = max(a["e"], min(b["s"], a["s"] + 0.3))
    return rows


def allosaurus_lang(language: str) -> str:
    lang = (language or "").lower()
    return "eng" if not lang or lang.startswith("en") else "ipa"


# -- alignment ----------------------------------------------------------------------------------


GAP = 0.6          # cost of a phone missing on either side
ALT_MIN = 0.12      # an alternative at least this likely counts as possibly what was said
ALT_PENALTY = 0.25  # cost of preferring a recognizer alternative over its best guess


def _sub_cost(expected: str, row) -> float:
    if isinstance(row, str):
        return distance(expected, row)
    best = distance(expected, row["p"])
    for alt, prob in (row.get("alts") or {}).items():
        if prob >= ALT_MIN and alt != row["p"]:
            best = min(best, distance(expected, alt) + ALT_PENALTY)
    return best


def align(expected: list[str], heard: list) -> list[tuple[Optional[int], Optional[int]]]:
    """Needleman-Wunsch over broad phones with feature-weighted substitution costs. ``heard`` is
    broad phones or timed rows from ``parse_timed`` (whose alternatives soften the cost).
    Returns (expected index | None, heard index | None) pairs in order."""
    n, m = len(expected), len(heard)
    sub_cost = [[_sub_cost(e, h) for h in heard] for e in expected]
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i * GAP
    for j in range(1, m + 1):
        cost[0][j] = j * GAP
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j - 1] + sub_cost[i - 1][j - 1],
                             cost[i - 1][j] + GAP, cost[i][j - 1] + GAP)
    pairs = []
    i, j = n, m
    while i or j:
        if i and j and abs(cost[i][j] - cost[i - 1][j - 1] - sub_cost[i - 1][j - 1]) < 1e-9:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and abs(cost[i][j] - cost[i - 1][j] - GAP) < 1e-9:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]

CLEAR_MISS = 0.45  # vowels this far apart are a different vowel to a listener


def is_issue(expected: str, heard: str, *, nucleus: bool, after_vowel: bool) -> bool:
    """Whether a listener would hear ``heard`` as a different sound from ``expected``. Accent
    variation that doesn't change the word is left alone: weak vowels, diphthong glides, the
    non-rhotic 'r' after a vowel, and an American flap where a 't' is written."""
    if expected == heard:
        return False
    if expected in VOWELS:
        if not nucleus:
            return False  # the glide of a diphthong ("o" for "oʊ")
        if expected == "ə" or heard == "ə" and expected in ("ɪ", "ʌ", "ɛ"):
            return False  # vowel reduction in weak syllables
        return not heard or distance(expected, heard) >= CLEAR_MISS
    if expected == "ɹ" and after_vowel and not heard:
        return False
    if (expected, heard) == ("t", "d") and after_vowel:
        return False
    return True  # consonants are contrastive: any change can change the word


SURE = 0.5  # recognizer probability above which a substitution is reported as confident


def compare(words: list[dict], heard: list[dict]) -> dict:
    """Align the expected phones of ``words`` (from ``expected_phones``) with timed ``heard``
    phones. Per word: which phones came out differently, and the heard vowels' timings."""
    flat, owner, nucleus = [], [], []
    for w_i, w in enumerate(words):
        flat += w["phones"]
        nucleus += w.get("nuclei") or [is_vowel(p) for p in w["phones"]]
        owner += [w_i] * len(w["phones"])
    pairs = align(flat, heard)
    out = [{"word": w["word"], "expected": " ".join(w["phones"]), "heard": [], "issues": [],
            "matched": 0, "total": len(w["phones"]), "vowels": []} for w in words]
    last_word = 0
    for e, h in pairs:
        w_i = owner[e] if e is not None else last_word
        if not out:
            break
        last_word = w_i
        rec = out[w_i]
        if h is not None:
            rec["heard"].append(heard[h]["p"])
        if e is None:
            continue
        exp = flat[e]
        row = heard[h] if h is not None else None
        got = row["p"] if row else ""
        after_vowel = e > 0 and is_vowel(flat[e - 1])
        if not is_issue(exp, got, nucleus=nucleus[e], after_vowel=after_vowel):
            rec["matched"] += 1
        elif row and any(p >= ALT_MIN and not is_issue(exp, alt, nucleus=nucleus[e], after_vowel=after_vowel)
                         for alt, p in (row.get("alts") or {}).items()):
            rec["matched"] += 1  # a near-tie: the recognizer also heard it as the right sound
        else:
            # Confident: the recognizer was sure of a different sound. A dropped sound or an unsure
            # substitution is often the phone recognizer's miss, not the speaker's.
            sure = bool(row) and row.get("conf", 1.0) >= SURE
            rec["matched"] += 0 if sure else 0.5
            rec["issues"].append({"expected": exp, "heard": got or None,
                                  "kind": "dropped" if not got else "substituted",
                                  "confidence": "high" if sure else "low",
                                  "say": label(exp), "tip": pair_tip(exp, got)})
        if nucleus[e]:
            rec["vowels"].append(heard[h] if h is not None and is_vowel(got) else None)
    for rec in out:
        rec["heard"] = " ".join(rec["heard"])
    total = sum(r["total"] for r in out)
    for rec in out:
        rec["matched"] = round(rec["matched"], 1)
    return {"words": out, "accuracy": round(100 * sum(r["matched"] for r in out) / total) if total else None}


def compare_any(references: list[list[dict]], heard: list[dict]) -> dict:
    """``compare`` against several accents, keeping for each word the accent it matches best."""
    results = [compare(words, heard)["words"] for words in references]
    best = [max(range(len(results)), key=lambda v: results[v][k]["matched"] / max(results[v][k]["total"], 1))
            for k in range(len(results[0]))]
    out = [results[v][k] for k, v in enumerate(best)]
    total = sum(r["total"] for r in out)
    return {"words": out, "accuracy": round(100 * sum(r["matched"] for r in out) / total) if total else None}


def status() -> dict:
    """Which optional pieces are installed, with how to add the missing ones."""
    have = {"allosaurus": PhoneRecognizer.installed(), "espeak": espeak_binary() is not None,
            "parselmouth": importlib.util.find_spec("parselmouth") is not None}
    hints = []
    if not have["allosaurus"]:
        hints.append("pip install allosaurus  (phone recognition)")
    if not have["espeak"]:
        hints.append("install espeak-ng, e.g. brew install espeak-ng or apt install espeak-ng  (reference pronunciations)")
    if not have["parselmouth"]:
        hints.append("optional: pip install praat-parselmouth  (more accurate pitch for intonation)")
    return {"installed": have, "phonemes": have["allosaurus"] and have["espeak"], "install": hints}

