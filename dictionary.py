"""Personal dictionary: the user's vocabulary and their recurring mishearings.

Persisted through any ``get(key, default)`` / ``set(key, value)`` store; inside
Hermes that is the plugin's profile-scoped ``ctx.state``.
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

from .align import norm, normalize

_KEY = "dictionary"
HALF_LIFE_DAYS = 90  # a term unused for this long counts half as much when choosing recognizer hints
HINT_TERMS = 40      # more than this and the recognizer starts dropping words
HINT_CHARS = 600     # keeps the hint inside faster-whisper's 223-token hotword limit
_DAY = 86400
_LEXICON = Path(__file__).with_name("lexicon.txt")


@lru_cache(maxsize=1)
def seed_lexicon() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """(term, aliases) pairs from the bundled lexicon."""
    entries = []
    for line in _LEXICON.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        term, *aliases = [part.strip() for part in line.split("|")]
        entries.append((term, tuple(a for a in aliases if a)))
    return tuple(entries)


def hint_terms(personal: list[str]) -> list[str]:
    """The terms that fit in the hint, in the order they appear there."""
    room, picked = HINT_CHARS, []
    for term in personal[:HINT_TERMS]:
        room -= len(term) + 2
        if room < 0:
            break
        picked.append(term)
    return picked[::-1]


def recognizer_hint(personal: list[str]) -> str | None:
    """The vocabulary sentence that biases recognition toward the user's own terms (strongest first
    in, last out: Whisper weighs the end most). It is written as a sentence because a bare word list
    makes Whisper imitate a list: lower-case text, dropped articles."""
    terms = hint_terms(personal)
    return f"Vocabulary: {', '.join(terms)}." if terms else None


class PersonalDictionary:
    def __init__(self, store):
        self._store = store

    def _load(self) -> dict:
        data = self._store.get(_KEY, None) or {}
        data.setdefault("terms", {})
        data.setdefault("corrections", {})
        data.setdefault("rejected", {})
        return data

    def _save(self, data: dict) -> None:
        self._store.set(_KEY, data)

    # -- terms -------------------------------------------------------------
    def terms(self) -> dict[str, dict]:
        return self._load()["terms"]

    def add_term(self, term: str, source: str = "manual") -> bool:
        term = term.strip()
        if not norm(term):
            return False
        data = self._load()
        entry = data["terms"].setdefault(term, {"count": 0, "source": source, "added": int(time.time())})
        entry["count"] += 1
        entry["last"] = int(time.time())
        self._save(data)
        return entry["count"] == 1

    def add_terms(self, terms: list[str]) -> list[str]:
        """Add several terms at once; returns the ones that were new."""
        return [t for t in dict.fromkeys(t.strip() for t in terms) if t and self.add_term(t, source="setup")]

    def needs_setup(self) -> bool:
        """The user has not put anything in the dictionary themselves yet."""
        return not any(e.get("source") in ("setup", "manual") for e in self.terms().values())

    def confirm_term(self, term: str) -> None:
        """The user confirmed a word saywhat was unsure of exactly as heard: keep it as their term,
        so it biases recognition and is not questioned again while it stays in use."""
        term = term.strip()
        if not norm(term):
            return
        data = self._load()
        key = next((t for t in data["terms"] if norm(t) == norm(term)), term)
        entry = data["terms"].setdefault(key, {"count": 0, "source": "confirmed", "added": int(time.time())})
        entry["count"] += 1
        entry["last"] = int(time.time())
        self._save(data)

    def touch(self, heard_text: str) -> int:
        """Reinforce personal terms heard in a dictation, so terms in active use stay ranked high
        and ones the user stopped saying fade from the recognizer prompt (they are never deleted)."""
        heard = f" {normalize(heard_text)} "
        if not heard.strip():
            return 0
        data = self._load()
        now, touched = int(time.time()), 0
        for term, entry in data["terms"].items():
            key = normalize(term)
            if key and f" {key} " in heard:
                entry["seen"] = entry.get("seen", 0) + 1
                entry["last"] = now
                touched += 1
        if touched:
            self._save(data)
        return touched

    @staticmethod
    def strength(entry: dict, now: float | None = None) -> float:
        """How strongly a term should bias recognition: uses (confirmations count double), decayed
        by time since it was last used or confirmed."""
        now = time.time() if now is None else now
        last = entry.get("last", entry.get("added", now))
        age_days = max(now - last, 0) / _DAY
        return (2 * entry.get("count", 0) + entry.get("seen", 0)) * 0.5 ** (age_days / HALF_LIFE_DAYS)

    def remove_term(self, term: str) -> bool:
        data = self._load()
        key = next((t for t in data["terms"] if norm(t) == norm(term)), None)
        removed = data["terms"].pop(key, None) is not None if key else False
        for heard in list(data["corrections"]):
            data["corrections"][heard].pop(term, None)
            if not data["corrections"][heard]:
                del data["corrections"][heard]
        for heard in list(data["rejected"]):
            data["rejected"][heard] = [t for t in data["rejected"][heard] if norm(t) != norm(term)]
            if not data["rejected"][heard]:
                del data["rejected"][heard]
        self._save(data)
        return removed

    # -- corrections -------------------------------------------------------
    def record_correction(self, heard: str, chosen: str, weight: int = 1) -> None:
        """The recognizer produced ``heard`` where the user meant ``chosen``."""
        key = normalize(heard)
        if not key or not chosen.strip() or key == normalize(chosen):
            return
        data = self._load()
        counts = data["corrections"].setdefault(key, {})
        counts[chosen.strip()] = counts.get(chosen.strip(), 0) + weight
        entry = data["terms"].setdefault(chosen.strip(), {"count": 0, "source": "learned", "added": int(time.time())})
        entry["count"] += weight
        entry["last"] = int(time.time())
        rejected = data["rejected"].get(key, [])
        if chosen.strip() in rejected:  # the user now says this pair is right after all
            rejected.remove(chosen.strip())
            if not rejected:
                del data["rejected"][key]
        self._save(data)

    def suggest_correction(self, heard: str, chosen: str) -> None:
        """A model-made suggestion: worth one confirmation however often it is repeated, so it
        is offered first but only goes automatic after the user picks it themselves."""
        key = normalize(heard)
        if not key or not chosen.strip() or key == normalize(chosen):
            return
        data = self._load()
        counts = data["corrections"].setdefault(key, {})
        counts[chosen.strip()] = max(counts.get(chosen.strip(), 0), 1)
        data["terms"].setdefault(chosen.strip(), {"count": 1, "source": "suggested", "added": int(time.time())})
        self._save(data)

    def reject(self, heard: str, term: str) -> None:
        """``heard`` was right where saywhat thought ``term`` was meant (the user kept the words as
        heard, or undid an automatic correction). The pair is still offered as a choice but is never
        applied without asking again."""
        key = normalize(heard)
        if not key or not term.strip() or key == normalize(term):
            return
        data = self._load()
        pairs = data["rejected"].setdefault(key, [])
        if term.strip() not in pairs:
            pairs.append(term.strip())
        self._save(data)

    def rejected(self) -> dict[str, list[str]]:
        return self._load()["rejected"]

    def corrections(self) -> dict[str, dict[str, int]]:
        return self._load()["corrections"]

    def auto_corrections(self, min_count: int) -> dict[str, str]:
        """heard -> chosen for mishearings confirmed ``min_count`` times with a clear winner."""
        out = {}
        for heard, counts in self.corrections().items():
            chosen, best = max(counts.items(), key=lambda kv: kv[1])
            if best >= min_count and best * 3 >= sum(counts.values()) * 2:
                out[heard] = chosen
        return out

    # -- recognizer biasing -------------------------------------------------
    def vocabulary(self, include_seed: bool = True) -> list[tuple[str, tuple[str, ...]]]:
        """Personal terms first, then the seed lexicon, as (term, aliases)."""
        now = time.time()
        personal = sorted(self.terms().items(), key=lambda kv: -self.strength(kv[1], now))
        seen, out = set(), []
        for term, _ in personal:
            out.append((term, ()))
            seen.add(norm(term))
        if include_seed:
            out.extend(e for e in seed_lexicon() if norm(e[0]) not in seen)
        return out

    def prompt_terms(self, limit: int = 40) -> list[str]:
        """Strongest personal terms (most used, recently), for the Whisper prompt / hotwords."""
        now = time.time()
        ranked = sorted(self.terms().items(), key=lambda kv: -self.strength(kv[1], now))
        return [term for term, _ in ranked[:limit]]
