"""The words saywhat was unsure of, kept with the words around them, to look back on later.

Every doubtful word is logged when it is heard. It stays *unconfirmed* until the user says what they
meant, whether saywhat asked, settled it from the sentence, or fixed it on its own. Only the user's
word turns an entry into "misread" or "right", and only that teaches the dictionary.
"""

from __future__ import annotations

import threading
import time
from contextlib import nullcontext

from .align import normalize
from .confidence import span_in_context
from .practice import tip

_KEY = "misheard_words"
_SHOWN_KEY = "misheard_shown"
MAX_ENTRIES = 300
KEEP_DAYS = 30
SHOW_DAYS = 7
MAX_LISTED = 10
AROUND = 5  # words kept on each side
_DAY = 86400


class WordReview:
    def __init__(self, store):
        self._store = store
        self._lock = threading.RLock()

    def _transaction(self):
        return getattr(self._store, "transaction", nullcontext)()

    def entries(self, days: float = KEEP_DAYS) -> list[dict]:
        since = time.time() - days * _DAY
        return [e for e in self._store.get(_KEY, None) or [] if e["ts"] >= since]

    def _update(self, change) -> None:
        with self._lock, self._transaction():
            self._store.set(_KEY, change(self.entries())[-MAX_ENTRIES:])

    def log(self, utt: dict, source: str) -> None:
        """Keep the doubtful words of a new recording."""
        if utt.get("garbled"):
            return  # the whole message is said again
        new = []

        def add(sp, how, status="unconfirmed", meant=None, maybe=None):
            new.append({"id": f'{utt["id"]}:{sp["i"]}', "ts": int(utt["ts"]), "source": source, "heard": sp["heard"],
                        "p": sp["p"], "how": how, "status": status, "meant": meant, "maybe": maybe,
                        "context": span_in_context(utt, sp, AROUND)})

        for how, spans in (("asked", utt["spans"]), ("settled", utt.get("settled") or [])):
            for sp in spans:
                add(sp, how, maybe=next((c["text"] for c in sp["candidates"] if "heard" not in c["sources"]), None))
        for fix, (i, word) in zip(utt["auto"], ((i, w) for i, w in enumerate(utt["fixed"]) if w.get("auto"))):
            known = not fix.get("inferred")  # the user taught this one; an inferred fix is still a guess
            sp = {"i": i, "j": i + 1, "heard": word["auto"].strip(" ,.!?;:"), "p": min(
                (w["p"] for w in utt["words"] if word["s"] <= w["s"] and w["e"] <= word["e"]), default=0.0)}
            add(sp, "fixed", "misread" if known else "unconfirmed", word["w"].strip(" ,.!?;:") if known else None,
                None if known else word["w"].strip(" ,.!?;:"))
        if new:
            self._update(lambda old: old + sorted(new, key=lambda e: int(e["id"].split(":")[1])))

    def confirm(self, utt_id: str, meant: dict[str, str]) -> None:
        """The user said what they meant. ``meant`` maps the normalized words as heard to their answer."""
        def change(entries):
            for e in entries:
                key = normalize(e["heard"])
                if e["id"].split(":")[0] == utt_id and key in meant:
                    self._settle(e, meant[key])
            return entries
        if meant:
            self._update(change)

    @staticmethod
    def _settle(entry: dict, meant: str) -> None:
        right = normalize(meant) == normalize(entry["heard"])
        entry.update(status="right" if right else "misread", meant=meant.strip())

    def forget(self, utt_id: str) -> None:
        """A recording that only repeated one word of an earlier message."""
        self._update(lambda entries: [e for e in entries if e["id"].split(":")[0] != utt_id])

    def clear(self) -> None:
        with self._lock, self._transaction():
            self._store.set(_KEY, [])
            self._store.set(_SHOWN_KEY, [])

    # -- looking back ------------------------------------------------------------
    def misread(self, days: float) -> list[dict]:
        """Confirmed misreadings, most frequent first, each with its latest sentence and a tip."""
        groups: dict[tuple[str, str], list[dict]] = {}
        for e in self.entries(days):
            if e["status"] == "misread":
                groups.setdefault((normalize(e["heard"]), normalize(e["meant"])), []).append(e)
        return [{"heard": es[-1]["heard"], "meant": es[-1]["meant"], "times": len(es), "context": es[-1]["context"],
                 "tip": tip(es[-1]["meant"], es[-1]["heard"], es[-1]["p"])}
                for es in sorted(groups.values(), key=lambda es: (-len(es), -es[-1]["ts"]))]

    def unconfirmed(self, days: float) -> list[dict]:
        return [e for e in reversed(self.entries(days)) if e["status"] == "unconfirmed"]

    def unclear(self, days: float) -> list[str]:
        """Words the user confirmed were heard right although they sounded doubtful."""
        return list(dict.fromkeys(e["heard"] for e in reversed(self.entries(days)) if e["status"] == "right"))

    def summary(self, days: float = SHOW_DAYS) -> dict:
        """For the agent, which can discuss these but not confirm them."""
        return {"days": days, "misread": self.misread(days)[:MAX_LISTED],
                "unconfirmed": [{k: e[k] for k in ("heard", "maybe", "context", "how")}
                                for e in self.unconfirmed(days)[:MAX_LISTED]],
                "unconfirmed_total": len(self.unconfirmed(days)),
                "heard_right_but_unclear": self.unclear(days)[:MAX_LISTED]}

    def text(self, days: float = SHOW_DAYS) -> str:
        """The review the user reads. The numbers stay valid until it is shown again."""
        misread, open_, unclear = self.misread(days), self.unconfirmed(days), self.unclear(days)
        if not (misread or open_ or unclear):
            return f"No doubtful words in the last {days} days."
        lines = [f"Words to look back on, last {days} days"]
        if misread:
            lines += ["", "Misread (you told saywhat what you meant):"]
            for g in misread[:MAX_LISTED]:
                times = f' ({g["times"]} times)' if g["times"] > 1 else ""
                lines += [f'  "{g["heard"]}" -> "{g["meant"]}"{times}  in: {g["context"]}', f'      {g["tip"]}']
        if open_:
            lines += ["", "Not confirmed (saywhat was unsure, and you haven't said whether it got these right):"]
            for n, e in enumerate(open_[:MAX_LISTED], 1):
                guess = (f' (changed to "{e["maybe"]}")' if e["how"] == "fixed" else
                         f' (or "{e["maybe"]}"?)' if e["maybe"] else "")
                lines.append(f'  {n}. "{e["heard"]}"{guess}  in: {e["context"]}')
            if len(open_) > MAX_LISTED:
                lines.append(f"  ... and {len(open_) - MAX_LISTED} more once these are done")
            lines.append("  Wrong? /saywhat review 1 = <what you said>     Right as heard? /saywhat review 1 ok")
        if unclear:
            lines += ["", "Heard right, but they sounded unclear: " + ", ".join(unclear[:MAX_LISTED])]
        self._store.set(_SHOWN_KEY, [e["id"] for e in open_[:MAX_LISTED]])
        return "\n".join(lines)

    def answer(self, number: int, meant: str | None) -> dict | None:
        """Settle entry ``number`` of the list last shown; ``meant`` None keeps the words as heard."""
        shown = self._store.get(_SHOWN_KEY, None) or []
        found = []

        def change(entries):
            for e in entries:
                if 0 < number <= len(shown) and e["id"] == shown[number - 1]:
                    self._settle(e, meant or e["heard"])
                    found.append(dict(e))
            return entries
        self._update(change)
        return found[0] if found else None


def format_daily(store, now: float) -> str:
    """For the scheduled report, which may be sent to a chat: confirmed words only, never their sentences."""
    entries = [e for e in store.get(_KEY, None) or [] if now - _DAY < e["ts"] <= now]
    counts: dict[str, int] = {}
    for e in entries:
        if e["status"] == "misread":
            pair = f'"{e["heard"]}" -> "{e["meant"]}"'
            counts[pair] = counts.get(pair, 0) + 1
    waiting = sum(e["status"] == "unconfirmed" for e in entries)
    lines = [f"- {pair}" + (f" ({n} times)" if n > 1 else "") for pair, n in
             sorted(counts.items(), key=lambda kv: -kv[1])[:MAX_LISTED]]
    if waiting:
        lines.append(f"{waiting} more not confirmed. See them in their sentences with /saywhat review.")
    return "Misread words (last 24 hours)\n" + "\n".join(lines) if lines else ""
