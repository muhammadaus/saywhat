"""How often saywhat's best guess for a misheard word turns out to be what the user meant.

Every time saywhat asks about a word, the user's answer tells it whether its top candidate was
right. Those outcomes are kept in confidence bins. ``calibrated(prior)`` blends the heuristic
prior with what this user's answers showed at that confidence or above (a Beta-style smoothing:
the prior counts as ``PRIOR_WEIGHT`` virtual answers), so a guess is only applied without asking
once it has been right often enough, and saywhat becomes more careful after it is wrong.
"""

from __future__ import annotations

_KEY = "calibration"
BIN = 0.05
PRIOR_WEIGHT = 8   # virtual answers the heuristic prior is worth before real answers outweigh it
REJECT_WEIGHT = 3  # an automatic correction the user said was wrong counts as this many misses


def _bin(score: float) -> str:
    score = min(max(float(score), 0.0), 0.999)
    return f"{int(score / BIN) * BIN:.2f}"


class Calibrator:
    def __init__(self, store):
        self._store = store

    def _load(self) -> dict:
        data = self._store.get(_KEY, None) or {}
        data.setdefault("bins", {})
        data.setdefault("inferred", 0)
        data.setdefault("rejected", 0)
        return data

    def record(self, prior: float, hit: bool, weight: int = 1) -> None:
        """The user answered a question whose best candidate had confidence ``prior``."""
        data = self._load()
        hits, total = data["bins"].get(_bin(prior), [0, 0])
        data["bins"][_bin(prior)] = [hits + (weight if hit else 0), total + weight]
        self._store.set(_KEY, data)

    def record_inferred(self, n: int = 1) -> None:
        data = self._load()
        data["inferred"] += n
        self._store.set(_KEY, data)

    def record_rejected(self, prior: float) -> None:
        """An automatic correction was wrong: strong evidence against that confidence level."""
        self.record(prior, False, weight=REJECT_WEIGHT)
        data = self._load()
        data["rejected"] += 1
        self._store.set(_KEY, data)

    def calibrated(self, prior: float) -> float:
        """Probability the best candidate is right, given this user's answers at ``prior`` or above."""
        floor = _bin(prior)
        hits = total = 0
        for b, (h, n) in self._load()["bins"].items():
            if b >= floor:
                hits, total = hits + h, total + n
        return round((hits + PRIOR_WEIGHT * prior) / (total + PRIOR_WEIGHT), 3)

    def report(self) -> dict:
        data = self._load()
        hits = sum(h for h, _ in data["bins"].values())
        total = sum(n for _, n in data["bins"].values())
        return {"answers": total, "best_guess_right": round(hits / total, 3) if total else None,
                "auto_inferred": data["inferred"], "auto_rejected": data["rejected"]}
