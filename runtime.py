"""State shared by saywhat's provider, hooks and tools within one Hermes process."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable

from .align import normalize
from .calibration import Calibrator
from .coaching import PromptLog, review_prompt
from .context import SentenceModel
from .dictionary import PersonalDictionary
from .pronunciation import PronunciationAnalyzer
from .review import WordReview

# Requests to review the preceding prompt. They are not new material to score, and recording
# them would replace the review the user is asking about.
_COACH_REQUESTS = frozenset({
    "how could i have phrased that better",
    "how can i phrase that better",
    "how could i phrase that better",
    "how should i have phrased that",
    "review my last prompt",
    "coach my last prompt",
    "rewrite my last prompt",
    "give me feedback on my last prompt",
})

DEFAULTS: dict[str, Any] = {
    "whisper_model": "base",
    "language": "",
    "device": "auto",
    "threshold": 0.6,
    "auto_correct_after": 3,
    "auto_correct_confidence": 0.9,
    "ask_unfamiliar_below": 0.45,
    "ask_back": "context",
    "max_candidates": 4,
    "match_window_seconds": 300,
    "coach_prompts": "all",
    "pronunciation_analysis": "all",
    "daily_queue_path": "",
    "reference_accent": "en-us",
}


class Runtime:
    source = "hermes"  # where recordings come from, for the word review

    def __init__(self, store, get_setting: Callable[[str, Any], Any], coaching_store=None, daily_queue=None):
        self.store = store
        self._get_setting = get_setting
        self.dictionary = PersonalDictionary(store)
        self.calibrator = Calibrator(store)
        # Recognition learning is profile-local; prompting habits are intentionally shared
        # across the user's profiles when a shared coaching store is supplied.
        self.coaching_store = coaching_store or store
        self.prompts = PromptLog(self.coaching_store)
        self.words = WordReview(self.coaching_store)
        self.pronunciation = PronunciationAnalyzer()  # loads nothing until a recording is analyzed
        self.sentences = SentenceModel()  # also loads on first use
        self._daily_queue = daily_queue
        self._recent: deque[dict] = deque(maxlen=8)
        self._lock = threading.Lock()

    def setting(self, key: str) -> Any:
        default = DEFAULTS[key]
        value = self._get_setting(key, default)
        try:
            return type(default)(value) if value is not None else default
        except (TypeError, ValueError):
            return default

    def asks_by_context(self) -> bool:
        return str(self.setting("ask_back")).strip().lower() != "always"

    # -- utterances ----------------------------------------------------------
    def remember(self, utterance: dict) -> None:
        with self._lock:
            self._recent.append(utterance)
        self.store.set("last_utterance", utterance)

    def last_utterance(self) -> dict | None:
        with self._lock:
            if self._recent:
                return self._recent[-1]
        return self.store.get("last_utterance", None)

    def match(self, message: str) -> dict | None:
        """The fresh, unresolved utterance this user message was dictated from."""
        msg = normalize(message)
        if not msg:
            return None
        horizon = time.time() - self.setting("match_window_seconds")
        with self._lock:
            candidates = list(reversed(self._recent))
        for utt in candidates:
            text = normalize(utt["text"])
            if utt["ts"] >= horizon and not utt.get("consumed") and text and text in msg:
                return utt
        return None

    def mark(self, utterance: dict, **fields) -> None:
        with self._lock:
            utterance.update(fields)
        if (self.store.get("last_utterance", None) or {}).get("id") == utterance["id"]:
            self.store.set("last_utterance", utterance)

    def awaiting_repeat(self) -> dict | None:
        """The utterance whose unclear word the user chose to say again, if still fresh."""
        horizon = time.time() - self.setting("match_window_seconds")
        with self._lock:
            for utt in reversed(self._recent):
                if utt.get("awaiting_repeat") and not utt.get("resolved") and utt["ts"] >= horizon:
                    return utt
        return None

    def pending_clarification(self) -> dict | None:
        """The most recent utterance the agent was asked to clarify and has not resolved."""
        with self._lock:
            for utt in reversed(self._recent):
                if utt.get("consumed") and not utt.get("resolved") and utt.get("spans"):
                    return utt
        return None

    # -- pronunciation -----------------------------------------------------------
    def pronunciation_mode(self) -> str:
        mode = str(self.setting("pronunciation_analysis")).lower()
        return mode if mode in ("practice", "all", "daily", "off") else "all"

    def daily_queue(self):
        if self._daily_queue is not None:
            return self._daily_queue
        from .daily import DailyQueue
        from pathlib import Path
        path = self.setting("daily_queue_path")
        if path and Path(path).expanduser().is_absolute():
            return DailyQueue(path)
        return None

    def record_pronunciation(self, utterance: dict, result: dict) -> None:
        """Attach a finished background analysis to its utterance, for "how did that sound?". Findings about one
        recording are too unreliable to count as habits; those come from the recap."""
        self.mark(utterance, pronunciation=result)

    def collect_for_recap(self, path: str, note: dict) -> None:
        """Add a dictation to the pronunciation recap in the background, so the turn never waits. The audio is
        read now, because the file may be gone once transcription returns."""
        from . import recap
        try:
            problem = recap.missing()
            if problem:
                recap.note_status(self.coaching_store, problem=problem)
                return
            from .prosody import load_audio
            samples = load_audio(path)
        except Exception as exc:
            recap.note_status(self.coaching_store, problem=f"A recording could not be read ({type(exc).__name__}).")
            return
        threading.Thread(target=recap.collect, args=(self.coaching_store, self.pronunciation, samples, note,
                                                     self.sentences.voucher()),
                         name="saywhat-recap", daemon=True).start()

    # -- practice ------------------------------------------------------------
    def practice_target(self) -> str | None:
        return self.store.get("practice_target", None)

    def set_practice_target(self, text: str | None) -> None:
        self.store.set("practice_target", text)

    # -- prompt coaching -------------------------------------------------------
    def coach(self, text: str, *, utterance: dict | None = None) -> None:
        """Review a sent prompt for later coaching. Never raises and never changes the turn."""
        mode = str(self.setting("coach_prompts")).lower()
        if mode == "off" or (utterance is None and mode != "all"):
            return
        try:
            if normalize(text) in _COACH_REQUESTS:
                return  # keep the preceding review available to the coaching tool
            review = review_prompt(text, utterance["words"] if utterance else None)
            if review is None:
                return
            if utterance is None and (self.prompts.last() or {}).get("text") == text:
                return  # the same typed message seen again on a retry
            self.prompts.record(review, text, "voice" if utterance else "typed",
                                utterance["id"] if utterance else None)
        except Exception:
            pass
