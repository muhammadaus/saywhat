"""Pronunciation analysis of one recording: phones (Allosaurus vs eSpeak), stress and intonation.

Runs on CPU, never on the network (the Allosaurus model downloads once on first use, like the
faster-whisper model). Every part is optional and degrades on its own: without Allosaurus or
eSpeak there are no phone or stress findings, but intonation and pace still come from numpy.
"""

from __future__ import annotations

import os
import tempfile
import threading
from typing import Optional

from . import phonemes, prosody

MAX_SECONDS = 60  # longer recordings are dictation, not practice: skip the phone pass


def _clean(value):
    """JSON-safe copy (numpy scalars become floats)."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return value.item()
    return value


class PronunciationAnalyzer:
    def __init__(self, phones: phonemes.PhoneRecognizer | None = None):
        self.phones = phones or phonemes.PhoneRecognizer()

    def status(self) -> dict:
        return phonemes.status()

    def analyze(self, samples, text: str, words: list[dict], *, language: str = "",
                accent: str = "en-us") -> dict:
        """Analyze ``samples`` (16 kHz mono float) as an attempt at saying ``text``. ``words`` are
        the recognizer's timed words, used for pace. Never raises; failures land in ``errors``."""
        st = phonemes.status()
        out: dict = {"text": text, "available": st["installed"], "errors": []}
        if not st["phonemes"]:
            out["install"] = st["install"]
        tr = None
        try:
            tr = prosody.track(samples)
        except Exception as exc:
            out["errors"].append(f"pitch: {exc}")
        references: list[list[dict]] = []
        if st["installed"]["espeak"]:
            try:
                references = [phonemes.expected_phones(text, v) for v in phonemes.espeak_voices(language, accent)]
            except Exception as exc:
                out["errors"].append(f"espeak: {exc}")
        expected = references[0] if references else []
        if st["phonemes"] and expected and len(samples) <= MAX_SECONDS * prosody.SR:
            try:
                heard = self._recognize(samples, phonemes.allosaurus_lang(language))
                result = phonemes.compare_any(references, heard)
                out["phoneme_accuracy"] = result["accuracy"]
                out["words"] = [{k: v for k, v in r.items() if k != "vowels"} for r in result["words"]]
                if tr is not None:
                    stress = []
                    for exps, rec in zip(zip(*references), result["words"]):
                        verdicts = [prosody.word_stress(tr, {**rec, "stress": exp["stress"],
                                                             "syllables": exp["syllables"]}) for exp in exps]
                        verdicts = [v for v in verdicts if v]
                        if verdicts:  # stressed as in any accepted accent is stressed right
                            stress.append(next((v for v in verdicts if v["ok"]), verdicts[0]))
                    out["stress"] = stress
            except Exception as exc:
                out["errors"].append(f"allosaurus: {exc}")
        if tr is not None:
            timed = [w for w in words if w.get("e", 0) > w.get("s", 0)]
            speech = (timed[0]["s"], timed[-1]["e"]) if timed else None
            syllables = sum(w["syllables"] for w in expected)
            try:
                out["intonation"] = prosody.intonation(tr, text, speech=speech, syllables=syllables)
            except Exception as exc:
                out["errors"].append(f"intonation: {exc}")
        if not out["errors"]:
            out.pop("errors")
        return _clean(out)

    def posteriors(self, samples):
        """What Allosaurus heard in English speech, moment by moment (``phonemes.Posteriors``)."""
        return self._with_wav(samples, lambda path: self.phones.posteriors(path, "eng"))

    def _recognize(self, samples, lang: str) -> list[dict]:
        return self._with_wav(samples, lambda path: self.phones.recognize(path, lang))

    @staticmethod
    def _with_wav(samples, use):
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="saywhat-")
        os.close(fd)
        try:
            prosody.write_wav(samples, path)
            return use(path)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def analyze_file(self, path: str, text: str, words: list[dict], **kw) -> dict:
        try:
            samples = prosody.load_audio(path)
        except Exception as exc:
            return {"text": text, "errors": [f"audio: {exc}"]}
        return self.analyze(samples, text, words, **kw)

    def analyze_later(self, path: str, text: str, words: list[dict], done, **kw) -> Optional[threading.Thread]:
        """Decode now (the recording may be deleted once transcription returns), analyze in the
        background, then call ``done(result)``. For dictation, so the turn never waits."""
        try:
            samples = prosody.load_audio(path)
        except Exception:
            return None

        def run():
            try:
                done(self.analyze(samples, text, words, **kw))
            except Exception:
                pass

        t = threading.Thread(target=run, name="saywhat-pronunciation", daemon=True)
        t.start()
        return t


def feedback(result: dict | None, *, limit: int = 3) -> list[str]:
    """The few findings worth saying out loud, most useful first, in plain words."""
    if not result:
        return []
    lines = []
    for w in result.get("words") or []:
        for issue in [i for i in w["issues"] if i.get("confidence") != "low"][:1]:
            if issue["kind"] == "dropped":
                lines.append(f"'{w['word']}': the {issue['say']} sound was missing; {issue['tip']}.")
            else:
                lines.append(f"'{w['word']}': {issue['say']} came out closer to "
                             f"{phonemes.label(issue['heard'])}; {issue['tip']}.")
    for s in result.get("stress") or []:
        if not s["ok"]:
            lines.append(f"'{s['word']}': stress syllable {s['expected_syllable']} of {s['syllables']}, "
                         f"not syllable {s['strongest_syllable']}.")
    into = result.get("intonation") or {}
    if into.get("monotone"):
        lines.append("The melody was quite flat: let your pitch move more on the key words.")
    if into and not into.get("ending_ok"):
        want = "rise" if into["expected_ending"] == "rise" else "fall"
        lines.append(f"Let your voice {want} at the end: this sentence calls for a {want}, "
                     f"and it {'stayed level' if into['ending'] == 'level' else {'rise': 'rose', 'fall': 'fell'}[into['ending']]}.")
    if into.get("pace") == "fast":
        lines.append(f"Pace was fast ({into['syllables_per_second']} syllables/s): slow down slightly.")
    elif into.get("pace") == "slow":
        lines.append(f"Pace was slow ({into['syllables_per_second']} syllables/s): try a smoother flow.")
    return lines[:limit]
