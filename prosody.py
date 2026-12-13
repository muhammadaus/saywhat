"""Stress and intonation from the recording itself: pitch, loudness and timing.

Pitch comes from Praat (via the optional ``praat-parselmouth`` package) when it is installed, and
otherwise from a small autocorrelation tracker in numpy, which faster-whisper already brings in.
Everything works on 16 kHz mono float samples.
"""

from __future__ import annotations

import importlib.util
import math
import wave
from typing import Optional

SR = 16000
HOP = 0.01
WH_WORDS = frozenset({"what", "where", "when", "why", "who", "whom", "whose", "which", "how"})
MONOTONE_ST = 3.0       # a pitch range (10th-90th percentile) narrower than this sounds flat
CONTOUR_ST = 1.5        # semitones of change over the last stretch that count as a rise or fall
STRESS_MARGIN = 0.8     # how much more prominent the wrong syllable must be before we say so
FAST_SPS, SLOW_SPS = 6.0, 2.5  # syllables per second


def load_audio(path: str):
    """``path`` decoded to 16 kHz mono float32 samples (any format FFmpeg/PyAV can read)."""
    import numpy as np
    try:
        from faster_whisper import decode_audio
        return np.asarray(decode_audio(path, sampling_rate=SR), dtype=np.float32)
    except Exception as exc:
        if not path.lower().endswith(".wav"):
            raise
        first = exc
    try:
        return _read_wav(path)
    except Exception:
        raise first from None


def _read_wav(path: str):
    """PCM WAV without faster-whisper (tests, standalone use)."""
    import numpy as np
    with wave.open(path, "rb") as w:
        width, rate, chans = w.getsampwidth(), w.getframerate(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    x = (x - 128) / 128 if width == 1 else x / float(2 ** (8 * width - 1))
    x = x.reshape(-1, chans).mean(axis=1)
    if rate != SR:
        x = np.interp(np.arange(0, len(x), rate / SR), np.arange(len(x)), x).astype(np.float32)
    return x


def write_wav(samples, path: str) -> None:
    import numpy as np
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _numpy_pitch(x, floor=70.0, ceiling=450.0):
    """Frame-wise f0 by normalized autocorrelation; 0 where unvoiced."""
    import numpy as np
    win, hop = int(0.04 * SR), int(HOP * SR)
    n = max(0, 1 + (len(x) - win) // hop)
    f0 = np.zeros(n)
    if n == 0:
        return f0
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop][:n]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    gate = max(rms.max() * 0.1, 1e-4)
    lo, hi = int(SR / ceiling), int(SR / floor)
    window = np.hanning(win)
    for i in np.nonzero(rms > gate)[0]:
        f = (frames[i] - frames[i].mean()) * window
        spec = np.fft.rfft(f, 2 * win)
        ac = np.fft.irfft(spec * np.conj(spec))[:win]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.45:
            f0[i] = SR / lag
    return f0


def track(x, *, praat: bool = True) -> dict:
    """Pitch (Hz, 0 = unvoiced) and loudness (dB) every 10 ms, with the pitch engine used.
    Praat is used when ``praat`` is set and praat-parselmouth is installed."""
    import numpy as np
    engine = "numpy"
    f0 = None
    if praat and importlib.util.find_spec("parselmouth") is not None:
        try:
            import parselmouth
            pitch = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR).to_pitch(
                time_step=HOP, pitch_floor=70, pitch_ceiling=450)
            freq = pitch.selected_array["frequency"]
            times = pitch.xs()
            grid = np.arange(0, len(x) / SR, HOP)
            f0 = np.zeros(len(grid))
            idx = np.clip(np.round((times - 0.02) / HOP).astype(int), 0, len(grid) - 1)
            f0[idx] = freq
            engine = "praat"
        except Exception:
            f0 = None
    if f0 is None:
        f0 = _numpy_pitch(x)
    hop = int(HOP * SR)
    n = len(f0)
    pad = np.pad(x, (0, max(0, (n + 4) * hop - len(x))))
    rms = np.array([np.sqrt(np.mean(pad[i * hop:i * hop + 4 * hop] ** 2)) for i in range(n)])
    db = 20 * np.log10(np.maximum(rms, 1e-5))
    return {"f0": f0, "db": db, "engine": engine}


def _semitones(hz, ref):
    import numpy as np
    return 12 * np.log2(np.maximum(hz, 1e-6) / ref)


def _window(tr: dict, start: float, end: float):
    a, b = int(start / HOP), max(int(start / HOP) + 1, int(math.ceil(end / HOP)))
    return tr["f0"][a:b], tr["db"][a:b]


def _z(values: list[float]) -> list[float]:
    m = sum(values) / len(values)
    sd = (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5
    return [0.0 if sd < 1e-9 else (v - m) / sd for v in values]


def word_stress(tr: dict, word: dict) -> Optional[dict]:
    """Compare the syllable that sounded strongest with the one the dictionary stresses.
    ``word`` is a phone-comparison record (``phonemes.compare``) plus the expected ``stress`` and
    ``syllables``. Needs every syllable's vowel to have been heard; returns None otherwise."""
    import numpy as np
    vowels = word.get("vowels") or []
    if word.get("syllables", 0) < 2 or word.get("stress") is None or len(vowels) != word["syllables"] \
            or any(v is None for v in vowels):
        return None
    loud, pitch, length = [], [], []
    ref = float(np.median(tr["f0"][tr["f0"] > 0])) if np.any(tr["f0"] > 0) else 0.0
    for v in vowels:
        f0, db = _window(tr, v["s"], max(v["e"], v["s"] + 0.05))
        if not len(db):
            return None
        loud.append(float(np.max(db)))
        voiced = f0[f0 > 0]
        pitch.append(float(np.max(_semitones(voiced, ref))) if len(voiced) and ref else 0.0)
        length.append(v["e"] - v["s"])
    prominence = [a + b + c for a, b, c in zip(_z(loud), _z(pitch), _z(length))]
    heard = int(np.argmax(prominence))
    want = word["stress"]
    off = heard != want and prominence[heard] - prominence[want] >= STRESS_MARGIN
    return {"word": word["word"], "expected_syllable": want + 1, "strongest_syllable": heard + 1,
            "syllables": word["syllables"], "ok": not off}


def expected_ending(text: str) -> str:
    """The final pitch movement a listener expects: questions without a question word rise;
    statements, commands and question-word questions fall."""
    stripped = (text or "").strip()
    first = stripped.split()[0].lower().strip(",.!?\"'") if stripped.split() else ""
    return "rise" if stripped.endswith("?") and first not in WH_WORDS else "fall"


def intonation(tr: dict, text: str, *, speech: tuple[float, float] | None = None,
               syllables: int = 0) -> Optional[dict]:
    """Utterance-level melody and pace: pitch range, final rise/fall against what the sentence
    calls for, and syllables per second. ``speech`` is the (start, end) of the spoken words."""
    import numpy as np
    f0 = tr["f0"]
    voiced_idx = np.nonzero(f0 > 0)[0]
    if len(voiced_idx) < 20:
        return None
    ref = float(np.median(f0[voiced_idx]))
    st = _semitones(f0[voiced_idx], ref)
    spread = float(np.percentile(st, 90) - np.percentile(st, 10))
    # The last half second of voicing carries the final rise or fall.
    end_t = voiced_idx[-1] * HOP
    tail = voiced_idx[voiced_idx * HOP >= end_t - 0.5]
    change = 0.0
    if len(tail) >= 5:
        slope = np.polyfit(tail * HOP, _semitones(f0[tail], ref), 1)[0]
        change = float(slope * (tail[-1] - tail[0]) * HOP)
    ending = "rise" if change >= CONTOUR_ST else "fall" if change <= -CONTOUR_ST else "level"
    want = expected_ending(text)
    out = {"pitch_range_semitones": round(spread, 1), "monotone": spread < MONOTONE_ST,
           "ending": ending, "expected_ending": want, "ending_ok": ending == want or
           (want == "fall" and ending == "level" and spread >= MONOTONE_ST),
           "pitch_engine": tr["engine"]}
    if speech and syllables:
        dur = max(speech[1] - speech[0], 0.1)
        rate = syllables / dur
        out["syllables_per_second"] = round(rate, 1)
        out["pace"] = "fast" if rate > FAST_SPS else "slow" if rate < SLOW_SPS else "ok"
    return out
