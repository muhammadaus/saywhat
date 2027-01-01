"""How well each sound of a recording fits the word it belongs to, fairly across accents.

Allosaurus alone is a poor judge of one word: on real non-native speech, a sound it "heard differently"
was usually fine. So nothing here calls a single word wrong. Each expected sound gets a *fit* (how
much likelier the recognizer found the best other sound), which is compared with the fit the same sound
gets when people judged it well said (``USUAL``), and only collected until many words agree.

A word may be said the American or the British way; whichever fits better counts.
"""

from __future__ import annotations

import math
from functools import lru_cache

from .align import norm
from .dictionary import seed_lexicon
from .phonemes import Posteriors, expected_phones
from .phonetics import is_acronym

MIN_FIT = -6.0        # the worst fit one sound can have, so one bad moment can't dominate
FITS_MEANT = 3.0      # how much better (log-likelihood) the meant word must fit to clear the speaker
_FLOOR = 1e-4

# sound: (mean, spread) of its fit where human raters found it well said. Measured on 62 non-native speakers
# of speechocean762; on the other 63, 77% of the sounds recap.py would report had been marked by the raters
# too, against 30% of all sounds. Judging single words the same way was right only one time in six.
USUAL: dict[str, tuple[float, float]] = {
    "a": (-0.82, 1.37), "b": (-1.43, 1.91), "d": (-1.08, 1.61), "e": (-0.79, 1.44),
    "f": (-0.6, 1.31), "h": (-0.17, 0.72), "i": (-0.45, 1.08), "j": (-0.36, 1.06),
    "k": (-0.32, 0.99), "l": (-0.8, 1.54), "m": (-0.46, 1.22), "n": (-0.38, 1.03),
    "o": (-0.86, 1.5), "p": (-0.76, 1.62), "s": (-0.36, 0.96), "t": (-0.64, 1.37),
    "u": (-0.54, 1.07), "v": (-1.37, 2.07), "w": (-0.34, 1.0), "z": (-0.94, 1.61),
    "æ": (-0.49, 1.13), "ð": (-0.89, 1.5), "ŋ": (-1.22, 1.79), "ɑ": (-0.65, 1.13),
    "ɔ": (-0.86, 1.45), "ə": (-1.57, 1.9), "ɛ": (-1.05, 1.57), "ɡ": (-2.39, 2.11),
    "ɪ": (-1.55, 1.83), "ɹ": (-0.41, 1.08), "ʃ": (-1.65, 2.16), "ʊ": (-2.34, 2.14),
    "ʌ": (-1.35, 1.84), "θ": (-2.26, 2.25),
}


def force_align(post: Posteriors, seq: list[str]) -> list[int | None]:
    """The frame where each phone of ``seq`` is most likely said, in order (CTC alignment)."""
    import numpy as np
    frames, n = len(post.blank), len(seq)
    if not n or frames < 2:
        return [None] * n
    column = {p: i for i, p in enumerate(post.phones)}
    phone = np.log(np.stack([post.probs[:, column[p]] if p in column else np.zeros(frames) for p in seq], 1) + 1e-5)
    states = 2 * n + 1  # blank, phone, blank, phone, ..., blank
    emit = np.empty((frames, states))
    emit[:, 0::2], emit[:, 1::2] = np.log(post.blank + 1e-8)[:, None], phone
    jump = np.zeros(states, bool)  # from one phone straight to the next, unless they are the same
    jump[3::2] = [seq[k] != seq[k - 1] for k in range(1, n)]
    score = np.full(states, -np.inf)
    score[:2] = emit[0, :2]
    back = np.zeros((frames, states), np.int8)
    for t in range(1, frames):
        options = np.stack([score, np.r_[-np.inf, score[:-1]], np.where(jump, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)])
        back[t] = options.argmax(0)
        score = options.max(0) + emit[t]
    state = states - 1 if score[-1] > score[-2] else states - 2
    if not np.isfinite(score[state]):
        return [None] * n
    path = np.empty(frames, int)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= back[t][state]
    at: list[int | None] = []
    for k in range(n):
        mine = np.nonzero(path == 2 * k + 1)[0]
        at.append(int(mine[phone[mine, k].argmax()]) if len(mine) else None)
    return at


def fits(post: Posteriors, seq: list[str]) -> list[tuple[float, str] | None]:
    """For each phone of ``seq``: its fit (0 is the best sound in its place, lower is worse) and the
    sound that fitted best there."""
    import numpy as np
    column = {p: i for i, p in enumerate(post.phones)}
    at, out = force_align(post, seq), []
    for k, here in enumerate(at):
        if here is None or seq[k] not in column:
            out.append(None)
            continue
        before = at[k - 1] if k and at[k - 1] is not None else here - 15
        after = at[k + 1] if k + 1 < len(at) and at[k + 1] is not None else here + 15
        low = max((before + here) // 2 + (before < here), 0)
        high = max(min((here + after + 1) // 2, len(post.blank)), low + 1)
        best = post.probs[low:high].max(axis=0)
        top = int(best.argmax())
        fit = float(np.log(best[column[seq[k]]] + _FLOOR) - np.log(best[top] + _FLOOR))
        out.append((max(fit, MIN_FIT), post.phones[top]))
    return out


def technical(word: str, ordinary=None) -> bool:
    """A name or technical term, whose reference pronunciation is only eSpeak's guess ("kubectl").
    ``ordinary`` can vouch for a word; without it only the word's shape and the bundled terms decide."""
    if is_acronym(word) or not word.replace("'", "").isalpha() or word[1:] != word[1:].lower():
        return True
    if norm(word) in _terms():
        return True
    return ordinary is not None and not ordinary(word.lower())


@lru_cache(maxsize=1)
def _terms() -> frozenset:
    return frozenset(norm(t) for t, _ in seed_lexicon())


def word_fits(post: Posteriors, words: list[str], voices: list[str]) -> list[list[tuple[str, float, str]]]:
    """Per word: (sound, how far its fit is from usual, best other sound), in the accent it fits best."""
    options = []
    for voice in voices:
        spoken = [expected_phones(word if is_acronym(word) else word.lower(), voice) for word in words]
        phones = [[u for w in parts for u in w["phones"]] for parts in spoken]
        nuclei = [[u for w in parts for u in w["nuclei"]] for parts in spoken]
        flat = iter(fits(post, [p for ps in phones for p in ps]))
        scored = []
        for ps, ns in zip(phones, nuclei):
            row = []
            for k, p in enumerate(ps):
                fit = next(flat)
                glide = p in "ɪʊə" and k and not ns[k]  # the tail of a diphthong varies freely
                final_r = p == "ɹ" and k and ps[k - 1] in "əɑɔɛɪʊ" and (k + 1 == len(ps))
                if fit and p in USUAL and not glide and not final_r:
                    mean, spread = USUAL[p]
                    row.append((p, (fit[0] - mean) / spread, fit[1]))
            scored.append(row)
        options.append(scored)
    def quality(row):
        return sum(z for _, z, _ in row) / len(row) if row else -99.0
    return [max(rows, key=quality) for rows in zip(*options)]


# -- one misheard word: what was meant against what was heard ---------------------------------------
def window(post: Posteriors, start: float, end: float) -> list[list]:
    """The moments between ``start`` and ``end`` where something was said, small enough to keep: each is
    [chance of silence, {sound: chance}]. Lets a word be judged once the user says what they meant."""
    first, last = max(int((start - 0.05) / post.shift), 0), int((end + 0.1) / post.shift)
    return [[round(float(blank), 3), {post.phones[i]: round(float(p), 3) for i, p in enumerate(row) if p >= 0.01}]
            for blank, row in zip(post.blank[first:last], post.probs[first:last]) if blank < 0.98]


def _likelihood(moments: list[list], seq: list[str]) -> float:
    """Log-likelihood of the moments if exactly ``seq`` was said (CTC forward pass)."""
    states = 2 * len(seq) + 1
    alpha, total = [0.0] * states, 0.0
    for t, (blank, sounds) in enumerate(moments):
        new = []
        for s in range(states):
            came = (1.0 if s < 2 else 0.0) if t == 0 else alpha[s] + (alpha[s - 1] if s else 0.0)
            if t and s % 2 and s > 2 and seq[s // 2] != seq[s // 2 - 1]:
                came += alpha[s - 2]
            new.append(came * ((sounds.get(seq[s // 2], 0.0) + _FLOOR) if s % 2 else blank + 1e-6))
        scale = sum(new) or 1e-300
        total += math.log(scale)
        alpha = [x / scale for x in new]
    return total + math.log(alpha[-1] + alpha[-2] + 1e-30)


def said_as_meant(moments: list[list], meant: str, heard: str, voices: list[str]) -> bool:
    """Whether the recording clearly fits ``meant`` better than ``heard``: then recognition got it wrong, not
    the speaker. False only means it can't be told. On real speech the opposite finding, that the recording
    fits the wrong word better, did not show a mispronunciation, so it is never reported as one."""
    def best(text):
        phones = [[p for w in expected_phones(text if is_acronym(text) else text.lower(), v) for p in w["phones"]]
                  for v in voices]
        return max((_likelihood(moments, seq) for seq in phones if seq), default=None)
    if not moments:
        return False
    mine, other = best(meant), best(heard)
    return mine is not None and other is not None and mine - other >= FITS_MEANT
