"""The pronunciation recap: fair to accents, careful about blame, and never silently empty."""

import importlib.util
import time

import pytest

from saywhat import accent, phonemes, recap
from saywhat.phonemes import Posteriors
from saywhat.runtime import Runtime
from saywhat.tools import Tools

needs_numpy = pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="needs numpy")
SETTINGS = {"language": "en", "accent": "en-us"}
BOOK = {"very": "vɛɹi", "heavy": "hɛvi", "rivers": "ɹɪvəɹz", "never": "nɛvəɹ", "overflow": "ovəɹflo",
        "tomato": {"en-us": "təmeto", "en-gb": "təmɑto"}, "red": "ɹɛd", "read": "ɹid", "berry": "bɛɹi",
        "hello": "hɛlo", "kubectl": "kjubɛktəl"}
PHONES = sorted({p for v in BOOK.values() for s in (v.values() if isinstance(v, dict) else [v]) for p in s} | {"w"})


@pytest.fixture(autouse=True)
def book(monkeypatch):
    """Reference pronunciations without eSpeak."""
    def expected(text, voice="en-us"):
        out = []
        for word in text.split():
            said = BOOK.get(word.strip(",.").lower(), "")
            said = said if isinstance(said, str) else said.get(voice, said["en-us"])
            out.append({"word": word, "phones": list(said), "nuclei": [p in phonemes.VOWELS for p in said]})
        return out
    monkeypatch.setattr(accent, "expected_phones", expected)
    monkeypatch.setattr(phonemes, "expected_phones", expected)


def heard(phones, every=6):
    """What Allosaurus would report for these phones, one each ``every`` frames."""
    import numpy as np
    probs = np.full((len(phones) * every + every, len(PHONES)), 0.0005)
    blank = np.full(len(probs), 0.97)
    for k, p in enumerate(phones):
        probs[k * every + every // 2, PHONES.index(p)], blank[k * every + every // 2] = 0.95, 0.02
    return Posteriors(blank, probs, PHONES)


class Listener:
    """Hears the sentence with every v said as w."""
    says = "".join(BOOK[w] for w in "very heavy rivers never overflow".split()).replace("v", "w")

    def posteriors(self, samples):
        return heard(self.says)


def utterance(text, id="u1", doubtful=()):
    words = [{"w": w, "p": 0.3 if w in doubtful else 0.95, "s": i * 0.5, "e": i * 0.5 + 0.4}
             for i, w in enumerate(text.split())]
    spans = [{"i": i, "j": i + 1, "heard": w["w"], "s": w["s"], "e": w["e"], "p": w["p"], "kind": "unfamiliar",
              "candidates": []} for i, w in enumerate(words) if w["w"] in doubtful]
    return {"id": id, "ts": time.time(), "text": text, "raw_text": text, "words": words, "fixed": words,
            "spans": spans, "auto": [], "garbled": False}


def practised(store, recordings=10, **kw):
    import numpy as np
    for n in range(recordings):
        note = recap.describe(utterance("very heavy rivers never overflow", id=f"u{n}", **kw), **SETTINGS)
        recap.save(store, recap.examine(Listener(), np.zeros(16000 * 5), note))
    recap.note_status(store, mode="all")


@needs_numpy
def test_a_sound_is_named_only_when_many_words_agree(store):
    practised(store)
    (found,) = recap.recap(store)["sounds"]
    assert (found["sound"], found["instead"]) == ("v", "w") and len(found["words"]) == 4
    text = recap.text(store)
    assert "may simply be your accent" in text and "top teeth" in text
    few = {"sounds": {"v": {"n": 9, "sum": -20.0, "words": {"very": [9, -20.0]}, "as": {"w": 9}}}}
    assert recap.patterns(few) == []  # one word, however often, is not a habit


@needs_numpy
def test_nothing_is_judged_on_little_speech(store):
    practised(store, recordings=2)
    assert recap.recap(store)["sounds"] == []
    assert "10 words were heard clearly, in 2 recordings" in recap.text(store)


@needs_numpy
@pytest.mark.parametrize("said", ["təmeto", "təmɑto"])
def test_american_and_british_are_both_right(said):
    (row,) = accent.word_fits(heard(said), ["tomato"], phonemes.espeak_voices("en", "en-us"))
    assert min(gap for _, gap, _ in row) > -1
    (row,) = accent.word_fits(heard("təmito"), ["tomato"], phonemes.espeak_voices("en", "en-us"))
    assert min(gap for _, gap, _ in row) < -1


def test_both_accents_are_always_accepted():
    assert phonemes.espeak_voices("", "en-us") == ["en-us", "en-gb"]
    assert phonemes.espeak_voices("en", "en-gb-scotland") == ["en-gb-scotland", "en-us", "en-gb"]
    assert phonemes.espeak_voices("fr", "en-us") == ["fr"]


@needs_numpy
def test_a_dictation_error_is_not_blamed_on_the_speaker():
    voices = ["en-us", "en-gb"]
    moments = accent.window(heard("ɹɛd"), 0, 0.3)
    assert accent.said_as_meant(moments, "red", "read", voices)
    assert not accent.said_as_meant(moments, "read", "red", voices)
    assert not accent.said_as_meant([], "red", "read", voices)


def misread(store, pairs):
    store.set("misheard_words", [{"id": f"u{n}:0", "ts": int(time.time()), "source": "hermes", "heard": h, "p": 0.3,
                                  "how": "asked", "status": "misread", "meant": m, "maybe": None, "context": h}
                                 for n, (h, m) in enumerate(pairs)])


@needs_numpy
def test_misheard_words_say_what_can_be_known(store):
    practised(store)
    misread(store, [("read", "red"), ("berry", "very"), ("cubectal", "kubectl"), ("hello", "red")])
    data = store.get("pronunciation_evidence")
    now = int(time.time())
    data["doubtful"] = {"u0:0": {"ts": now, "moments": accent.window(heard("ɹɛd"), 0, 0.3)},
                        "u1:0": {"ts": now, "moments": accent.window(heard("bɛɹi"), 0, 0.4)}}
    store.set("pronunciation_evidence", data)
    text = recap.text(store)
    assert '"read" -> "red": you said it as you meant it' in text
    assert "\"berry\" -> \"very\": may come from 'v' as in very" in text
    assert "It may be why these were misheard: very." in text
    assert '"cubectal" -> "kubectl": a name or technical term' in text
    assert '"hello" -> "red": can\'t tell' in text


@needs_numpy
def test_doubtful_words_are_not_evidence_of_an_accent(store):
    import numpy as np
    note = recap.describe(utterance("very heavy rivers never overflow", doubtful=["very"]), **SETTINGS)
    found = recap.examine(Listener(), np.zeros(16000 * 5), note)
    assert found["words"] == 4 and list(found["doubtful"]) == ["u1:0"]


@pytest.mark.parametrize("status, says", [
    ({}, "has not transcribed a voice message"),
    ({"mode": "practice"}, "pronunciation_analysis all"),
    ({"mode": "daily", "queue": ""}, "daily_queue_path is not set"),
    ({"mode": "all", "problem": "Allosaurus is not installed for python."}, "not installed for python"),
    ({"mode": "all", "other_language": "ms"}, 'taken for "ms"'),
    ({"mode": "all"}, "keep dictating"),
])
def test_an_empty_recap_says_why(store, status, says):
    store.set("pronunciation_status", status)
    assert says in recap.text(store)


@needs_numpy
def test_old_evidence_is_forgotten(store):
    import numpy as np
    note = recap.describe(utterance("very heavy rivers never overflow"), **SETTINGS)
    evidence = recap.examine(Listener(), np.zeros(16000 * 5), note)
    recap.save(store, evidence, now=time.time() - 40 * 86400)
    recap.save(store, evidence)
    assert len(store.get("pronunciation_evidence")["days"]) == 1


@needs_numpy
def test_everyday_dictation_fills_the_recap_by_default(store, monkeypatch):
    import threading
    import numpy as np
    from saywhat import prosody, provider
    monkeypatch.setattr(recap, "missing", lambda: None)
    monkeypatch.setattr(prosody, "load_audio", lambda path: np.zeros(16000 * 5, dtype=np.float32))
    rt = Runtime(store, lambda key, default: default)
    rt.pronunciation.posteriors = Listener().posteriors
    utt = utterance("very heavy rivers never overflow")
    provider._pronunciation(rt, utt, "a.wav", utt["words"], None, "en")
    for t in threading.enumerate():
        if t.name.startswith("saywhat-"):
            t.join(10)
    tools = Tools(rt, lambda *a: None, lambda *a: "{}")
    assert "5 words were heard clearly, in 1 recordings" in tools.command("recap")
    tools.command("recap clear")
    assert "0 words" in tools.command("recap")


def test_a_missing_engine_is_told_not_hidden(store, monkeypatch):
    monkeypatch.setattr(phonemes, "status", lambda: {"installed": {"allosaurus": False, "espeak": True}})
    rt = Runtime(store, lambda key, default: default)
    recap.note_status(store, mode="all")
    rt.collect_for_recap("a.wav", {})
    tools = Tools(rt, lambda *a: None, lambda *a: "{}")
    assert "pip install allosaurus" in tools.command("recap")
