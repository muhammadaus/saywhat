"""Phone alignment, stress, intonation and how they reach practice feedback."""

import importlib.util
import json

import pytest

from saywhat import phonemes, prosody
from saywhat.phonemes import align, broad, compare, distance, parse_timed
from saywhat.practice import PracticeLog, add_pronunciation, score_attempt, sound_profile, tally_sounds
from saywhat.pronunciation import PronunciationAnalyzer, feedback

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
needs_numpy = pytest.mark.skipif(not HAVE_NUMPY, reason="needs numpy")


def word(w, phones, nuclei=None, stress=None):
    nuclei = nuclei or [p in phonemes.VOWELS for p in phones]
    return {"word": w, "phones": phones, "nuclei": nuclei, "syllables": sum(nuclei), "stress": stress}


def rows(spec):
    """'s ɪ ŋ k' or [('s', {'s': .9, 'θ': .1}), ...] as timed recognizer rows, 0.1 s apart."""
    items = spec.split() if isinstance(spec, str) else spec
    out = []
    for i, item in enumerate(items):
        p, alts = (item, {item: 0.9}) if isinstance(item, str) else item
        out.append({"p": p, "s": i * 0.1, "e": i * 0.1 + 0.1, "conf": alts.get(p, 1.0), "alts": alts})
    return out


THINK = [word("I", ["a", "ɪ"], [True, False]), word("think", ["θ", "ɪ", "ŋ", "k"]),
         word("so", ["s", "o", "ʊ"], [False, True, False])]


# -- broad inventory ------------------------------------------------------------------------
def test_both_recognizers_fold_to_one_inventory():
    assert broad("tʰ") == ["t"]                 # Allosaurus aspiration
    assert broad("ˈeɪ") == ["e", "ɪ"]           # eSpeak diphthong with stress mark
    assert broad("e‍ɪ") == ["e", "ɪ"]      # zero-width joiner inside eSpeak diphthongs
    assert broad("ɚ") == ["ə", "ɹ"]
    assert broad("tʃ") == ["t", "ʃ"]
    assert broad("iː") == ["i"] and broad("ɾ") == ["t"] and broad("r") == ["ɹ"]


def test_distance_orders_sounds_by_similarity():
    assert distance("t", "t") == 0
    assert distance("θ", "s") < distance("θ", "m") < 1.0
    assert distance("i", "ɪ") < distance("i", "ɑ")
    assert distance("a", "t") == 1.0


def test_parse_timed_keeps_alternatives():
    raw = "0.030 0.045 tʰ (0.600) t (0.200) <blk> (0.100) θ (0.100)\n0.120 0.045 a\n"
    r = parse_timed(raw)
    assert [x["p"] for x in r] == ["t", "a"]
    assert r[0]["alts"]["t"] == pytest.approx(0.8) and r[0]["alts"]["θ"] == pytest.approx(0.1)
    assert r[0]["e"] == pytest.approx(0.12)  # ends where the next phone starts


def test_align_pairs_gaps_and_substitutions():
    pairs = align(["θ", "ɪ", "ŋ", "k"], ["s", "ɪ", "ŋ"])
    assert pairs == [(0, 0), (1, 1), (2, 2), (3, None)]


# -- comparison -------------------------------------------------------------------------------
def test_confident_substitution_is_flagged_with_a_tip():
    r = compare(THINK, rows("a ɪ s ɪ ŋ k s o ʊ"))
    think = r["words"][1]
    assert [i["expected"] for i in think["issues"]] == ["θ"]
    issue = think["issues"][0]
    assert issue["heard"] == "s" and issue["confidence"] == "high"
    assert "teeth" in issue["tip"] and "think" in issue["say"]
    assert r["words"][0]["issues"] == [] and r["words"][2]["issues"] == []
    assert 80 <= r["accuracy"] < 100


def test_near_tie_with_the_right_sound_is_not_an_error():
    heard = rows(["a", "ɪ", ("s", {"s": 0.6, "θ": 0.3}), "ɪ", "ŋ", "k", "s", "o"])
    assert compare(THINK, heard)["words"][1]["issues"] == []


def test_dropped_sound_is_low_confidence_and_accent_features_pass():
    car = [word("car", ["k", "ɑ", "ɹ"]), word("go", ["ɡ", "o", "ʊ"], [False, True, False])]
    r = compare(car, rows("k ɑ ɡ o"))  # non-rhotic 'r' and a monophthong 'o': both fine
    assert all(w["issues"] == [] for w in r["words"])
    r = compare(THINK, rows("a ɪ θ ɪ k s o"))
    issue = r["words"][1]["issues"][0]
    assert issue["kind"] == "dropped" and issue["confidence"] == "low"


def test_feedback_skips_low_confidence_findings():
    r = compare(THINK, rows("a ɪ θ ɪ k s o"))
    assert feedback({"words": r["words"]}) == []
    r = compare(THINK, rows("a ɪ s ɪ ŋ k s o"))
    assert "'think'" in feedback({"words": r["words"]})[0]


# -- expected phones (eSpeak) -----------------------------------------------------------------
def test_expected_phones_marks_nuclei_and_stress(monkeypatch):
    fake = {"today": (("t", -1), ("ə", 0), ("d", -1), ("e", 2), ("ɪ", -1))}
    monkeypatch.setattr(phonemes, "_espeak_word", lambda w, v: fake.get(w.lower(), ()))
    [w] = phonemes.expected_phones("today!")
    assert w["phones"] == ["t", "ə", "d", "e", "ɪ"] and w["syllables"] == 2 and w["stress"] == 1


@pytest.mark.skipif(not phonemes.espeak_binary(), reason="needs espeak-ng")
def test_espeak_gives_phones_and_spells_acronyms():
    words = phonemes.expected_phones("Pronunciation EKS")
    assert words[0]["syllables"] == 5 and words[0]["stress"] == 3
    assert words[1]["phones"][:1] == ["i"]  # E-K-S spelled as letter names


def test_espeak_voice_follows_language():
    assert phonemes.espeak_voices("", "en-gb") == ["en-gb", "en-us"]
    assert phonemes.espeak_voices("fr", "en-us") == ["fr"]
    assert phonemes.allosaurus_lang("en") == "eng" and phonemes.allosaurus_lang("fr") == "ipa"


# -- prosody ----------------------------------------------------------------------------------
def tone(hz_start, hz_end, seconds=1.2):
    import numpy as np
    t = np.arange(int(seconds * prosody.SR)) / prosody.SR
    hz = np.linspace(hz_start, hz_end, len(t))
    return (0.3 * np.sin(2 * np.pi * np.cumsum(hz) / prosody.SR)).astype(np.float32)


@needs_numpy
def test_numpy_pitch_tracks_a_tone():
    import numpy as np
    tr = prosody.track(tone(200, 200), praat=False)
    voiced = tr["f0"][tr["f0"] > 0]
    assert len(voiced) > 50 and abs(np.median(voiced) - 200) < 10 and tr["engine"] == "numpy"


@needs_numpy
def test_intonation_hears_rises_falls_and_flat_melody():
    rise = prosody.intonation(prosody.track(tone(150, 260), praat=False), "Is it raining?")
    assert rise["ending"] == "rise" and rise["ending_ok"] and not rise["monotone"]
    fall = prosody.intonation(prosody.track(tone(260, 150), praat=False), "Is it raining?")
    assert fall["ending"] == "fall" and not fall["ending_ok"]
    flat = prosody.intonation(prosody.track(tone(180, 181), praat=False), "It is raining.",
                              speech=(0.0, 1.2), syllables=12)
    assert flat["monotone"] and flat["pace"] == "fast"


def test_expected_ending():
    assert prosody.expected_ending("Is it raining?") == "rise"
    assert prosody.expected_ending("Where is it?") == "fall"
    assert prosody.expected_ending("Apply the plan.") == "fall"


@needs_numpy
def test_word_stress_finds_the_louder_longer_syllable():
    import numpy as np
    n = 100  # 1 s of frames
    tr = {"f0": np.full(n, 150.0), "db": np.full(n, -30.0), "engine": "numpy"}
    tr["db"][10:40] = -10  # first syllable loud, long and high
    tr["f0"][10:40] = 220
    rec = {"word": "today", "vowels": [{"s": 0.1, "e": 0.4}, {"s": 0.6, "e": 0.7}], "stress": 1, "syllables": 2}
    out = prosody.word_stress(tr, rec)
    assert out == {"word": "today", "expected_syllable": 2, "strongest_syllable": 1, "syllables": 2, "ok": False}
    assert prosody.word_stress(tr, dict(rec, stress=0))["ok"]
    assert prosody.word_stress(tr, dict(rec, vowels=[None, rec["vowels"][1]])) is None


# -- analyzer -----------------------------------------------------------------------------------
class FakePhones:
    def __init__(self, heard):
        self.heard = heard
        self.calls = 0

    def recognize(self, wav_path, lang="eng"):
        self.calls += 1
        return self.heard


def installed(monkeypatch, allosaurus=True, espeak=True):
    have = {"allosaurus": allosaurus, "espeak": espeak, "parselmouth": False}
    monkeypatch.setattr(phonemes, "status", lambda: {"installed": have, "phonemes": allosaurus and espeak,
                                                         "install": [] if allosaurus and espeak else ["pip install allosaurus"]})
    monkeypatch.setattr(phonemes, "expected_phones", lambda text, voice="en-us": THINK)


@needs_numpy
def test_analyzer_combines_phones_and_intonation(monkeypatch):
    installed(monkeypatch)
    a = PronunciationAnalyzer(FakePhones(rows("a ɪ s ɪ ŋ k s o")))
    out = a.analyze(tone(220, 140), "I think so.", [{"w": "I", "s": 0.0, "e": 0.3}, {"w": "so", "s": 0.9, "e": 1.2}])
    json.dumps(out)  # stored on the utterance: must be JSON-safe
    assert out["phoneme_accuracy"] < 100 and out["words"][1]["issues"][0]["expected"] == "θ"
    assert out["intonation"]["ending"] == "fall" and out["intonation"]["ending_ok"]
    assert "errors" not in out and "install" not in out


@needs_numpy
def test_analyzer_without_allosaurus_still_reports_intonation(monkeypatch):
    installed(monkeypatch, allosaurus=False)
    phones = FakePhones([])
    out = PronunciationAnalyzer(phones).analyze(tone(150, 260), "Is it raining?", [])
    assert phones.calls == 0 and "words" not in out and out["install"]
    assert out["intonation"]["ending"] == "rise"


def test_analyzer_reports_unreadable_audio():
    out = PronunciationAnalyzer(FakePhones([])).analyze_file("/nonexistent.wav", "hi", [])
    assert out["errors"]


# -- practice feedback --------------------------------------------------------------------------
def test_practice_attempt_gains_sound_stress_and_intonation_notes(store):
    target = "I think so today."
    words = [{"w": w, "p": 0.95, "s": 0, "e": 0} for w in target.split()]
    attempt = score_attempt(target, words, 0.6)
    pron = {"text": target, "phoneme_accuracy": 75,
            "words": compare(THINK + [word("today", ["t", "ə", "d", "e", "ɪ"])],
                             rows("a ɪ s ɪ ŋ k s o t ə d e"))["words"],
            "stress": [{"word": "today", "expected_syllable": 2, "strongest_syllable": 1, "syllables": 2, "ok": False}],
            "intonation": {"monotone": True, "ending": "level", "expected_ending": "fall", "ending_ok": True}}
    add_pronunciation(attempt, pron)
    by = {v["word"]: v for v in attempt["words"]}
    assert "teeth" in by["think"]["sounds"][0]["tip"]
    assert by["today"]["stress"].startswith("stress syllable 2 of 2")
    assert attempt["pronunciation_score"] == 75 and attempt["score"] == 100  # clarity score untouched
    assert set(attempt["sound_focus"]) == {"think", "today"}
    assert any("flat" in f for f in attempt["pronunciation_feedback"])

    tally_sounds(store, pron)
    tally_sounds(store, pron)
    prof = sound_profile(store)
    assert prof["trouble_sounds"][0]["times"] == 2 and "think" in prof["trouble_sounds"][0]["sound"]
    assert prof["stress_misses"] == [{"word": "today", "times": 2}]
    log = PracticeLog(store)
    log.record(attempt)
    assert log.progress()["phrases"][0]["pronunciation_trend"] == [75]


def test_analysis_of_another_sentence_is_not_merged():
    attempt = score_attempt("hello there", [{"w": "hello", "p": 0.9}, {"w": "there", "p": 0.9}], 0.6)
    add_pronunciation(attempt, {"text": "something else", "phoneme_accuracy": 10, "words": []})
    assert "pronunciation_score" not in attempt


# -- real engines (skipped unless installed) ------------------------------------------------------
@pytest.mark.skipif(not (importlib.util.find_spec("allosaurus") and phonemes.espeak_binary() and HAVE_NUMPY),
                    reason="needs allosaurus, espeak-ng and numpy")
def test_end_to_end_on_synthesized_speech(tmp_path):
    import subprocess
    wav = tmp_path / "s.wav"
    subprocess.run([phonemes.espeak_binary(), "-v", "en-us", "-w", str(wav), "Is it raining outside?"], check=True)
    out = PronunciationAnalyzer().analyze_file(str(wav), "Is it raining outside?", [])
    assert "errors" not in out, out.get("errors")
    assert [w["word"] for w in out["words"]] == ["Is", "it", "raining", "outside"]
    assert 0 <= out["phoneme_accuracy"] <= 100 and out["intonation"]["expected_ending"] == "rise"


# -- live pipeline ------------------------------------------------------------------------------
class FakeAnalyzer:
    def __init__(self):
        self.now, self.later = [], []

    def status(self):
        return {"installed": {"allosaurus": True, "espeak": True, "parselmouth": False}, "phonemes": True, "install": []}

    def analyze_file(self, path, text, words, **kw):
        self.now.append((path, text, kw))
        return {"text": text, "phoneme_accuracy": 90}

    def analyze_later(self, path, text, words, done, **kw):
        self.later.append((text, done))


def pipeline(store, monkeypatch, **settings):
    from saywhat import provider
    from saywhat.runtime import Runtime
    from test_provider import FakeRecognizer
    monkeypatch.setattr(provider, "is_faster_whisper_model", lambda name: False)
    rt = Runtime(store, lambda key, default: settings.get(key, default))
    rt.pronunciation = FakeAnalyzer()
    return provider, rt, FakeRecognizer


def test_practice_recordings_are_analyzed_against_the_target(store, monkeypatch):
    provider, rt, Rec = pipeline(store, monkeypatch, reference_accent="en-gb")
    rt.set_practice_target("I think so.")
    u = provider.transcribe_utterance(rt, Rec("I sink so"), "a.wav")
    assert u["pronunciation"] == {"text": "I think so.", "phoneme_accuracy": 90}
    assert rt.pronunciation.now[0][2]["accent"] == "en-gb"


def test_dictation_is_analyzed_in_the_background_only_when_enabled(store, monkeypatch):
    provider, rt, Rec = pipeline(store, monkeypatch, pronunciation_analysis="practice")
    u = provider.transcribe_utterance(rt, Rec("deploy it now"), "a.wav")
    assert "pronunciation" not in u and not rt.pronunciation.later

    provider, rt, Rec = pipeline(store, monkeypatch)  # default: everyday dictation too
    u = provider.transcribe_utterance(rt, Rec("deploy it now"), "a.wav")
    assert u["pronunciation"]["pending"]
    text, done = rt.pronunciation.later[0]
    assert text == "deploy it now"
    done({"text": text, "words": [{"word": "deploy", "issues": [{"expected": "d", "heard": "t", "confidence": "high"}]}]})
    assert rt.last_utterance()["pronunciation"]["words"][0]["word"] == "deploy"
    assert sound_profile(store)["trouble_sounds"] == []  # one recording proves no habit; the recap judges those


def test_off_skips_analysis_even_in_practice(store, monkeypatch):
    provider, rt, Rec = pipeline(store, monkeypatch, pronunciation_analysis="off")
    rt.set_practice_target("I think so.")
    u = provider.transcribe_utterance(rt, Rec("I think so"), "a.wav")
    assert "pronunciation" not in u and not rt.pronunciation.now


def test_review_action_reports_the_latest_analysis(store):
    from saywhat.runtime import Runtime
    from saywhat.tools import Tools
    rt = Runtime(store, lambda key, default: default)
    tools = Tools(rt, lambda path, target=None: None, lambda *a: "{}")
    review = lambda: json.loads(tools.practice({"action": "review"}))
    assert not review()["success"]
    heard = "I sink so. Are you sure?"
    utt = {"id": "u1", "ts": 0, "text": "I think so. Are you sure?", "raw_text": heard, "words": [], "spans": []}
    rt.remember(utt)
    assert "all" in review()["error"]
    rt.mark(utt, pronunciation={"text": "I think so", "pending": True})
    assert review()["pending"] and review()["heard"] == heard
    pron = {"text": "I think so", "phoneme_accuracy": 80,
            "words": compare(THINK, rows("a ɪ s ɪ ŋ k s o"))["words"]}
    rt.mark(utt, pronunciation=pron)
    out = review()
    assert out["heard"] == heard and out["text"] == "I think so"
    assert out["coach"].startswith('Start with "I heard:"')
    assert out["pronunciation_score"] == 80 and out["words"][0]["word"] == "think" and out["feedback"]


def test_pronunciation_review_without_raw_text_uses_saved_transcript(store):
    from saywhat.runtime import Runtime
    from saywhat.tools import Tools
    rt = Runtime(store, lambda key, default: default)
    rt.remember({"id": "u1", "ts": 0, "text": "Hello there.", "words": [], "spans": [],
                 "pronunciation": {"text": "Hello there."}})
    tools = Tools(rt, lambda path, target=None: None, lambda *a: "{}")
    out = json.loads(tools.practice({"action": "review"}))
    assert out["heard"] == "Hello there."
