"""Correcting strongly supported mishearings without asking, and the cases it must never touch."""

import pytest

from saywhat.calibration import Calibrator
from saywhat.confidence import analyze, confirmed_text
from saywhat.dictionary import PersonalDictionary
from test_confidence import WORDS

ALT = "Apply the kubectl manifest to the EKS cluster, then rerun the terraform plan with PG vector enabled."
INTENDED = "Apply the kubectl manifest to the EKS cluster, then rerun the terraform plan with pgvector enabled."


def words(*pairs):
    return [{"w": w, "p": p, "s": float(i), "e": i + 0.5} for i, (w, p) in enumerate(pairs)]


def run(store, ws=WORDS, alt=ALT, infer=0.9, **kw):
    d = PersonalDictionary(store)
    opts = dict(vocabulary=d.vocabulary(), corrections=d.corrections(), auto=d.auto_corrections(3),
                threshold=0.6, alt_text=alt, infer_above=infer, calibrator=Calibrator(store),
                rejected=d.rejected())
    opts.update(kw)
    return analyze(ws, **opts)


def test_two_agreeing_signals_correct_without_asking(store):
    u = run(store)
    assert [(a["heard"], a["chosen"]) for a in u["auto"]] == [("cubectal", "kubectl"), ("vector", "pgvector")]
    assert all(a["inferred"] and a["confidence"] >= 0.9 for a in u["auto"])
    # "x" is a one-letter word: a biased re-listen rewrites those too easily, so it is still asked.
    assert [sp["heard"] for sp in u["spans"]] == ["x"]
    assert u["text"] == "Apply the kubectl manifest to the x cluster, then rerun the terraform plan with pgvector enabled."
    assert u["readings"][0] == INTENDED
    # Spans index into the corrected words, so word answers rebuild the right sentence.
    assert confirmed_text(u, {"x": "EKS"}) == INTENDED


def test_off_by_default_and_when_disabled(store):
    assert run(store, infer=None)["auto"] == []
    assert len(run(store, infer=None)["spans"]) == 3


def test_one_signal_alone_never_corrects(store):
    # Without the re-listen, only the sound-alike match supports each candidate.
    u = run(store, alt=None, infer=0.5)
    assert u["auto"] == [] and len(u["spans"]) == 3
    assert all(sp["confidence"] <= 0.75 for sp in u["spans"])


# Cases where the user said exactly what was heard, but a vocabulary term sounds close and a
# re-listen biased toward that term "hears" it. None of them may be rewritten.
FALSE_POSITIVES = [
    # A clearly heard word is never a candidate for rewriting, whatever the re-listen says.
    (words(("store", .97), ("the", .99), ("vector", .93), ("embeddings", .95)), "store the PG vector embeddings"),
    # A one-letter word, even unclear and re-heard as a term.
    (words(("plot", .97), ("the", .99), ("x", .34), ("axis", .9)), "plot the EKS axis"),
    # A function word.
    (words(("deploy", .97), ("it", .45), ("now", .95)), "deploy IT now"),
    # An unclear word with no sound-alike support: the re-listen alone is one signal.
    (words(("open", .97), ("the", .99), ("drawer", .41)), "open the Docker"),
]


@pytest.mark.parametrize("ws, alt", FALSE_POSITIVES)
def test_false_positives_are_not_corrected(store, ws, alt):
    u = run(store, ws=ws, alt=alt, personal=("pgvector",))
    assert u["auto"] == [], u["auto"]


def test_false_positive_rate_on_labelled_cases(store):
    """Precision of corrections made without asking, over positive and negative cases."""
    positives = [(WORDS, ALT, {"kubectl", "pgvector"})]
    made = wrong = 0
    for ws, alt, meant in positives:
        for a in run(store, ws=ws, alt=alt)["auto"]:
            made += 1
            wrong += a["chosen"] not in meant
    for ws, alt in FALSE_POSITIVES:
        fixes = run(store, ws=ws, alt=alt, personal=("pgvector",))["auto"]
        made += len(fixes)
        wrong += len(fixes)
    assert made >= 2 and wrong == 0


def test_a_rejected_pair_is_asked_again(store):
    PersonalDictionary(store).reject("vector", "pgvector")
    u = run(store)
    assert [a["chosen"] for a in u["auto"]] == ["kubectl"]
    assert "vector" in [sp["heard"] for sp in u["spans"]]


def test_wrong_guesses_make_it_ask_again(store):
    cal = Calibrator(store)
    for _ in range(10):
        cal.record(0.95, hit=False)
        cal.record(0.92, hit=False)
    assert run(store)["auto"] == []


def test_garbled_audio_is_never_auto_corrected(store):
    ws = words(*[("mumble", .2)] * 4, ("cubectal", .3))
    u = run(store, ws=ws, alt="mumble mumble mumble mumble kubectl", unfamiliar_below=0.45)
    assert u["garbled"] and u["auto"] == []
