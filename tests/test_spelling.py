import pytest

from saywhat.spelling import parse_spelling


@pytest.mark.parametrize("text, word", [
    ("k-u-b-e-c-t-l", "kubectl"),             # typed with dashes
    ("K-U-B-E-C-T-L.", "kubectl"),            # how a recognizer writes dictated letters
    ("K. U. B. E. C. T. L.", "kubectl"),
    ("P, H, L, E, M, B, O", "phlembo"),
    ("E K S", "EKS"),                          # short all-caps spellings stay acronyms
    ("e k s", "eks"),                          # typed lowercase keeps its case
    ("kay you bee ee see tee el", "kubectl"),  # letter names
    ("papa golf victor echo charlie tango oscar romeo", "pgvector"),  # NATO alphabet
    ("capital P h l e m b o", "Phlembo"),      # explicit case
    ("Double U E B", "WEB"),
    ("p g underscore v", "pg_v"),
])
def test_reads_spellings(text, word):
    assert parse_spelling(text) == word


@pytest.mark.parametrize("text", ["ECS", "kubectl", "the cluster", "see you", "are you ok", "", "x",
                                  "p g vector"])
def test_words_and_sentences_are_not_spellings(text):
    assert parse_spelling(text) is None
