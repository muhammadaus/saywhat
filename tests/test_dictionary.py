from saywhat.dictionary import PersonalDictionary, seed_lexicon


def test_seed_lexicon_has_terms_and_aliases():
    lex = dict(seed_lexicon())
    assert "kubectl" in lex and "kube control" in lex["kubectl"]


def test_add_and_remove_term(store):
    d = PersonalDictionary(store)
    assert d.add_term("pgvector") is True
    assert d.add_term("pgvector") is False  # already known, count bumped
    assert d.terms()["pgvector"]["count"] == 2
    assert d.remove_term("PGVector") is True
    assert "pgvector" not in d.terms()


def test_corrections_become_auto_after_threshold(store):
    d = PersonalDictionary(store)
    for _ in range(2):
        d.record_correction("x", "EKS")
    assert d.auto_corrections(3) == {}
    d.record_correction("X", "EKS")
    assert d.auto_corrections(3) == {"x": "EKS"}
    assert "EKS" in d.terms()


def test_ambiguous_corrections_do_not_auto_apply(store):
    d = PersonalDictionary(store)
    for _ in range(3):
        d.record_correction("x", "EKS")
        d.record_correction("x", "ECS")
    assert d.auto_corrections(3) == {}


def test_vocabulary_puts_personal_terms_first(store):
    d = PersonalDictionary(store)
    d.add_term("Hermesbench")
    vocab = d.vocabulary()
    assert vocab[0][0] == "Hermesbench" and len(vocab) > 100
    assert d.prompt_terms() == ["Hermesbench"]


def test_recently_used_terms_outrank_stale_ones(store):
    import time
    from saywhat.dictionary import HALF_LIFE_DAYS
    d = PersonalDictionary(store)
    for _ in range(4):
        d.add_term("Oldframework")
    d.add_term("Newtool")
    data = store.get("dictionary")
    data["terms"]["Oldframework"]["last"] = int(time.time()) - 3 * HALF_LIFE_DAYS * 86400
    store.set("dictionary", data)
    assert d.prompt_terms() == ["Newtool", "Oldframework"]  # faded, never deleted
    assert d.vocabulary()[0][0] == "Newtool"


def test_hearing_a_term_reinforces_it(store):
    d = PersonalDictionary(store)
    d.add_term("pgvector")
    d.add_term("Hermesbench")
    assert d.touch("rerun the plan with pgvector enabled") == 1
    assert d.terms()["pgvector"]["seen"] == 1 and "seen" not in d.terms()["Hermesbench"]
    assert d.prompt_terms()[0] == "pgvector"
    assert d.touch("nothing personal here") == 0


def test_confirm_term_keeps_one_entry(store):
    d = PersonalDictionary(store)
    d.confirm_term("zorblax")
    d.confirm_term("Zorblax")
    assert d.terms() == {"zorblax": d.terms()["zorblax"]} and d.terms()["zorblax"]["count"] == 2


def test_rejections_are_undone_by_teaching_or_forgetting(store):
    d = PersonalDictionary(store)
    d.reject("x", "EKS")
    d.reject("x", "EKS")
    assert d.rejected() == {"x": ["EKS"]}
    d.record_correction("x", "EKS")
    assert d.rejected() == {}
    d.reject("vector", "pgvector")
    d.remove_term("pgvector")
    assert "vector" not in d.rejected()
