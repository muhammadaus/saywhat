from saywhat.calibration import PRIOR_WEIGHT, Calibrator


def test_no_answers_means_the_prior(store):
    assert Calibrator(store).calibrated(0.93) == 0.93


def test_wrong_guesses_pull_confidence_down(store):
    cal = Calibrator(store)
    for _ in range(PRIOR_WEIGHT):
        cal.record(0.95, hit=False)
    assert cal.calibrated(0.95) < 0.5
    # Answers at lower confidence do not vouch for higher confidence.
    assert cal.calibrated(0.99) > cal.calibrated(0.95)


def test_right_guesses_pull_confidence_up(store):
    cal = Calibrator(store)
    for _ in range(20):
        cal.record(0.86, hit=True)
    assert cal.calibrated(0.86) > 0.95
    assert cal.report() == {"answers": 20, "best_guess_right": 1.0, "auto_inferred": 0, "auto_rejected": 0}


def test_a_rejected_correction_counts_heavily(store):
    cal = Calibrator(store)
    cal.record_rejected(0.95)
    assert cal.calibrated(0.95) < 0.9
    assert cal.report()["auto_rejected"] == 1
