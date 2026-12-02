from pathlib import Path

import pytest

from app.tools.evaluate import Change, confirmed_status, evaluate, load_truth


def test_checking_is_scored_as_the_confirmed_status():
    assert confirmed_status("checking", "free") == "free"
    assert confirmed_status("checking", "occupied") == "occupied"
    assert confirmed_status("occupied", "checking") == "occupied"


def test_evaluate_accuracy_and_delay(tmp_path: Path):
    truth_csv = tmp_path / "gt.csv"
    truth_csv.write_text("time,table_id,status\n0,T1,free\n10,T1,occupied\n30,T1,free\n40,T1,free\n")
    truth = load_truth(truth_csv)
    # The system confirms arrival 5 s late and departure 20 s late (its leave delay).
    predicted = {"T1": [Change(0, "free"), Change(15, "occupied"), Change(50, "free")]}
    report = evaluate(truth, predicted, step=1.0)
    # Samples at t = 0..40. Wrong: 10..14 (arrival not confirmed yet) and 30..40 (departure not yet).
    assert report.samples == 41
    assert report.accuracy == pytest.approx((41 - 5 - 11) / 41)
    assert report.delays["occupied"] == [5]
    assert report.delays["free"] == [20]
    assert report.missed_changes == 0
    assert "accuracy" in report.format()


def test_change_never_confirmed_counts_as_missed():
    truth = {"T1": [Change(0, "free"), Change(10, "occupied")]}
    report = evaluate(truth, {"T1": [Change(0, "free")]}, step=1.0)
    assert report.missed_changes == 1


def test_unknown_status_in_truth_is_rejected(tmp_path: Path):
    bad = tmp_path / "bad.csv"
    bad.write_text("time,table_id,status\n0,T1,busy\n")
    with pytest.raises(ValueError):
        load_truth(bad)
