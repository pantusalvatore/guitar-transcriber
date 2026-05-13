import pytest  # noqa: F401 — used in pytest.approx
from training.evaluate import evaluate_notes


def test_perfect_prediction():
    events = [(69, 0.0, 0.5, 80)]
    result = evaluate_notes(events, events)
    assert result["f1"] == pytest.approx(1.0)


def test_no_prediction():
    events = [(69, 0.0, 0.5, 80)]
    result = evaluate_notes(events, [])
    assert result["f1"] == pytest.approx(0.0)


def test_empty_reference_and_prediction():
    result = evaluate_notes([], [])
    assert result["f1"] == pytest.approx(0.0)
    assert result["precision"] == pytest.approx(0.0)
    assert result["recall"] == pytest.approx(0.0)


def test_returns_all_metrics():
    result = evaluate_notes([], [])
    assert "precision" in result
    assert "recall" in result
    assert "f1" in result


def test_wrong_pitch_is_not_counted_as_correct():
    reference = [(69, 0.0, 0.5, 80)]  # A4
    estimated = [(60, 0.0, 0.5, 80)]  # C4
    result = evaluate_notes(reference, estimated)
    assert result["f1"] == pytest.approx(0.0)
