from __future__ import annotations

from gec_tagger.types import CorrectionResult

SENTENCES = ["He have car .", "She go to school ."]


def test_single_string_returns_one_result(predictor):
    result = predictor.correct("He have car .")

    assert isinstance(result, CorrectionResult)
    assert result.original == "He have car ."  # not sliced per character


def test_list_returns_one_result_per_sentence(predictor):
    results = predictor.correct(SENTENCES)

    assert isinstance(results, list)
    assert len(results) == len(SENTENCES)
    assert [r.original for r in results] == SENTENCES
    assert all(isinstance(r, CorrectionResult) for r in results)


def test_single_string_streams_as_one_sentence(predictor):
    states = list(predictor.correct_streaming("He have car ."))

    assert states
    assert all(state.sentence_index == 0 for state in states)
    assert states[-1].is_final


def test_call_matches_correct_for_a_string(predictor):
    called = predictor("He have car .")
    expected = predictor.correct("He have car .")

    assert isinstance(called, CorrectionResult)
    assert called.corrected == expected.corrected
    assert called.edits == expected.edits
    assert called.iterations == expected.iterations


def test_call_matches_correct_for_a_list(predictor):
    called = predictor(SENTENCES)
    expected = predictor.correct(SENTENCES)

    assert isinstance(called, list)
    assert [r.corrected for r in called] == [r.corrected for r in expected]
    assert [r.edits for r in called] == [r.edits for r in expected]
