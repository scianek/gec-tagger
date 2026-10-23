from __future__ import annotations

import pytest

from gec_tagger.predictor import Predictor
from gec_tagger.types import CorrectionResult

SENTENCES = ["He have car .", "She go to school ."]

# What the stub model "predicts", so the assertions don't depend on weights.
TAGS = {"have": "$REPLACE_has", "apple": "$TRANSFORM_AGREEMENT_PLURAL"}


class _StubPredictor(Predictor):
    """The real correction loop and text handling, with fixed tags."""

    def _run_inference(self, token_sequences):
        labels = [
            [TAGS.get(token, "$KEEP") for token in tokens] for tokens in token_sequences
        ]
        return labels, [all(tag == "$KEEP" for tag in row) for row in labels]


@pytest.fixture
def stub(predictor):
    return _StubPredictor(model=predictor.model, tokenizer=predictor.tokenizer)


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


def test_natural_text_is_tokenized_and_detokenized(stub):
    result = stub("He have two apple.")

    assert result.original == "He have two apple."
    assert result.corrected == "He has two apples."


def test_natural_text_edits_count_the_tokenized_words(stub):
    result = stub("He have two apple.")

    assert [
        (edit.token_index, edit.source_token, edit.tag) for edit in result.edits
    ] == [
        (1, "have", "$REPLACE_has"),
        (3, "apple", "$TRANSFORM_AGREEMENT_PLURAL"),
    ]


def test_a_list_of_natural_sentences_comes_back_detokenized(stub):
    results = stub(["He have two apple.", "She go to school."])

    assert [result.corrected for result in results] == [
        "He has two apples.",
        "She go to school.",
    ]


def test_pretokenized_text_stays_space_separated(stub):
    result = stub("He have two apple .", pretokenized=True)

    assert result.original == "He have two apple ."
    assert result.corrected == "He has two apples ."


def test_call_and_streaming_take_pretokenized(stub):
    assert stub("He have two apple .", pretokenized=True).corrected == (
        "He has two apples ."
    )

    states = list(stub.correct_streaming("He have two apple .", pretokenized=True))

    assert states[-1].source_tokens == ["$START", "He", "has", "two", "apples", "."]
