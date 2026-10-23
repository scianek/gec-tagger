"""Natural text to tokens and back: punctuation, quotes and contractions."""

from __future__ import annotations

import pytest

from gec_tagger.tokenize import detokenize_sentence, tokenize_sentence


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        (
            "He went to school, right?",
            ["He", "went", "to", "school", ",", "right", "?"],
        ),
        ("It's done.", ["It's", "done", "."]),
        ("We're here; don't worry!", ["We're", "here", ";", "don't", "worry", "!"]),
        ('She said "hi".', ["She", "said", '"', "hi", '"', "."]),
        ("Really?!", ["Really", "?", "!"]),
        (
            "(a) and [b] and {c}",
            ["(", "a", ")", "and", "[", "b", "]", "and", "{", "c", "}"],
        ),
        # Hyphens inside a word belong to it, so detokenizing keeps the word.
        ("a well-known fact", ["a", "well-known", "fact"]),
        ("", []),
        ("  spaced   out  ", ["spaced", "out"]),
    ],
)
def test_tokenize_sentence_splits_words_and_punctuation(text, tokens):
    assert tokenize_sentence(text) == tokens


@pytest.mark.parametrize(
    ("tokens", "text"),
    [
        (
            ["He", "went", "to", "school", ",", "right", "?"],
            "He went to school, right?",
        ),
        (["It's", "done", "."], "It's done."),
        (["He", ",", ",", "no"], "He,, no"),
        (["Really", "?", "!"], "Really?!"),
        (["(", "a", ")", "and", "[", "b", "]"], "(a) and [b]"),
        (['"', "hi", '"'], '"hi"'),
        (["He", "said", "'", "hi", "'", "."], "He said 'hi'."),
        (["3", ".", "14"], "3.14"),
        ([], ""),
    ],
)
def test_detokenize_sentence_glues_tokens_without_orphan_spaces(tokens, text):
    assert detokenize_sentence(tokens) == text


@pytest.mark.parametrize(
    "text",
    [
        "He went to school, right?",
        "It's done.",
        'She said "hi".',
        "We're well-known; don't worry.",
        "Wait... what?",
        "(a) and [b]",
        "It's 3.14 dollars.",
    ],
)
def test_tokenize_then_detokenize_round_trips(text):
    assert detokenize_sentence(tokenize_sentence(text)) == text


def test_the_helpers_are_exported():
    import gec_tagger

    assert gec_tagger.tokenize_sentence is tokenize_sentence
    assert gec_tagger.detokenize_sentence is detokenize_sentence
