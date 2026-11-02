from __future__ import annotations

import pytest

from gec_tagger.align import align_tokens
from gec_tagger.editing import apply_tag_to_token, apply_tags_to_sequence
from gec_tagger.preprocessing import (
    _align_sentence_pair,
    preprocess_parallel_corpus,
    verify_tags,
)
from gec_tagger.verbforms import apply_verb_transform, inflect, verb_pair_tag

START = "$START"


def tags_for(source: str, target: str) -> list[str]:
    """First tag at each slot of the tag sequence: index 0 is $START,
    index k is source[k - 1]."""
    labels = align_tokens(source.split(), target.split())
    return [slot[0] for slot in labels]


def retag(source: str, target: str) -> str:
    """Apply the aligned tags back to the source and check the target."""
    tokens = [START, *source.split()]
    tags = tags_for(source, target)
    joined = " ".join(apply_tags_to_sequence(tokens, tags))
    return joined.removeprefix(f"{START} ").strip()


def test_identical_sentence_gets_only_keep():
    tags = tags_for("He has a car .", "He has a car .")
    assert tags == ["$KEEP"] * 6


def test_delete_tag_drops_the_token():
    source, target = "He has a very car .", "He has a car ."
    tags = tags_for(source, target)
    assert tags[4] == "$DELETE"  # slot of "very"
    assert retag(source, target) == target


def test_append_tag_inserts_before_the_slot():
    source, target = "He has car .", "He has a car ."
    tags = tags_for(source, target)
    assert "$APPEND_a" in tags
    assert apply_tag_to_token("has", "$APPEND_a") == "has a"
    assert retag(source, target) == target


def test_append_at_sentence_start():
    source, target = "He is late .", "Yes he is late ."
    tags = tags_for(source, target)
    assert tags[0] == "$APPEND_Yes"
    assert retag(source, target) == target


def test_replace_tag_carries_the_new_word():
    source, target = "He has a cat .", "He has a dog ."
    tags = tags_for(source, target)
    assert tags[4] == "$REPLACE_dog"
    assert apply_tag_to_token("cat", "$REPLACE_dog") == "dog"
    assert retag(source, target) == target


def test_case_change_is_a_transform_not_a_replace():
    tags = tags_for("he is late .", "He is late .")
    assert tags[1] == "$TRANSFORM_CASE_CAPITAL"
    assert apply_tag_to_token("he", "$TRANSFORM_CASE_CAPITAL") == "He"
    assert retag("he is late .", "He is late .") == "He is late ."


def test_merge_joins_two_tokens():
    source, target = "The dog house is big .", "The doghouse is big ."
    tags = tags_for(source, target)
    assert tags[2] == "$MERGE_SPACE"
    assert retag(source, target) == "The doghouse is big ."


@pytest.mark.parametrize(
    ("source", "target", "expected_tag"),
    [
        ("He go to school .", "He went to school .", "$TRANSFORM_VERB_VB_VBD"),
        ("They stop here .", "They stopped here .", "$TRANSFORM_VERB_VB_VBD"),
        ("She have a cat .", "She has a cat .", "$TRANSFORM_VERB_VB_VBZ"),
    ],
)
def test_verb_pairs_use_the_verb_transform(source, target, expected_tag):
    tags = tags_for(source, target)
    assert expected_tag in tags
    assert retag(source, target) == target


def test_irregular_verb_go_went():
    assert verb_pair_tag("go", "went") == "$TRANSFORM_VERB_VB_VBD"
    assert apply_verb_transform("go", "VB", "VBD") == "went"


def test_regular_verb_doubles_the_final_consonant():
    assert inflect("stop", "VBD") == "stopped"
    assert verb_pair_tag("stop", "stopped") == "$TRANSFORM_VERB_VB_VBD"
    assert apply_verb_transform("stop", "VB", "VBD") == "stopped"
    assert apply_verb_transform("stopped", "VBD", "VB") == "stop"
    # The -ing form doubles too, and reversing it must give the stem back
    # rather than the doubled spelling.
    assert apply_verb_transform("stopping", "VBG", "VB") == "stop"
    assert apply_verb_transform("committing", "VBG", "VB") == "commit"


def test_reversing_an_ing_form_keeps_the_y_stem():
    # Reading "studie" and "applie" as -ie verbs turned every such -y verb
    # into a misspelling on the way back.
    assert apply_verb_transform("studying", "VBG", "VB") == "study"
    assert apply_verb_transform("applying", "VBG", "VB") == "apply"
    assert apply_verb_transform("relying", "VBG", "VB") == "rely"
    assert apply_verb_transform("underlying", "VBG", "VB") == "underlie"


def test_casing_transforms():
    assert apply_tag_to_token("he", "$TRANSFORM_CASE_CAPITAL") == "He"
    assert apply_tag_to_token("he", "$TRANSFORM_CASE_UPPER") == "HE"
    assert apply_tag_to_token("HE", "$TRANSFORM_CASE_LOWER") == "he"


def test_agreement_plural():
    assert apply_tag_to_token("cat", "$TRANSFORM_AGREEMENT_PLURAL") == "cats"
    assert apply_tag_to_token("cats", "$TRANSFORM_AGREEMENT_SINGULAR") == "cat"
    assert (
        tags_for("one cat .", "one cats .")[2] == "$TRANSFORM_AGREEMENT_PLURAL"
    )  # slot of "cat"


def test_agreement_leaves_tokens_the_tag_does_not_fit():
    # A model can predict either tag on any word. Applying blindly would
    # truncate or double the final s.
    assert apply_tag_to_token("cat", "$TRANSFORM_AGREEMENT_SINGULAR") is None
    assert apply_tag_to_token("cats", "$TRANSFORM_AGREEMENT_PLURAL") is None


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("He has a car .", "He has a car ."),
        ("He has a very car .", "He has a car ."),
        ("He has car .", "He has a car ."),
        ("He is late .", "Yes he is late ."),
        ("He has a cat .", "He has a dog ."),
        ("he is late .", "He is late ."),
        ("He go to school .", "He went to school ."),
        ("They stop here .", "They stopped here ."),
        ("She have a cat .", "She has a cat ."),
        ("The dog house is big .", "The doghouse is big ."),
        ("This is well known .", "This is well-known ."),
    ],
)
def test_round_trip_reproduces_the_target(source, target):
    assert retag(source, target) == target


def test_two_insertions_at_one_slot_do_not_verify():
    source, target = "I would open it .", "I would like to open it ."

    assert _align_sentence_pair(source, target) is None
    tagged = _align_sentence_pair(source, target, verify=False)
    assert tagged is not None
    assert verify_tags(tagged, target) is False


def test_unverified_preprocessing_keeps_the_sentence():
    source, target = "I would open it .", "I would like to open it ."

    assert preprocess_parallel_corpus([source], [target]) == [None]

    kept = preprocess_parallel_corpus([source], [target], verify=False)
    assert len(kept) == 1 and kept[0] is not None
    pairs = kept[0].split()
    tokens = [pair.split("SEPL|||SEPR")[0] for pair in pairs]
    tags = [pair.split("SEPL|||SEPR")[1].split("SEPL__SEPR")[0] for pair in pairs]
    # The tag format records one of the two inserted words, not both.
    assert " ".join(apply_tags_to_sequence(tokens, tags)[1:]) == (
        "I would like open it ."
    )
