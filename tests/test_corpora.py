"""split_corpus: $KEEP downsampling, seeding and the train/valid split."""

from __future__ import annotations

import pytest

from gec_tagger import split_corpus, train_tagger
from gec_tagger.corpora import split_corpus as split_corpus_from_module

# Unchanged pairs are the ones downsampling removes.
EDITED = [(f"He have {n} car .", f"He has {n} car .") for n in range(20)]
UNCHANGED = [(f"She is here {n} .", f"She is here {n} .") for n in range(20)]


def test_keep_ratio_one_keeps_every_pair():
    train, valid = split_corpus(EDITED + UNCHANGED, valid_size=5, keep_ratio=1.0)

    assert len(valid) == 5
    assert len(train) == len(EDITED + UNCHANGED) - 5


def test_keep_ratio_zero_drops_unchanged_pairs_from_training_only():
    train, valid = split_corpus(EDITED + UNCHANGED, valid_size=5, keep_ratio=0.0)

    assert len(valid) == 5
    assert all(source != target for source, target in train)
    # Every edited pair is still there, apart from the ones held out.
    edited_in_valid = sum(1 for source, target in valid if source != target)
    assert len(train) == len(EDITED) - edited_in_valid


def test_validation_keeps_the_natural_clean_ratio():
    # Half of this corpus is clean. keep_ratio=0 strips every clean pair from
    # training, but validation has to keep the corpus's own mix, or its score
    # would be measured on a far more erroneous distribution.
    corpus = EDITED * 10 + UNCHANGED * 10
    train, valid = split_corpus(corpus, valid_size=200, keep_ratio=0.0, seed=5)

    assert len(valid) == 200
    valid_clean = sum(1 for source, target in valid if source == target)
    assert 70 <= valid_clean <= 130  # 50% of 200, worth ~100
    assert all(source != target for source, target in train)


def test_a_fractional_keep_ratio_keeps_about_that_share():
    train, valid = split_corpus(
        EDITED + UNCHANGED, valid_size=0, keep_ratio=0.5, seed=7
    )

    kept = train + valid
    unchanged = [(source, target) for source, target in kept if source == target]
    assert 4 <= len(unchanged) <= 16  # 20 unchanged pairs at p=0.5
    # Pairs that carry an edit are never dropped.
    assert len(kept) - len(unchanged) == len(EDITED)


def test_the_same_seed_reproduces_the_split():
    first = split_corpus(EDITED + UNCHANGED, valid_size=5, keep_ratio=0.5, seed=1)
    second = split_corpus(EDITED + UNCHANGED, valid_size=5, keep_ratio=0.5, seed=1)

    assert first == second


def test_a_different_seed_changes_the_split():
    first = split_corpus(EDITED + UNCHANGED, valid_size=5, keep_ratio=0.5, seed=1)
    second = split_corpus(EDITED + UNCHANGED, valid_size=5, keep_ratio=0.5, seed=2)

    assert first != second


def test_validation_is_the_same_fold_whatever_the_keep_ratio():
    folds = {
        tuple(split_corpus(EDITED + UNCHANGED, valid_size=10, keep_ratio=ratio)[1])
        for ratio in (0.0, 0.25, 0.5, 1.0)
    }

    assert len(folds) == 1


def test_valid_pairs_are_held_out_of_the_training_half():
    train, valid = split_corpus(EDITED, valid_size=3)

    assert len(valid) == 3
    assert len(train) == len(EDITED) - 3
    assert set(train).isdisjoint(valid)
    assert sorted(train + valid) == sorted(EDITED)


def test_zero_valid_size_keeps_everything_for_training():
    train, valid = split_corpus(EDITED, valid_size=0)

    assert valid == []
    assert sorted(train) == sorted(EDITED)


def test_reads_a_tsv_corpus(tmp_path):
    path = tmp_path / "pairs.tsv"
    path.write_text(
        "".join(f"{source}\t{target}\n" for source, target in EDITED),
        encoding="utf-8",
    )

    train, valid = split_corpus(path, valid_size=2)

    assert len(valid) == 2
    assert sorted(train + valid) == sorted(EDITED)


def test_reads_an_m2_corpus(tmp_path):
    path = tmp_path / "gold.m2"
    # span|||type|||correction|||REQUIRED|||-NONE-|||annotators, as CoNLL and
    # BEA write it.
    path.write_text(
        "S He have a car .\n"
        "A 1 2|||VERB|||has|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S She is here .\n"
        "\n"
        "S They was happy .\n"
        "A 1 2|||VERB|||were|||REQUIRED|||-NONE-|||0\n",
        encoding="utf-8",
    )

    train, valid = split_corpus(path, valid_size=1)

    assert set(train + valid) == {
        ("He have a car .", "He has a car ."),
        ("She is here .", "She is here ."),
        ("They was happy .", "They were happy ."),
    }


def test_reads_a_pair_of_parallel_files(tmp_path):
    source_path = tmp_path / "src.txt"
    target_path = tmp_path / "tgt.txt"
    source_path.write_text("He go .\nShe is here .\n", encoding="utf-8")
    target_path.write_text("He goes .\nShe is here .\n", encoding="utf-8")

    train, valid = split_corpus((source_path, target_path), valid_size=1)

    assert sorted(train + valid) == [
        ("He go .", "He goes ."),
        ("She is here .", "She is here ."),
    ]


def test_strips_pairs_and_drops_empty_ones():
    train, valid = split_corpus(
        [("  He go .  ", " He goes . "), ("", "")], valid_size=0
    )

    assert train == [("He go .", "He goes .")]
    assert valid == []


@pytest.mark.parametrize(
    "kwargs",
    [{"keep_ratio": -0.1}, {"keep_ratio": 1.5}, {"valid_size": -1}],
)
def test_rejects_out_of_range_arguments(kwargs):
    with pytest.raises(ValueError):
        split_corpus(EDITED, **kwargs)


def test_rejects_a_split_that_leaves_no_training_pairs():
    with pytest.raises(ValueError, match="valid_size"):
        split_corpus(EDITED[:2], valid_size=5)


def test_rejects_an_unknown_file_type(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("He go .,He goes .\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported corpus file"):
        split_corpus(path)


def test_split_corpus_is_exported():
    assert split_corpus is split_corpus_from_module


def test_train_tagger_takes_a_corpus_instead_of_pairs(tmp_path):
    output_dir = tmp_path / "run"

    with pytest.raises(TypeError, match="either data"):
        train_tagger(
            train=EDITED, data="pairs.tsv", output_dir=output_dir, base_model="x"
        )


def test_train_tagger_needs_pairs_or_a_corpus(tmp_path):
    with pytest.raises(TypeError, match="requires either train"):
        train_tagger(output_dir=tmp_path / "run")
