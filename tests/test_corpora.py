"""split_corpus: $KEEP downsampling, seeding and the train/valid split."""

from __future__ import annotations

import pytest

from gec_tagger import resolve_dataset_source, split_corpus, train_tagger
from gec_tagger.corpora import resolve_dataset_source as resolver_from_module
from gec_tagger.corpora import split_corpus as split_corpus_from_module
from gec_tagger.pipeline import _write_tagged

# Unchanged pairs are the ones downsampling removes.
EDITED = [(f"He have {n} car .", f"He has {n} car .") for n in range(20)]
UNCHANGED = [(f"She is here {n} .", f"She is here {n} .") for n in range(20)]
# Two words inserted at one gap, which one tag per token cannot record.
UNREPRESENTABLE = ("I would open it .", "I would like to open it .")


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

    with pytest.raises(ValueError, match="unsupported dataset file"):
        split_corpus(path)


def test_split_corpus_is_exported():
    assert split_corpus is split_corpus_from_module


def _write_tsv(path, pairs):
    path.write_text(
        "".join(f"{source}\t{target}\n" for source, target in pairs), encoding="utf-8"
    )
    return path


def test_the_resolver_is_exported():
    assert resolve_dataset_source is resolver_from_module


def test_resolver_detects_a_tsv_file(tmp_path):
    path = _write_tsv(tmp_path / "pairs.tsv", EDITED[:2])

    assert list(resolve_dataset_source(path)) == EDITED[:2]


def test_resolver_reads_a_txt_file_as_two_columns(tmp_path):
    path = _write_tsv(tmp_path / "pairs.txt", EDITED[:2])

    assert list(resolve_dataset_source(str(path))) == EDITED[:2]


def test_resolver_detects_an_m2_file(tmp_path):
    path = tmp_path / "gold.m2"
    path.write_text(
        "S He have a car .\n"
        "A 1 2|||VERB|||has|||REQUIRED|||-NONE-|||0\n"
        "\n"
        "S She is here .\n",
        encoding="utf-8",
    )

    assert list(resolve_dataset_source(path)) == [
        ("He have a car .", "He has a car ."),
        ("She is here .", "She is here ."),
    ]


def test_resolver_m2_mapping_can_pick_an_annotator(tmp_path):
    path = tmp_path / "multi.m2"
    path.write_text(
        "S He have a car .\n"
        "A 1 2|||VERB|||has|||REQUIRED|||-NONE-|||0\n"
        "A 1 2|||VERB|||had|||REQUIRED|||-NONE-|||1\n",
        encoding="utf-8",
    )

    assert list(resolve_dataset_source(path)) == [("He have a car .", "He has a car .")]
    assert list(resolve_dataset_source({"path": path, "annotator": 1})) == [
        ("He have a car .", "He had a car .")
    ]


def test_resolver_reads_parallel_files_from_a_mapping(tmp_path):
    source_path = tmp_path / "src.txt"
    target_path = tmp_path / "tgt.txt"
    source_path.write_text("He go .\n", encoding="utf-8")
    target_path.write_text("He goes .\n", encoding="utf-8")

    assert list(
        resolve_dataset_source({"src_path": source_path, "tgt_path": target_path})
    ) == [("He go .", "He goes .")]


def test_resolver_blends_a_list_in_the_order_given(tmp_path):
    first = _write_tsv(tmp_path / "first.tsv", EDITED[:2])
    second = _write_tsv(tmp_path / "second.tsv", UNCHANGED[:2])

    assert list(resolve_dataset_source([first, {"path": second}])) == (
        EDITED[:2] + UNCHANGED[:2]
    )


def test_resolver_uses_an_iterable_of_pairs_as_it_is():
    assert list(resolve_dataset_source(iter(EDITED[:3]))) == EDITED[:3]
    assert list(resolve_dataset_source(EDITED[:3])) == EDITED[:3]


def test_resolver_downsamples_only_the_dataset_that_asks(tmp_path):
    clean = _write_tsv(tmp_path / "clean.tsv", UNCHANGED)
    edited = _write_tsv(tmp_path / "edited.tsv", EDITED)

    kept = list(
        resolve_dataset_source([{"path": clean, "keep_ratio": 0.0}, edited], seed=0)
    )

    # The clean file is gone. The one without a ratio kept everything.
    assert kept == EDITED


def test_resolver_default_keep_ratio_reaches_sources_without_one(tmp_path):
    clean = _write_tsv(tmp_path / "clean.tsv", UNCHANGED)

    assert list(resolve_dataset_source(clean, default_keep_ratio=0.0)) == []
    assert list(resolve_dataset_source({"path": clean}, default_keep_ratio=0.0)) == []
    # An explicit ratio in the mapping still wins over the default.
    assert len(list(resolve_dataset_source({"path": clean, "keep_ratio": 1.0}))) == len(
        UNCHANGED
    )


def test_resolver_keeps_about_the_share_its_ratio_asks_for(tmp_path):
    clean = _write_tsv(tmp_path / "clean.tsv", UNCHANGED * 5)  # 100 clean pairs

    kept = list(resolve_dataset_source({"path": clean, "keep_ratio": 0.25}, seed=3))

    assert 10 <= len(kept) <= 40
    assert all(source == target for source, target in kept)


def test_resolver_seed_makes_the_draw_reproducible(tmp_path):
    clean = _write_tsv(tmp_path / "clean.tsv", UNCHANGED * 5)
    spec = {"path": clean, "keep_ratio": 0.5}

    assert list(resolve_dataset_source(spec, seed=7)) == list(
        resolve_dataset_source(spec, seed=7)
    )
    assert list(resolve_dataset_source(spec, seed=7)) != list(
        resolve_dataset_source(spec, seed=8)
    )


def test_resolver_rejects_an_unknown_file_type(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("He go .,He goes .\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported dataset file"):
        list(resolve_dataset_source(path))


def test_resolver_rejects_an_unknown_dataset_setting(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset setting"):
        list(resolve_dataset_source({"path": tmp_path / "x.tsv", "keep_ratios": 0.5}))


def test_resolver_rejects_a_mapping_without_a_source():
    with pytest.raises(ValueError, match="needs 'path'"):
        list(resolve_dataset_source({"keep_ratio": 0.5}))


def test_resolver_rejects_half_a_pair_of_parallel_files(tmp_path):
    with pytest.raises(ValueError, match="both src_path and tgt_path"):
        list(resolve_dataset_source({"src_path": tmp_path / "src.txt"}))


@pytest.mark.parametrize("keep_ratio", [-0.1, 1.5])
def test_resolver_rejects_an_out_of_range_dataset_ratio(keep_ratio, tmp_path):
    with pytest.raises(ValueError, match="keep_ratio"):
        list(
            resolve_dataset_source(
                {"path": tmp_path / "x.tsv", "keep_ratio": keep_ratio}
            )
        )


def test_split_blends_sources_with_their_own_keep_ratios(tmp_path):
    clean = _write_tsv(tmp_path / "clean.tsv", UNCHANGED)
    edited = _write_tsv(tmp_path / "edited.tsv", EDITED)

    train, valid = split_corpus(
        [{"path": clean, "keep_ratio": 0.0}, edited], valid_size=10, seed=4
    )

    # Validation is a natural slice of the blend, so it holds both sources.
    assert any(source == target for source, target in valid)
    assert any(source != target for source, target in valid)
    # Only the clean source was asked to downsample, and only in training, so
    # every edited pair that dev did not take is still there.
    assert all(source != target for source, target in train)
    edited_in_valid = [pair for pair in valid if pair[0] != pair[1]]
    assert sorted(train + edited_in_valid) == sorted(EDITED)


def test_split_of_a_blend_keeps_the_fold_whatever_the_ratios(tmp_path):
    clean = _write_tsv(tmp_path / "clean.tsv", UNCHANGED)
    edited = _write_tsv(tmp_path / "edited.tsv", EDITED)

    fold = split_corpus([clean, edited], valid_size=10, keep_ratio=1.0, seed=2)[1]
    for ratio in (0.0, 0.25):
        _, valid = split_corpus(
            [clean, edited], valid_size=10, keep_ratio=ratio, seed=2
        )
        assert valid == fold


def test_write_tagged_drops_pairs_the_tags_cannot_reproduce(tmp_path):
    path = tmp_path / "train.tagged"

    counts = _write_tagged([EDITED[0], UNREPRESENTABLE], path, skip_equal=False)

    assert counts.kept == 1
    assert counts.rejected == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_write_tagged_keeps_them_for_validation(tmp_path):
    path = tmp_path / "valid.tagged"

    counts = _write_tagged(
        [EDITED[0], UNREPRESENTABLE], path, skip_equal=False, verify=False
    )

    assert counts.kept == 2
    assert counts.lossy == 1
    assert counts.rejected == 0
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_train_tagger_takes_a_corpus_instead_of_pairs(tmp_path):
    output_dir = tmp_path / "run"

    with pytest.raises(TypeError, match="either data"):
        train_tagger(
            train=EDITED, data="pairs.tsv", output_dir=output_dir, base_model="x"
        )


def test_train_tagger_needs_pairs_or_a_corpus(tmp_path):
    with pytest.raises(TypeError, match="requires either train"):
        train_tagger(output_dir=tmp_path / "run")
