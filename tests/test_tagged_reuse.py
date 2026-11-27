"""A run reuses data/train.tagged only when the same spec wrote it."""

from __future__ import annotations

import json

from gec_tagger import train_tagger
from gec_tagger.pipeline import (
    _reusing_tagged,
    _tagged_meta_path,
    _tagged_source,
    _write_tagged_meta,
)

CORPUS_LINE = "$STARTSEPL|||SEPR$KEEP HeSEPL|||SEPR$KEEP haveSEPL|||SEPR$KEEP\n"


def _tagged_file(tmp_path):
    path = tmp_path / "train.tagged"
    path.write_text(CORPUS_LINE, encoding="utf-8")
    return path


def _source(**overrides):
    kwargs = {"seed": 42, "keep_ratio": 0.1, "skip_equal": False}
    kwargs.update(overrides)
    return _tagged_source("pairs.tsv", **kwargs)


def test_a_matching_spec_is_reused(tmp_path):
    path = _tagged_file(tmp_path)
    _write_tagged_meta(path, _source())

    assert _reusing_tagged(path, resuming=True, source=_source())


def test_a_file_without_provenance_is_rebuilt(tmp_path):
    # The case that silently trained on old pairs: a run that died before its
    # first checkpoint leaves the tagged file, and nothing says what wrote it.
    path = _tagged_file(tmp_path)

    assert not _reusing_tagged(path, resuming=True, source=_source())


def test_a_changed_keep_ratio_is_not_reused(tmp_path):
    path = _tagged_file(tmp_path)
    _write_tagged_meta(path, _source(keep_ratio=0.1))

    assert not _reusing_tagged(path, resuming=True, source=_source(keep_ratio=0.2))


def test_a_changed_corpus_is_not_reused(tmp_path):
    path = _tagged_file(tmp_path)
    _write_tagged_meta(path, _source())

    assert not _reusing_tagged(
        path, resuming=True, source=_tagged_source("other.tsv", seed=42, keep_ratio=0.1)
    )


def test_a_changed_split_is_not_reused(tmp_path):
    path = _tagged_file(tmp_path)
    source = _tagged_source("pairs.tsv", seed=42, valid_size=5_000)
    _write_tagged_meta(path, source)

    assert not _reusing_tagged(
        path, resuming=True, source=_tagged_source("pairs.tsv", seed=42, valid_size=100)
    )


def test_a_fresh_run_never_reuses(tmp_path):
    path = _tagged_file(tmp_path)
    _write_tagged_meta(path, _source())

    assert not _reusing_tagged(path, resuming=False, source=_source())


def test_an_undescribable_source_is_never_reused(tmp_path):
    path = _tagged_file(tmp_path)
    source = _tagged_source(iter([("He have .", "He has .")]), seed=42)

    assert source is None
    assert not _reusing_tagged(path, resuming=True, source=None)


def test_unwritable_provenance_removes_the_old_one(tmp_path):
    path = _tagged_file(tmp_path)
    _write_tagged_meta(path, _source())
    _write_tagged_meta(path, None)

    assert not _tagged_meta_path(path).exists()
    assert not _reusing_tagged(path, resuming=True, source=_source())


def test_a_corrupt_provenance_file_is_not_trusted(tmp_path):
    path = _tagged_file(tmp_path)
    _tagged_meta_path(path).write_text("{not json", encoding="utf-8")

    assert not _reusing_tagged(path, resuming=True, source=_source())


def _stage2_kwargs(corpus, output_dir, base):
    return {
        "data": corpus,
        "output_dir": output_dir,
        "base_model": str(base),
        "valid_size": 0,
        "epochs": 1,
        "cold_epochs": 0,
        "lr": 1e-4,
        "batch_size": 2,
        "max_length": 16,
        "device": "cpu",
        "save_strategy": "no",
        "eval_strategy": "no",
        "load_best_model_at_end": False,
        "verbose": False,
    }


def test_a_changed_corpus_retags_even_without_checkpoints(
    tmp_path, tokenizer, tiny_model
):
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    output_dir = tmp_path / "run"

    corpus = tmp_path / "pairs.tsv"
    corpus.write_text("He have a car .\tHe has a car .\n", encoding="utf-8")
    train_tagger(**_stage2_kwargs(corpus, output_dir, base))

    tagged = output_dir / "data" / "train.tagged"
    # save_strategy="no" leaves no checkpoint, which is the state that used to
    # make the next run reuse whatever pairs happened to be on disk.
    assert not list(output_dir.glob("checkpoint-*"))
    assert "car" in tagged.read_text(encoding="utf-8")

    corpus.write_text("She go home .\tShe goes home .\n", encoding="utf-8")
    train_tagger(**_stage2_kwargs(corpus, output_dir, base))

    retagged = tagged.read_text(encoding="utf-8")
    assert "home" in retagged
    assert "car" not in retagged


def test_an_unchanged_corpus_is_reused(tmp_path, tokenizer, tiny_model):
    base = tmp_path / "base"
    tiny_model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    output_dir = tmp_path / "run"

    corpus = tmp_path / "pairs.tsv"
    corpus.write_text("He have a car .\tHe has a car .\n", encoding="utf-8")
    train_tagger(**_stage2_kwargs(corpus, output_dir, base))

    tagged = output_dir / "data" / "train.tagged"
    written = tagged.stat().st_mtime_ns
    meta = json.loads(_tagged_meta_path(tagged).read_text(encoding="utf-8"))
    assert meta["source"]["spec"]["path"] == str(corpus)

    train_tagger(**_stage2_kwargs(corpus, output_dir, base))

    assert tagged.stat().st_mtime_ns == written
