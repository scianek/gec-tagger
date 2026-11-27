"""The aligned-dataset cache: reuse, invalidation and label encoding."""

from __future__ import annotations

import pytest
import torch

from gec_tagger import dataset as dataset_module
from gec_tagger.dataset import CACHE_SUFFIX, load_dataset
from gec_tagger.vocab import build_vocab_from_frequencies

CORPUS = [
    (
        "$STARTSEPL|||SEPR$KEEP HeSEPL|||SEPR$KEEP haveSEPL|||SEPR$REPLACE_has"
        " aSEPL|||SEPR$KEEP carSEPL|||SEPR$KEEP .SEPL|||SEPR$KEEP"
    ),
    (
        "$STARTSEPL|||SEPR$KEEP SheSEPL|||SEPR$KEEP goSEPL|||SEPR$REPLACE_goes"
        " toSEPL|||SEPR$KEEP schoolSEPL|||SEPR$KEEP .SEPL|||SEPR$KEEP"
    ),
]


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "train.tagged"
    path.write_text("\n".join(CORPUS) + "\n", encoding="utf-8")
    return path


def cache_path(corpus):
    return corpus.with_name(corpus.name + CACHE_SUFFIX)


def test_aligned_dataset_is_cached_and_reused(corpus, tokenizer, monkeypatch):
    first = load_dataset(corpus, tokenizer, max_length=16)
    assert cache_path(corpus).is_file()

    def fail(*args, **kwargs):
        raise AssertionError("a cache hit must not re-read the corpus")

    monkeypatch.setattr(dataset_module, "load_tagger_file", fail)
    second = load_dataset(corpus, tokenizer, max_length=16)

    assert second.srcs == first.srcs
    assert torch.equal(second.labels, first.labels)
    assert torch.equal(second.d_label_ids, first.d_label_ids)
    assert torch.equal(second.word_masks, first.word_masks)


def test_cache_is_invalidated_by_max_length(corpus, tokenizer):
    short = load_dataset(corpus, tokenizer, max_length=16)
    assert short.labels.shape == (len(CORPUS), 16)

    longer = load_dataset(corpus, tokenizer, max_length=24)
    assert longer.labels.shape == (len(CORPUS), 24)


def test_cache_can_be_turned_off(corpus, tokenizer, tmp_path):
    load_dataset(corpus, tokenizer, max_length=16, cache=False)
    assert not cache_path(corpus).exists()


def test_corrupt_cache_is_rebuilt(corpus, tokenizer):
    load_dataset(corpus, tokenizer, max_length=16)
    cache_path(corpus).write_bytes(b"not a torch file")

    rebuilt = load_dataset(corpus, tokenizer, max_length=16)
    assert len(rebuilt) == len(CORPUS)


def test_encoded_labels_and_gold_tags(corpus, tokenizer):
    dataset = load_dataset(corpus, tokenizer, max_length=16)

    frequencies, d_frequencies = dataset.label_frequencies()
    assert frequencies["$REPLACE_has"] == 1
    assert d_frequencies["$INCORRECT"] == 2

    vocab = build_vocab_from_frequencies(frequencies, max_labels=100)
    dataset.encode_labels(vocab)

    tokens, tags = dataset.gold_tags(0)
    assert tokens[0] == "$START"
    assert tags[0] == "$KEEP"
    # One tag per surviving word, not one per padded slot.
    assert len(tags) == len(tokens)

    item = dataset[0]
    assert item["labels"].shape == (16,)
    assert item["d_labels"].shape == (16,)
    positions = item["word_masks"].nonzero(as_tuple=True)[0]
    assert len(positions) == len(tokens)
    # The leading specials are padding. The first word slot carries $KEEP.
    assert item["labels"][positions[0]].item() == vocab.label2id["$KEEP"]


def test_labels_cannot_be_encoded_twice(corpus, tokenizer):
    dataset = load_dataset(corpus, tokenizer, max_length=16)
    frequencies, _ = dataset.label_frequencies()
    vocab = build_vocab_from_frequencies(frequencies, max_labels=100)
    dataset.encode_labels(vocab)

    # A second pass would remap ids that are already vocabulary ids, which
    # stays in range and only shows up as labels that no longer match the text.
    with pytest.raises(RuntimeError, match="already mapped"):
        dataset.encode_labels(vocab)
