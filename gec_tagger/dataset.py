from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import cast

import torch
from rich.console import Console
from rich.progress import track
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from .vocab import VocabConfig


class TaggerDataset(Dataset):
    """Items hold input_ids, attention_mask, labels, d_labels and word_masks
    (1 at the first subword of each word). Labels stay strings until
    encode_labels() is called.

    Pass input_ids/attention_mask to reuse an earlier tokenization. Without
    them every item is tokenized on the fly.

    gold_tags() recovers string tags after encoding and keeps the id-to-tag
    map instead of a second copy of the labels.
    """

    def __init__(
        self,
        srcs: list[list[str]],
        labels: list[list[str]],
        d_labels: list[list[str]],
        word_masks: list[list[int]],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        assert len(srcs) == len(labels) == len(d_labels) == len(word_masks), (
            "All input lists must have the same length."
        )
        self.srcs = srcs
        self.labels = labels
        self.d_labels = d_labels
        self.word_masks = word_masks
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.id2label: dict[int, str] | None = None
        self._encoded = False

    def __len__(self) -> int:
        return len(self.srcs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        assert self._encoded, "Call encode_labels(vocab) before iterating the dataset."
        if self.input_ids is not None and self.attention_mask is not None:
            input_ids = self.input_ids[idx]
            attention_mask = self.attention_mask[idx]
        else:
            encoded = self.tokenizer(
                self.srcs[idx],
                return_tensors="pt",
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                is_split_into_words=True,
            )
            input_ids = cast(torch.Tensor, encoded["input_ids"]).squeeze(0)
            attention_mask = cast(torch.Tensor, encoded["attention_mask"]).squeeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(self.labels[idx]),
            "d_labels": torch.tensor(self.d_labels[idx]),
            "word_masks": torch.tensor(self.word_masks[idx]),
        }

    def encode_labels(self, vocab: VocabConfig) -> None:
        oov_id = vocab.label2id["<OOV>"]
        self.labels = [
            [vocab.label2id.get(str(label), oov_id) for label in seq]
            for seq in self.labels
        ]
        self.d_labels = [
            [vocab.d_label2id[str(label)] for label in seq] for seq in self.d_labels
        ]
        self.id2label = {label_id: label for label, label_id in vocab.label2id.items()}
        self._encoded = True

    def gold_tags(self, idx: int) -> tuple[list[str], list[str]]:
        """Source tokens (with the leading $START) and the gold tag at each
        word position. Truncation leaves srcs longer than the supervised
        positions, so the tokens are cut to match the tags."""
        assert self._encoded and self.id2label is not None, (
            "Call encode_labels(vocab) before reading gold tags."
        )
        positions = [i for i, mask in enumerate(self.word_masks[idx]) if mask]
        tags = [self.id2label[int(self.labels[idx][pos])] for pos in positions]
        return self.srcs[idx][: len(tags)], tags

    def label_frequencies(
        self,
        exclude: list[str] | None = None,
    ) -> tuple[Counter, Counter]:
        """Count tags over the string labels. Must run before encode_labels()."""
        assert not self._encoded, (
            "label_frequencies() must be called before encode_labels() "
            "since it operates on string labels."
        )
        excluded = set(exclude or [])
        flat_labels = [
            label for seq in self.labels for label in seq if label not in excluded
        ]
        flat_d = [
            label for seq in self.d_labels for label in seq if label not in excluded
        ]
        return Counter(flat_labels), Counter(flat_d)


def align_labels_to_subwords(
    srcs: list[list[str]],
    word_labels: list[list[str]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
    batch_size: int = 50_000,
    keep_tag: str = "$KEEP",
    correct_tag: str = "$CORRECT",
    incorrect_tag: str = "$INCORRECT",
    pad_tag: str = "<PAD>",
    lazy: bool = False,
) -> tuple[
    list[list[str]],
    list[list[str]],
    list[list[int]],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Put each word's tag on its first subword. Later subwords, specials and
    padding get pad_tag with word_mask 0.

    Returns (d_labels, labels, word_masks, input_ids, attention_mask). The ids
    are kept so the dataset doesn't tokenize again. lazy=True drops them to
    keep large corpora out of memory and tokenizes each item when it is read.
    """
    d_labels_out: list[list[str]] = []
    labels_out: list[list[str]] = []
    word_masks_out: list[list[int]] = []
    input_ids_batches: list[torch.Tensor] = []
    attention_mask_batches: list[torch.Tensor] = []

    console = Console(highlight=False)
    for batch_start in track(
        range(0, len(srcs), batch_size),
        description="aligning subwords",
        console=console,
        transient=True,
        disable=not console.is_terminal,
    ):
        batch_srcs = srcs[batch_start : batch_start + batch_size]
        batch_wlabels = word_labels[batch_start : batch_start + batch_size]

        encoded = tokenizer(
            batch_srcs,
            max_length=max_length,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            is_split_into_words=True,
        )

        for i, wlabels in enumerate(batch_wlabels):
            labels: list[str] = []
            d_labels: list[str] = []
            word_mask: list[int] = []
            prev_word_idx = None

            for word_idx in encoded.word_ids(i):
                if word_idx is None:
                    labels.append(pad_tag)
                    d_labels.append(pad_tag)
                    word_mask.append(0)
                elif word_idx != prev_word_idx:
                    tag = wlabels[word_idx]
                    labels.append(tag)
                    d_labels.append(incorrect_tag if tag != keep_tag else correct_tag)
                    word_mask.append(1)
                else:
                    labels.append(pad_tag)
                    d_labels.append(pad_tag)
                    word_mask.append(0)

                prev_word_idx = word_idx

            labels_out.append(labels)
            d_labels_out.append(d_labels)
            word_masks_out.append(word_mask)

        if not lazy:
            input_ids_batches.append(cast(torch.Tensor, encoded["input_ids"]))
            attention_mask_batches.append(cast(torch.Tensor, encoded["attention_mask"]))

    if lazy:
        return d_labels_out, labels_out, word_masks_out, None, None

    if input_ids_batches:
        input_ids = torch.cat(input_ids_batches, dim=0)
        attention_mask = torch.cat(attention_mask_batches, dim=0)
    else:
        input_ids = torch.empty((0, max_length), dtype=torch.long)
        attention_mask = torch.empty((0, max_length), dtype=torch.long)

    return d_labels_out, labels_out, word_masks_out, input_ids, attention_mask


def load_tagger_file(
    path: str | Path,
    delimiter: str = "SEPL|||SEPR",
    secondary_delimiter: str = "SEPL__SEPR",
) -> tuple[list[list[str]], list[list[str]]]:
    """Parse 'tokenSEPL|||SEPRtag' lines. When a token carries several tags
    (SEPL__SEPR), only the first is returned."""
    srcs: list[list[str]] = []
    word_labels: list[list[str]] = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            pairs = line.strip().split()
            tokens = [p.split(delimiter)[0] for p in pairs]
            tags = [p.split(delimiter)[1].split(secondary_delimiter)[0] for p in pairs]
            srcs.append(tokens)
            word_labels.append(tags)

    return srcs, word_labels


def load_dataset(
    path: str | Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
    batch_size: int = 50_000,
    lazy: bool = False,
) -> TaggerDataset:
    """Load a tagger-format file and align it to subwords.

    lazy=True aligns the labels without keeping the tokenized tensors, at the
    cost of tokenizing every item again during training.
    """
    srcs, word_labels = load_tagger_file(path)
    d_labels, labels, word_masks, input_ids, attention_mask = align_labels_to_subwords(
        srcs,
        word_labels,
        tokenizer=tokenizer,
        max_length=max_length,
        batch_size=batch_size,
        lazy=lazy,
    )
    return TaggerDataset(
        srcs=srcs,
        labels=labels,
        d_labels=d_labels,
        word_masks=word_masks,
        tokenizer=tokenizer,
        max_length=max_length,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
