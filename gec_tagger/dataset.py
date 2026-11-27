from __future__ import annotations

import os
import pickle
import tempfile
from collections import Counter
from pathlib import Path
from typing import cast

import torch
from rich.console import Console
from rich.progress import track
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from .vocab import VocabConfig

#: Written next to "<corpus>.tagged" once the subword alignment is built, so a
#: restart loads tensors instead of tokenizing the whole corpus again.
CACHE_SUFFIX = ".aligned.pt"
_CACHE_VERSION = 1

# The three detection labels, as local codes the cache can store in a byte.
# encode_labels() maps them to the vocabulary's ids, like string labels were.
_D_TAGS = ("<PAD>", "$CORRECT", "$INCORRECT")
_PAD_CODE, _CORRECT_CODE, _INCORRECT_CODE = 0, 1, 2


class TaggerDataset(Dataset):
    """Items hold input_ids, attention_mask, labels, d_labels and word_masks
    (1 at the first subword of each word).

    labels are ids into tag_table until encode_labels() maps them to the
    vocabulary's label ids. The d_labels are the config's detection ids. Pass
    input_ids/attention_mask to reuse an earlier tokenization.
    """

    def __init__(
        self,
        srcs: list[list[str]],
        tag_table: list[str],
        labels: torch.Tensor,
        d_label_ids: torch.Tensor,
        word_masks: torch.Tensor,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        assert len(srcs) == len(labels) == len(d_label_ids) == len(word_masks), (
            "All input lists must have the same length."
        )
        self.srcs = srcs
        self.tag_table = tag_table
        self.labels = labels
        self.d_label_ids = d_label_ids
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
            "labels": self.labels[idx].long(),
            "d_labels": self.d_label_ids[idx].long(),
            "word_masks": self.word_masks[idx].long(),
        }

    def encode_labels(self, vocab: VocabConfig) -> None:
        if self._encoded:
            # A second mapping stays in range and would train on scrambled
            # labels, so refuse instead of letting a caller discover it later.
            raise RuntimeError(
                "encode_labels() has already mapped this dataset's labels; "
                "load the dataset again instead of encoding it twice"
            )

        oov_id = vocab.label2id["<OOV>"]
        mapping = torch.tensor(
            [vocab.label2id.get(tag, oov_id) for tag in self.tag_table],
            dtype=torch.long,
        )
        self.labels = mapping[self.labels.long()]
        d_mapping = torch.tensor(
            [vocab.d_label2id[tag] for tag in _D_TAGS], dtype=torch.long
        )
        self.d_label_ids = d_mapping[self.d_label_ids.long()]
        self.id2label = {label_id: label for label, label_id in vocab.label2id.items()}
        self._encoded = True

    def gold_tags(self, idx: int) -> tuple[list[str], list[str]]:
        """Source tokens (with the leading $START) and the gold tag at each
        word position. Truncation leaves srcs longer than the supervised
        positions, so the tokens are cut to match the tags."""
        assert self._encoded and self.id2label is not None, (
            "Call encode_labels(vocab) before reading gold tags."
        )
        positions = self.word_masks[idx].nonzero(as_tuple=True)[0]
        tags = [self.id2label[int(self.labels[idx, pos])] for pos in positions]
        return self.srcs[idx][: len(tags)], tags

    def label_frequencies(
        self,
        exclude: list[str] | None = None,
    ) -> tuple[Counter, Counter]:
        """Count tags over tag_table ids. Must run before encode_labels()."""
        assert not self._encoded, (
            "label_frequencies() must be called before encode_labels() "
            "since it operates on string labels."
        )
        excluded = set(exclude or [])
        label_counts = torch.bincount(
            self.labels.reshape(-1).long(), minlength=len(self.tag_table)
        )
        d_counts = torch.bincount(
            self.d_label_ids.reshape(-1).long(), minlength=len(_D_TAGS)
        )
        frequencies = Counter(
            {
                tag: int(count)
                for tag, count in zip(self.tag_table, label_counts.tolist())
                if count and tag not in excluded
            }
        )
        d_frequencies = Counter(
            {
                tag: int(count)
                for tag, count in zip(_D_TAGS, d_counts.tolist())
                if count and tag not in excluded
            }
        )
        return frequencies, d_frequencies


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
    list[str],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Put each word's tag on its first subword. Later subwords, specials and
    padding get pad_tag with word_mask 0.

    Returns (tag_table, label_ids, d_label_ids, word_masks, input_ids,
    attention_mask). The d_label_ids are local codes that encode_labels() maps to
    the vocabulary. lazy=True drops the token ids to keep big corpora out of
    memory and tokenizes each item as it is read.
    """
    tag_table: list[str] = []
    tag_ids: dict[str, int] = {}

    def tag_id(tag: str) -> int:
        if tag not in tag_ids:
            tag_ids[tag] = len(tag_table)
            tag_table.append(tag)
        return tag_ids[tag]

    pad_id = tag_id(pad_tag)
    # Registered up front so the table starts with the reserved tags in a
    # stable order, which keeps cache files comparable across runs.
    tag_id(keep_tag)
    tag_id(correct_tag)
    tag_id(incorrect_tag)

    n_items = len(srcs)
    labels = torch.full((n_items, max_length), pad_id, dtype=torch.int32)
    d_labels = torch.full((n_items, max_length), _PAD_CODE, dtype=torch.uint8)
    word_masks = torch.zeros((n_items, max_length), dtype=torch.uint8)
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

        batch_labels: list[list[int]] = []
        batch_d_labels: list[list[int]] = []
        batch_masks: list[list[int]] = []
        for i, wlabels in enumerate(batch_wlabels):
            row = [pad_id] * max_length
            d_row = [_PAD_CODE] * max_length
            mask_row = [0] * max_length
            previous_word_idx = None
            seen_word = False

            for position, word_idx in enumerate(encoded.word_ids(i)):
                if word_idx is None:
                    # The trailing [SEP] and every padding slot follow the
                    # words, so there is nothing left to write.
                    if seen_word:
                        break
                    continue
                seen_word = True
                if word_idx != previous_word_idx:
                    tag = wlabels[word_idx]
                    row[position] = tag_id(tag)
                    d_row[position] = (
                        _CORRECT_CODE if tag == keep_tag else _INCORRECT_CODE
                    )
                    mask_row[position] = 1
                previous_word_idx = word_idx

            batch_labels.append(row)
            batch_d_labels.append(d_row)
            batch_masks.append(mask_row)

        batch_end = batch_start + len(batch_labels)
        labels[batch_start:batch_end] = torch.tensor(
            batch_labels, dtype=torch.int32
        )
        d_labels[batch_start:batch_end] = torch.tensor(
            batch_d_labels, dtype=torch.uint8
        )
        word_masks[batch_start:batch_end] = torch.tensor(
            batch_masks, dtype=torch.uint8
        )

        if not lazy:
            input_ids_batches.append(cast(torch.Tensor, encoded["input_ids"]))
            attention_mask_batches.append(cast(torch.Tensor, encoded["attention_mask"]))

    if lazy:
        return tag_table, labels, d_labels, word_masks, None, None

    if input_ids_batches:
        input_ids = torch.cat(input_ids_batches, dim=0)
        attention_mask = torch.cat(attention_mask_batches, dim=0)
    else:
        input_ids = torch.empty((0, max_length), dtype=torch.long)
        attention_mask = torch.empty((0, max_length), dtype=torch.long)

    return tag_table, labels, d_labels, word_masks, input_ids, attention_mask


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


def _cache_key(
    path: Path, tokenizer: PreTrainedTokenizerBase, max_length: int, lazy: bool
) -> dict:
    stat = path.stat()
    return {
        "version": _CACHE_VERSION,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "tokenizer": getattr(tokenizer, "name_or_path", "")
        or type(tokenizer).__name__,
        "tokenizer_size": len(tokenizer),
        "max_length": max_length,
        "lazy": lazy,
    }


def _read_cache(cache_path: Path, key: dict):
    if not cache_path.is_file():
        return None
    try:
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError):
        return None
    if not isinstance(payload, dict) or payload.get("key") != key:
        return None
    try:
        srcs = [line.split() for line in payload["srcs"].split("\n")]
        labels = payload["labels"]
        if len(srcs) != len(labels):
            return None
        return (
            payload["tag_table"],
            labels,
            payload["d_labels"],
            payload["word_masks"],
            payload["input_ids"],
            payload["attention_mask"],
            srcs,
        )
    except (KeyError, AttributeError, TypeError):
        return None


def _write_cache(
    cache_path: Path,
    key: dict,
    tag_table: list[str],
    labels: torch.Tensor,
    d_labels: torch.Tensor,
    word_masks: torch.Tensor,
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    srcs: list[list[str]],
) -> None:
    """Write through a temp file, so an interrupted run leaves no half cache.

    A cache that cannot be written is not an error.
    """
    payload = {
        "key": key,
        "tag_table": tag_table,
        "labels": labels,
        "d_labels": d_labels,
        "word_masks": word_masks,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "srcs": "\n".join(" ".join(tokens) for tokens in srcs),
    }
    try:
        handle, tmp_name = tempfile.mkstemp(
            dir=cache_path.parent, prefix=cache_path.name + ".", suffix=".tmp"
        )
    except OSError:
        return
    os.close(handle)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)


def load_dataset(
    path: str | Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
    batch_size: int = 50_000,
    lazy: bool = False,
    cache: bool = True,
) -> TaggerDataset:
    """Load a tagger-format file and align it to subwords.

    cache=True reuses the alignment written next to the file by an earlier
    run, as long as the corpus, the tokenizer, max_length and lazy are
    unchanged.
    """
    path = Path(path)
    cache_path = path.with_name(path.name + CACHE_SUFFIX)
    key = _cache_key(path, tokenizer, max_length, lazy) if cache else None

    if key is not None:
        cached = _read_cache(cache_path, key)
        if cached is not None:
            tag_table, labels, d_labels, word_masks, input_ids, attention_mask, srcs = cached
            print(f"· Using cached alignment: {cache_path.name}")
            return TaggerDataset(
                srcs=srcs,
                tag_table=tag_table,
                labels=labels,
                d_label_ids=d_labels,
                word_masks=word_masks,
                tokenizer=tokenizer,
                max_length=max_length,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

    srcs, word_labels = load_tagger_file(path)
    tag_table, labels, d_labels, word_masks, input_ids, attention_mask = (
        align_labels_to_subwords(
            srcs,
            word_labels,
            tokenizer=tokenizer,
            max_length=max_length,
            batch_size=batch_size,
            lazy=lazy,
        )
    )
    if key is not None:
        _write_cache(
            cache_path,
            key,
            tag_table,
            labels,
            d_labels,
            word_masks,
            input_ids,
            attention_mask,
            srcs,
        )
    return TaggerDataset(
        srcs=srcs,
        tag_table=tag_table,
        labels=labels,
        d_label_ids=d_labels,
        word_masks=word_masks,
        tokenizer=tokenizer,
        max_length=max_length,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
