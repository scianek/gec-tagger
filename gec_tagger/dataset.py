from __future__ import annotations

import os
import pickle
import tempfile
from collections import Counter
from collections.abc import Iterable
from functools import partial
from itertools import pairwise
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from rich.console import Console
from rich.progress import track
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from .parallel import map_chunks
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


_AlignedBatch = tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]


def _align_batch(
    chunk: tuple[list[list[str]], list[list[str]]],
    *,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    lazy: bool,
    tags: tuple[str, str, str, str],
) -> _AlignedBatch:
    """Label one batch, numbering its tags locally.

    The reserved tags are registered first so the merged table keeps a stable
    order across runs and cache files.
    """
    srcs, word_labels = chunk
    keep_tag, correct_tag, incorrect_tag, pad_tag = tags

    tag_table: list[str] = []
    tag_ids: dict[str, int] = {}

    def tag_id(tag: str) -> int:
        if tag not in tag_ids:
            tag_ids[tag] = len(tag_table)
            tag_table.append(tag)
        return tag_ids[tag]

    pad_id = tag_id(pad_tag)
    tag_id(keep_tag)
    tag_id(correct_tag)
    tag_id(incorrect_tag)

    encoded = tokenizer(
        srcs,
        max_length=max_length,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        is_split_into_words=True,
    )

    labels = np.full((len(word_labels), max_length), pad_id, dtype=np.int32)
    d_labels = np.full((len(word_labels), max_length), _PAD_CODE, dtype=np.uint8)
    word_masks = np.zeros((len(word_labels), max_length), dtype=np.uint8)

    for i, wlabels in enumerate(word_labels):
        previous_word_idx = None
        seen_word = False

        for position, word_idx in enumerate(encoded.word_ids(i)):
            if word_idx is None:
                # The trailing [SEP] and every padding slot follow the words,
                # so there is nothing left to write.
                if seen_word:
                    break
                continue
            seen_word = True
            if word_idx != previous_word_idx:
                tag = wlabels[word_idx]
                labels[i, position] = tag_id(tag)
                d_labels[i, position] = (
                    _CORRECT_CODE if tag == keep_tag else _INCORRECT_CODE
                )
                word_masks[i, position] = 1
            previous_word_idx = word_idx

    if lazy:
        return tag_table, labels, d_labels, word_masks, None, None
    return (
        tag_table,
        labels,
        d_labels,
        word_masks,
        cast(np.ndarray, encoded["input_ids"]),
        cast(np.ndarray, encoded["attention_mask"]),
    )


#: The corpus the alignment pool forks with, so nothing larger than a slice
#: bound has to go through a pipe.
_ALIGN_STATE: dict[str, Any] = {}


def _align_range(bounds: tuple[int, int]) -> _AlignedBatch:
    """Label one slice of the corpus this process was forked with."""
    start, stop = bounds
    return _align_batch(
        (_ALIGN_STATE["srcs"][start:stop], _ALIGN_STATE["word_labels"][start:stop]),
        tokenizer=_ALIGN_STATE["tokenizer"],
        max_length=_ALIGN_STATE["max_length"],
        lazy=_ALIGN_STATE["lazy"],
        tags=_ALIGN_STATE["tags"],
    )


def _merge_aligned(
    batches: Iterable[_AlignedBatch],
    n_items: int,
    max_length: int,
    lazy: bool,
    n_batches: int,
) -> tuple[
    list[str],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Copy batch-local alignments into corpus-wide tensors."""
    labels = torch.zeros((n_items, max_length), dtype=torch.int32)
    d_labels = torch.zeros((n_items, max_length), dtype=torch.uint8)
    word_masks = torch.zeros((n_items, max_length), dtype=torch.uint8)

    console = Console(highlight=False)
    tag_table: list[str] = []
    tag_ids: dict[str, int] = {}
    input_ids_batches: list[np.ndarray] = []
    attention_mask_batches: list[np.ndarray] = []
    batch_start = 0

    for aligned in track(
        batches,
        total=n_batches,
        description="aligning subwords",
        console=console,
        transient=True,
        disable=not console.is_terminal,
    ):
        local_table, local_labels, local_d_labels, local_masks, local_ids, local_attn = (
            aligned
        )

        # Each batch numbers its own tags. Merging in input order gives the
        # corpus-wide table without depending on which worker finishes first.
        remap = np.empty(len(local_table), dtype=np.int32)
        for local_id, tag in enumerate(local_table):
            global_id = tag_ids.get(tag)
            if global_id is None:
                global_id = len(tag_table)
                tag_ids[tag] = global_id
                tag_table.append(tag)
            remap[local_id] = global_id

        batch_end = batch_start + len(local_labels)
        labels[batch_start:batch_end] = torch.from_numpy(remap[local_labels])
        d_labels[batch_start:batch_end] = torch.from_numpy(local_d_labels)
        word_masks[batch_start:batch_end] = torch.from_numpy(local_masks)
        batch_start = batch_end

        if local_ids is not None and local_attn is not None:
            input_ids_batches.append(local_ids)
            attention_mask_batches.append(local_attn)

    if lazy:
        return tag_table, labels, d_labels, word_masks, None, None

    if input_ids_batches:
        input_ids = torch.from_numpy(np.concatenate(input_ids_batches, axis=0))
        attention_mask = torch.from_numpy(
            np.concatenate(attention_mask_batches, axis=0)
        )
    else:
        input_ids = torch.empty((0, max_length), dtype=torch.long)
        attention_mask = torch.empty((0, max_length), dtype=torch.long)

    return tag_table, labels, d_labels, word_masks, input_ids, attention_mask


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
    n_items = len(srcs)
    ranges = [
        (start, min(start + batch_size, n_items))
        for start in range(0, n_items, batch_size)
    ]
    tags = (keep_tag, correct_tag, incorrect_tag, pad_tag)

    # Forking lets the workers read their slice from inherited memory. Sending
    # the word lists through a pipe costs more than the labelling itself.
    if len(ranges) > 1 and "fork" in get_all_start_methods():
        _ALIGN_STATE.update(
            srcs=srcs,
            word_labels=word_labels,
            tokenizer=tokenizer,
            max_length=max_length,
            lazy=lazy,
            tags=tags,
        )
        pool = get_context("fork").Pool(min(len(ranges), os.cpu_count() or 1))
        try:
            aligned = pool.imap(_align_range, ranges, chunksize=1)
            return _merge_aligned(aligned, n_items, max_length, lazy, len(ranges))
        finally:
            pool.close()
            pool.join()
            _ALIGN_STATE.clear()

    chunks = [(srcs[start:stop], word_labels[start:stop]) for start, stop in ranges]
    align_batch = partial(
        _align_batch,
        tokenizer=tokenizer,
        max_length=max_length,
        lazy=lazy,
        tags=tags,
    )
    return _merge_aligned(
        map_chunks(align_batch, chunks), n_items, max_length, lazy, len(chunks)
    )


#: Files smaller than this stay in one chunk. The pool would cost more than
#: it saves.
_PARSE_CHUNK_BYTES = 8 << 20


def _parse_lines(
    task: tuple[str, int, int, str, str],
) -> tuple[list[list[str]], list[list[str]]]:
    """Parse the lines in one byte range of a tagged file."""
    path, start, stop, delimiter, secondary_delimiter = task
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(stop - start)

    srcs: list[list[str]] = []
    word_labels: list[list[str]] = []
    for line in data.decode("utf-8").splitlines():
        pairs = line.strip().split()
        tokens = [p.split(delimiter)[0] for p in pairs]
        tags = [p.split(delimiter)[1].split(secondary_delimiter)[0] for p in pairs]
        srcs.append(tokens)
        word_labels.append(tags)
    return srcs, word_labels


def _line_offsets(path: Path, n_chunks: int) -> list[int]:
    """Byte offsets splitting a file into whole lines, one per chunk."""
    size = path.stat().st_size
    offsets = [0]
    with open(path, "rb") as f:
        for k in range(1, n_chunks):
            f.seek(size * k // n_chunks)
            f.readline()
            offsets.append(f.tell())
    offsets.append(size)
    return offsets


def load_tagger_file(
    path: str | Path,
    delimiter: str = "SEPL|||SEPR",
    secondary_delimiter: str = "SEPL__SEPR",
) -> tuple[list[list[str]], list[list[str]]]:
    """Parse 'tokenSEPL|||SEPRtag' lines. When a token carries several tags
    (SEPL__SEPR), only the first is returned.

    Large files are parsed in parallel byte ranges. The chunks are whole
    lines, so the result is the same list the serial parse would build.
    """
    file_path = Path(path)
    n_chunks = min(
        os.cpu_count() or 1,
        max(1, file_path.stat().st_size // _PARSE_CHUNK_BYTES),
    )
    offsets = _line_offsets(file_path, n_chunks)
    chunks = [
        (str(file_path), start, stop, delimiter, secondary_delimiter)
        for start, stop in pairwise(offsets)
    ]

    srcs: list[list[str]] = []
    word_labels: list[list[str]] = []
    for chunk_srcs, chunk_labels in map_chunks(_parse_lines, chunks):
        srcs.extend(chunk_srcs)
        word_labels.extend(chunk_labels)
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
