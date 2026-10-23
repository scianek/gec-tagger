"""Readers for parallel text, TSV and M2 files. Each yields (source, target)
pairs, so a large corpus streams into training."""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import cast

Pair = tuple[str, str]
Edit = tuple[int, int, str]

#: A corpus to read: a file, a (source, target) pair of parallel files, or
#: pairs that are already in memory.
CorpusSource = str | Path | tuple[str | Path, str | Path] | Iterable[Pair]


def read_parallel_files(src_path, tgt_path) -> Iterator[Pair]:
    """Pairs from two one-sentence-per-line files. A length mismatch raises,
    since pairing by line number would otherwise shift everything."""
    with (
        open(src_path, encoding="utf-8") as src_f,
        open(tgt_path, encoding="utf-8") as tgt_f,
    ):
        lineno = 0
        while True:
            src_line = src_f.readline()
            tgt_line = tgt_f.readline()
            if not src_line and not tgt_line:
                return
            lineno += 1
            if not src_line or not tgt_line:
                raise ValueError(
                    f"{src_path} and {tgt_path} differ in length at line {lineno}"
                )
            src, tgt = src_line.strip(), tgt_line.strip()
            if src and tgt:
                yield src, tgt


def read_tsv(path, delimiter: str = "\t") -> Iterator[Pair]:
    """Pairs from headerless 'source<TAB>target' lines. Blank lines are
    skipped. A line without the delimiter raises."""
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            src, sep, tgt = line.partition(delimiter)
            if not sep:
                raise ValueError(
                    f"{path}:{lineno}: expected a {delimiter!r}-separated line"
                )
            src, tgt = src.strip(), tgt.strip()
            if src and tgt:
                yield src, tgt


def _parse_annotation(line: str, where: str) -> tuple[int, int, str, list[str]] | None:
    """Split an A line into (start, end, correction, annotators). None for
    noop entries, which aren't edits."""
    fields = line[2:].split("|||")
    if len(fields) < 3:
        raise ValueError(f"{where}: malformed annotation: {line!r}")
    try:
        start, end = (int(token) for token in fields[0].split())
    except ValueError:
        raise ValueError(f"{where}: bad span {fields[0]!r}") from None
    if start < 0:
        return None
    # Annotator ids are the last field. Files without one are single-annotator.
    annotators = (fields[-1].split() or ["0"]) if len(fields) >= 6 else ["0"]
    return start, end, fields[2], annotators


def _apply_edits(source: str, edits: list[Edit]) -> str:
    """Apply edits right to left so earlier spans stay valid."""
    tokens = source.split()
    ordered = sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True)
    for start, end, correction in ordered:
        if end > len(tokens):
            raise ValueError(
                f"edit span {start}:{end} exceeds {len(tokens)} tokens in {source!r}"
            )
        # An empty replacement covers both deletion ("-NONE-") and insertion
        # (start == end): slice assignment handles all three cases.
        tokens[start:end] = [] if correction == "-NONE-" else correction.split()
    return " ".join(tokens)


def read_m2(path, annotator: int = 0) -> Iterator[Pair]:
    """Pairs from an M2 file (CoNLL-2014, BEA-2019).

    S lines hold the source sentence and A lines token-span edits with start
    inclusive and end exclusive: '-NONE-' deletes, start == end inserts.
    annotator=0 is the gold annotation in both corpora.
    """
    wanted = str(annotator)
    source: str | None = None
    edits: list[Edit] = []

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("S "):
                if source is not None:
                    yield source, _apply_edits(source, edits)
                source, edits = line[2:].strip(), []
            elif line.startswith("A "):
                if source is None:
                    raise ValueError(f"{path}:{lineno}: annotation before any S line")
                parsed = _parse_annotation(line, f"{path}:{lineno}")
                if parsed is not None and wanted in parsed[3]:
                    edits.append(parsed[:3])
            else:
                raise ValueError(
                    f"{path}:{lineno}: expected an 'S ' or 'A ' line, got {line[:20]!r}"
                )
        if source is not None:
            yield source, _apply_edits(source, edits)


def _iter_pairs(source: CorpusSource) -> Iterator[Pair]:
    """Pairs from one of the forms split_corpus accepts."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".m2":
            return read_m2(path)
        if suffix == ".tsv":
            return read_tsv(path)
        raise ValueError(
            f"unsupported corpus file {path}: expected .tsv or .m2, or pass "
            "(source_path, target_path) for two parallel files"
        )
    if (
        isinstance(source, (tuple, list))
        and len(source) == 2
        and all(isinstance(item, (str, Path)) for item in source)
    ):
        return read_parallel_files(*source)
    return cast(Iterator[Pair], iter(source))


def split_corpus(
    source: CorpusSource,
    valid_size: int = 5_000,
    keep_ratio: float = 1.0,
    seed: int = 42,
) -> tuple[list[Pair], list[Pair]]:
    """Split a corpus into training and validation pairs.

    The corpus is shuffled with ``random.Random(seed)`` and its head becomes
    the validation half, untouched: whether a dev sentence is clean or
    erroneous is part of what its score measures, so downsampling never
    reaches it.

    Unchanged pairs (``source == target``, the ones that teach ``$KEEP``) are
    then kept in the training half with probability keep_ratio, which is how a
    corpus with many already-correct sentences is downsampled. Pairs that
    carry an edit are always kept. The same seed gives the same split.

    source is a ``.tsv`` or ``.m2`` corpus file, a ``(source_path,
    target_path)`` pair of one-sentence-per-line files, or an iterable of
    ``(source, target)`` pairs. valid_size=0 keeps every pair for training and
    leaves validation empty.

    Returns ``(train_pairs, valid_pairs)``.
    """
    if not 0.0 <= keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must be between 0 and 1, got {keep_ratio}")
    if valid_size < 0:
        raise ValueError(f"valid_size must not be negative, got {valid_size}")

    rng = random.Random(seed)
    pairs = [
        (source_sentence.strip(), target_sentence.strip())
        for source_sentence, target_sentence in _iter_pairs(source)
    ]
    pairs = [
        (source_sentence, target_sentence)
        for source_sentence, target_sentence in pairs
        if source_sentence and target_sentence
    ]

    rng.shuffle(pairs)
    valid = pairs[:valid_size]

    train: list[Pair] = []
    for source_sentence, target_sentence in pairs[valid_size:]:
        unchanged = source_sentence == target_sentence
        if unchanged and rng.random() >= keep_ratio:
            continue
        train.append((source_sentence, target_sentence))

    if not train:
        raise ValueError(
            f"no training pairs left: {len(pairs)} pairs read, "
            f"valid_size={valid_size} and keep_ratio={keep_ratio}"
        )
    return train, valid
