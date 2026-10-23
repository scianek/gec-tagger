"""Readers for parallel text, TSV and M2 files. Each yields (source, target)
pairs, so a large corpus streams into training."""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, cast

Pair = tuple[str, str]
Edit = tuple[int, int, str]

#: One dataset: a file, a (source, target) pair of parallel files, a mapping
#: such as {"path": ..., "keep_ratio": ...}, a list of those to blend, or
#: pairs that are already in memory.
DatasetSpec = (
    str
    | Path
    | dict[str, Any]
    | list[Any]
    | tuple[str | Path, str | Path]
    | Iterable[Pair]
)

_FILE_SUFFIXES = (".tsv", ".txt", ".m2")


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


def _iter_file(
    path: Path, keep_ratio: float, annotator: int = 0
) -> Iterator[tuple[Pair, float]]:
    suffix = path.suffix.lower()
    if suffix == ".m2":
        pairs = read_m2(path, annotator=annotator)
    elif suffix in (".tsv", ".txt"):
        pairs = read_tsv(path)
    else:
        raise ValueError(
            f"unsupported dataset file {path}: expected one of "
            f"{', '.join(_FILE_SUFFIXES)}"
        )
    for pair in pairs:
        yield pair, keep_ratio


def _check_spec_keys(spec: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(
            f"unknown dataset setting(s) {sorted(unknown)}; expected {sorted(allowed)}"
        )


def _check_keep_ratio(keep_ratio: float, spec: Any) -> float:
    if not 0.0 <= keep_ratio <= 1.0:
        raise ValueError(
            f"keep_ratio must be between 0 and 1, got {keep_ratio} in {spec!r}"
        )
    return keep_ratio


def _iter_mapping(
    spec: dict[str, Any], default_keep_ratio: float
) -> Iterator[tuple[Pair, float]]:
    if "path" in spec:
        _check_spec_keys(spec, {"path", "keep_ratio", "annotator"})
        keep_ratio = _check_keep_ratio(
            float(spec.get("keep_ratio", default_keep_ratio)), spec
        )
        yield from _iter_file(
            Path(spec["path"]), keep_ratio, annotator=int(spec.get("annotator", 0))
        )
        return
    if "src_path" in spec or "tgt_path" in spec:
        _check_spec_keys(spec, {"src_path", "tgt_path", "keep_ratio"})
        if "src_path" not in spec or "tgt_path" not in spec:
            raise ValueError(f"dataset needs both src_path and tgt_path: {spec!r}")
        keep_ratio = _check_keep_ratio(
            float(spec.get("keep_ratio", default_keep_ratio)), spec
        )
        for pair in read_parallel_files(spec["src_path"], spec["tgt_path"]):
            yield pair, keep_ratio
        return
    raise ValueError(f"dataset mapping needs 'path' or 'src_path'/'tgt_path': {spec!r}")


def _is_parallel_pair(spec: Any) -> bool:
    return (
        isinstance(spec, tuple)
        and len(spec) == 2
        and all(isinstance(item, (str, Path)) for item in spec)
    )


def _iter_dataset(
    spec: DatasetSpec, default_keep_ratio: float
) -> Iterator[tuple[Pair, float]]:
    if isinstance(spec, dict):
        yield from _iter_mapping(cast(dict[str, Any], spec), default_keep_ratio)
        return
    if isinstance(spec, (str, Path)):
        yield from _iter_file(Path(spec), default_keep_ratio)
        return
    if _is_parallel_pair(spec):
        for pair in read_parallel_files(*spec):
            yield pair, default_keep_ratio
        return
    if isinstance(spec, (list, tuple)) and all(
        isinstance(item, (dict, str, Path)) for item in spec
    ):
        yield from itertools.chain.from_iterable(
            _iter_dataset(item, default_keep_ratio) for item in spec
        )
        return
    for pair in spec:
        yield cast(Pair, pair), default_keep_ratio


def resolve_dataset_source(
    spec: DatasetSpec,
    default_keep_ratio: float = 1.0,
    seed: int = 42,
) -> Iterator[Pair]:
    """Pairs from one dataset specification, downsampled as it is read.

    spec is a file path, a mapping such as
    ``{"path": ..., "keep_ratio": 0.1}``, a list of those, or an iterable of
    ``(source, target)`` pairs. Unchanged pairs are kept with probability
    keep_ratio, drawn from ``random.Random(seed)``, so the same seed gives the
    same pairs.
    """
    _check_keep_ratio(default_keep_ratio, spec)
    rng = random.Random(seed)
    for (source_sentence, target_sentence), keep_ratio in _iter_dataset(
        spec, default_keep_ratio
    ):
        if source_sentence == target_sentence and rng.random() >= keep_ratio:
            continue
        yield source_sentence, target_sentence


def split_corpus(
    source: DatasetSpec,
    valid_size: int = 5_000,
    keep_ratio: float = 1.0,
    seed: int = 42,
) -> tuple[list[Pair], list[Pair]]:
    """Split one corpus, or several blended ones, into train and valid pairs.

    The seeded shuffle's head becomes validation, untouched: whether a dev
    sentence is clean or erroneous is part of what its score measures, so
    downsampling never reaches it. Unchanged pairs are then kept in the
    training half with probability keep_ratio, or with the ratio its own
    dataset mapping gives it. valid_size=0 trains without validation.
    """
    _check_keep_ratio(keep_ratio, source)
    if valid_size < 0:
        raise ValueError(f"valid_size must not be negative, got {valid_size}")

    pairs = [
        ((source_sentence.strip(), target_sentence.strip()), ratio)
        for (source_sentence, target_sentence), ratio in _iter_dataset(
            source, keep_ratio
        )
    ]
    pairs = [(pair, ratio) for pair, ratio in pairs if pair[0] and pair[1]]

    rng = random.Random(seed)
    rng.shuffle(pairs)
    valid = [pair for pair, _ in pairs[:valid_size]]

    train: list[Pair] = []
    for (source_sentence, target_sentence), ratio in pairs[valid_size:]:
        unchanged = source_sentence == target_sentence
        if unchanged and rng.random() >= ratio:
            continue
        train.append((source_sentence, target_sentence))

    if not train:
        raise ValueError(
            f"no training pairs left: {len(pairs)} pairs read, "
            f"valid_size={valid_size} and keep_ratio={keep_ratio}"
        )
    return train, valid
