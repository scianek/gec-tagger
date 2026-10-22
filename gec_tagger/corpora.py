"""Readers for parallel text, TSV and M2 files. Each yields (source, target)
pairs, so a large corpus streams into training."""

from __future__ import annotations

from collections.abc import Iterator

Pair = tuple[str, str]
Edit = tuple[int, int, str]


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
