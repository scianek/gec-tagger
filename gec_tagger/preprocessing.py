"""Turn parallel (source, corrected) pairs into the tagged format read by
dataset.load_tagger_file().

Lines are round-tripped through the tag applier before writing. Pairs whose
tags can't reproduce the target are dropped.
"""

from __future__ import annotations

from .align import START, align_tokens
from .editing import apply_tags_to_sequence

# Must match the delimiters in dataset.load_tagger_file().
_LABEL_SEP = "SEPL|||SEPR"      # separates token from its tag(s)
_OPS_SEP = "SEPL__SEPR"         # separates multiple tags on one token
_TOK_SEP = " "                  # separates token|||tag pairs in a line


def _serialize(src_tokens: list[str], labels: list[list[str]]) -> str:
    tokens_with_start = [START] + src_tokens
    parts = []
    for token, label_list in zip(tokens_with_start, labels):
        ops = _OPS_SEP.join(label_list)
        parts.append(f"{token}{_LABEL_SEP}{ops}")
    return _TOK_SEP.join(parts)


def _verify(tagged_line: str, expected_target: str) -> bool:
    """True if the target is reproducible from the tag the dataset keeps: the
    first one at each position."""
    pairs = tagged_line.split(_TOK_SEP)
    tokens = [p.split(_LABEL_SEP)[0] for p in pairs]
    tags = [p.split(_LABEL_SEP)[1].split(_OPS_SEP)[0] for p in pairs]

    result = apply_tags_to_sequence(tokens, tags)
    kept = result[1:] if result and result[0] == START else result
    reconstructed = " ".join(kept).strip()
    return reconstructed.split() == expected_target.split()


def _align_sentence_pair(src: str, tgt: str) -> str | None:
    """Tag one pair, or None if it contains a delimiter or fails verification."""
    for delim in (_LABEL_SEP, _OPS_SEP):
        if delim in src or delim in tgt:
            return None

    src_tokens = src.strip().split()
    tgt_tokens = tgt.strip().split()

    labels = align_tokens(src_tokens, tgt_tokens)
    tagged = _serialize(src_tokens, labels)

    if not _verify(tagged, tgt):
        return None

    return tagged


def preprocess_parallel_corpus(
    sources: list[str],
    targets: list[str],
    skip_equal: bool = False,
) -> list[str | None]:
    """Tag parallel sentences. None marks a rejected pair, and skip_equal also
    rejects pairs where source and target already match."""
    assert len(sources) == len(targets), "sources and targets must have the same length"
    results: list[str | None] = []
    for src, tgt in zip(sources, targets):
        if skip_equal and src.strip() == tgt.strip():
            results.append(None)
            continue
        results.append(_align_sentence_pair(src.strip(), tgt.strip()))
    return results
