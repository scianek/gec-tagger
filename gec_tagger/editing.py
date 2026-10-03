"""Turn a predicted tag sequence into a corrected sentence."""

from __future__ import annotations

from collections.abc import Iterable

from .verbforms import apply_verb_transform


def apply_tag_to_token(token: str, tag: str) -> str | None:
    """Apply one tag. Returns the new token, which may contain spaces for
    $APPEND/$MERGE, or None when a transform can't be applied (callers keep
    the token).
    """
    if tag in ("<PAD>", "<OOV>", "$KEEP"):
        return token

    if "$APPEND_" in tag:
        return token + " " + tag.replace("$APPEND_", "")

    if token == "$START":
        return token

    if "$REPLACE_" in tag:
        return tag.replace("$REPLACE_", "")

    if tag == "$DELETE":
        return "$DELETE"

    if "$MERGE_" in tag:
        return token + " " + tag

    if "$TRANSFORM_" in tag:
        return _apply_transform(token, tag)

    return token


def _apply_transform(token: str, tag: str) -> str | None:
    match tag:
        case "$TRANSFORM_CASE_LOWER":
            return token.lower()
        case "$TRANSFORM_CASE_UPPER":
            return token.upper()
        case "$TRANSFORM_CASE_CAPITAL":
            return token.capitalize()
        case "$TRANSFORM_CASE_CAPITAL_1":
            return token if len(token) <= 1 else token[0] + token[1:].capitalize()
        case "$TRANSFORM_AGREEMENT_PLURAL":
            return None if token.endswith("s") else token + "s"
        case "$TRANSFORM_AGREEMENT_SINGULAR":
            return token[:-1] if token.endswith("s") else None
        case "$TRANSFORM_SPLIT_HYPHEN":
            return " ".join(token.split("-"))
        case _:
            if not tag.startswith("$TRANSFORM_VERB_"):
                return token
            tag1, _, tag2 = tag[len("$TRANSFORM_VERB_") :].partition("_")
            return apply_verb_transform(token, tag1, tag2)


def _assemble_tokens(results: Iterable[str]) -> list[str]:
    """Join per-token results: $DELETE drops its token, $MERGE_* folds into
    the next emitted token."""
    parts: list[str] = []
    pending: str | None = None  # joiner for an unfinished merge
    for result in results:
        for piece in result.split(" "):
            if piece == "$MERGE_HYPHEN":
                pending = "-"
            elif piece == "$MERGE_SPACE":
                pending = ""
            elif piece == "$DELETE":
                continue
            elif pending is not None and parts:
                parts[-1] += pending + piece
                pending = None
            else:
                parts.append(piece)
    return parts


def apply_tags_to_sequence(tokens: list[str], tags: list[str]) -> list[str]:
    """Apply tags to tokens. Tokens past the end of the tag sequence pass
    through, which can happen at the max_length boundary."""
    results = []
    for token, tag in zip(tokens, tags):
        result = apply_tag_to_token(token, tag)
        results.append(token if result is None else result)
    results.extend(tokens[len(tags) :])
    return _assemble_tokens(results)
