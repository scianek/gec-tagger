"""Extract edit tags from (source, target) token pairs: difflib for the
coarse equal/insert/delete regions, a small DP for each replace region."""

from __future__ import annotations

from difflib import SequenceMatcher

from .verbforms import verb_pair_tag

KEEP = "$KEEP"
DELETE = "$DELETE"
START = "$START"


def _check_case(src: str, tgt: str) -> str | None:
    if src.lower() != tgt.lower():
        return None
    if tgt == src.lower():
        return "$TRANSFORM_CASE_LOWER"
    if tgt == src.upper():
        return "$TRANSFORM_CASE_UPPER"
    if tgt == src.capitalize():
        return "$TRANSFORM_CASE_CAPITAL"
    if len(src) > 1 and src[0] == tgt[0] and src[1:].capitalize() == tgt[1:]:
        return "$TRANSFORM_CASE_CAPITAL_1"
    return None


def _check_plural(src: str, tgt: str) -> str | None:
    if tgt.endswith("s") and src == tgt[:-1]:
        return "$TRANSFORM_AGREEMENT_PLURAL"
    if src.endswith("s") and src[:-1] == tgt:
        return "$TRANSFORM_AGREEMENT_SINGULAR"
    return None


def _check_merge(src_span: list[str], tgt_span: list[str]) -> str | None:
    if len(src_span) == 2 and len(tgt_span) == 1:
        if "".join(src_span) == tgt_span[0]:
            return "$MERGE_SPACE"
        if "-".join(src_span) == tgt_span[0]:
            return "$MERGE_HYPHEN"
    return None


def transform_tag(
    src: str,
    tgt: str,
) -> str | None:
    """A zero-cost $TRANSFORM_* tag mapping src -> tgt, or None."""
    if src == tgt:
        return None
    tag = _check_case(src, tgt)
    if tag:
        return tag
    # Agreement before verb forms: without a POS tagger, apple/apples and
    # eat/eats can't be told apart, so all surface +-s changes land here.
    tag = _check_plural(src, tgt)
    if tag:
        return tag
    return verb_pair_tag(src, tgt)


def _substitution_cost(src: str, tgt: str) -> int:
    if src == tgt:
        return 0
    if transform_tag(src, tgt) is not None:
        return 0
    return 1


def _align_span(
    src_span: list[str],
    tgt_span: list[str],
) -> tuple[list[str | None], dict[int, list[str]]]:
    """Align one replace span.

    Returns tags (None for equal tokens) and appends, a map from a span-local
    insertion point (0..len) to the words inserted there.
    """
    n, m = len(src_span), len(tgt_span)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = _substitution_cost(src_span[i - 1], tgt_span[j - 1])
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub_cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    i, j = n, m
    appends: dict[int, list[str]] = {k: [] for k in range(n + 1)}
    rev_tags: list[str | None] = []

    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = _substitution_cost(src_span[i - 1], tgt_span[j - 1])
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                if src_span[i - 1] == tgt_span[j - 1]:
                    rev_tags.append(None)
                else:
                    tag = transform_tag(src_span[i - 1], tgt_span[j - 1])
                    rev_tags.append(tag if tag else f"$REPLACE_{tgt_span[j - 1]}")
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            rev_tags.append(DELETE)
            i -= 1
            continue
        appends[i].insert(0, tgt_span[j - 1])
        j -= 1

    return rev_tags[::-1], appends


def align_tokens(
    src_tokens: list[str],
    tgt_tokens: list[str],
) -> list[list[str]]:
    """Edit-tag lists for each position of src_tokens: index 0 is $START,
    index k is src_tokens[k - 1]. A position holds several tags only when
    multiple insertions land at the same point.
    """
    n = len(src_tokens)
    labels: list[list[str]] = [[KEEP] for _ in range(n + 1)]

    def set_tag(src_idx: int, tag: str) -> None:
        label_idx = src_idx + 1
        if labels[label_idx] == [KEEP]:
            labels[label_idx] = [tag]
        else:
            labels[label_idx].append(tag)

    def attach_append(src_idx: int, word: str) -> None:
        # Insertions attach to the slot before the token they precede.
        label_idx = src_idx
        tag = f"$APPEND_{word}"
        if labels[label_idx] == [KEEP]:
            labels[label_idx] = [tag]
        else:
            labels[label_idx].append(tag)

    # autojunk would treat frequent tokens (commas, "the") as junk and corrupt
    # opcodes on long repetitive sentences.
    matcher = SequenceMatcher(None, src_tokens, tgt_tokens, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        elif tag == "delete":
            for i in range(i1, i2):
                set_tag(i, DELETE)
        elif tag == "insert":
            for word in tgt_tokens[j1:j2]:
                attach_append(i1, word)
        else:  # replace
            src_span = src_tokens[i1:i2]
            tgt_span = tgt_tokens[j1:j2]
            merge_tag = _check_merge(src_span, tgt_span)
            if merge_tag:
                # The marker joins at assembly time. The rest of the span stays $KEEP.
                set_tag(i1, merge_tag)
                continue
            if (
                len(src_span) == 1
                and len(tgt_span) > 1
                and src_span[0].split("-") == tgt_span
            ):
                set_tag(i1, "$TRANSFORM_SPLIT_HYPHEN")
                continue
            tags, appends = _align_span(src_span, tgt_span)
            for offset, tag in enumerate(tags):
                if tag is not None:
                    set_tag(i1 + offset, tag)
            for local_i, words in appends.items():
                src_idx = i1 + local_i
                for word in words:
                    attach_append(src_idx, word)

    return labels
