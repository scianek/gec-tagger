"""Validation metrics, including the edit-level F0.5 used for tagging.

Each tag other than $KEEP maps a source position to a (start, end,
replacement) tuple, and F_beta is the multiset overlap of gold and predicted
tuples. Spans must match exactly. The score is not ERRANT/MaxMatch
comparable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .config import TaggerConfig
from .editing import apply_tag_to_token

Edit = tuple[int, int, str]  # (start, end, replacement), end exclusive

# Metric names accepted by TrainingArguments.metric_for_best_model, with the
# direction that counts as an improvement.
GREATER_IS_BETTER = {
    "loss": False,
    "accuracy": True,
    "accuracy_d": True,
    "f05": True,
}

_MERGE_JOINERS = {"$MERGE_HYPHEN": "-", "$MERGE_SPACE": " "}


def edits_from_tags(tokens: list[str], tags: list[str]) -> list[Edit]:
    """M2-style edits implied by one tag sequence.

    tokens holds the source words with the leading $START, and tags holds one
    tag per token, the layout TaggerDataset and Predictor work in. $APPEND_*
    inserts after its token, which is the boundary before the next word.
    """
    edits: list[Edit] = []
    for index, (token, tag) in enumerate(zip(tokens, tags)):
        if tag in (TaggerConfig.KEEP_TAG, TaggerConfig.PAD_TAG, TaggerConfig.OOV_TAG):
            continue

        # Index 0 is $START, so source token i sits at index i + 1.
        start = index - 1

        if tag.startswith("$APPEND_"):
            boundary = max(start + 1, 0)
            edits.append((boundary, boundary, tag.removeprefix("$APPEND_")))
        elif start < 0:
            # A non-append tag on $START has no source span to cover.
            continue
        elif tag == TaggerConfig.DELETE_TAG:
            edits.append((start, start + 1, ""))
        elif tag.startswith("$REPLACE_"):
            edits.append((start, start + 1, tag.removeprefix("$REPLACE_")))
        elif tag in _MERGE_JOINERS:
            if index + 1 < len(tokens):
                joined = token + _MERGE_JOINERS[tag] + tokens[index + 1]
                edits.append((start, start + 2, joined))
        elif tag.startswith("$TRANSFORM_"):
            surface = apply_tag_to_token(token, tag)
            if surface is not None and surface != token:
                edits.append((start, start + 1, surface))
    return edits


@dataclass(frozen=True)
class EditCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            tp=self.tp + other.tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
        )

    @property
    def precision(self) -> float:
        if self.tp + self.fp:
            return self.tp / (self.tp + self.fp)
        # No predictions, so precision counts only if gold is empty too.
        return 1.0 if self.fn == 0 else 0.0

    @property
    def recall(self) -> float:
        if self.tp + self.fn:
            return self.tp / (self.tp + self.fn)
        return 1.0 if self.fp == 0 else 0.0

    def f_beta(self, beta: float = 0.5) -> float:
        precision, recall = self.precision, self.recall
        if precision + recall == 0.0:
            return 0.0
        beta_squared = beta * beta
        return (
            (1 + beta_squared)
            * precision
            * recall
            / (beta_squared * precision + recall)
        )


def edit_counts(gold_edits: list[Edit], predicted_edits: list[Edit]) -> EditCounts:
    """Count exact edit matches. Repeated identical edits are matched as a
    multiset, so a sentence with two deletions cannot score twice on one."""
    matched = sum((Counter(predicted_edits) & Counter(gold_edits)).values())
    return EditCounts(
        tp=matched,
        fp=len(predicted_edits) - matched,
        fn=len(gold_edits) - matched,
    )
