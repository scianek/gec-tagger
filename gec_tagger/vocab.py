from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .config import TaggerConfig


@dataclass(frozen=True)
class VocabConfig:
    label2id: dict[str, int]
    d_label2id: dict[str, int]


# Copied from TaggerConfig, so later changes to the default don't reach here.
_D_LABEL2ID: dict[str, int] = dict(TaggerConfig.D_LABEL2ID)


def load_vocab_from_labels_file(path: str | Path) -> VocabConfig:
    """Read one tag per line, dropping the @@PADDING@@/@@UNKNOWN@@ markers
    some label files use in place of <PAD> and <OOV>."""
    text = Path(path).read_text(encoding="utf-8")
    raw = text.replace("@@PADDING@@", "").replace("@@UNKNOWN@@", "").strip().split("\n")
    label2id: dict[str, int] = {"<OOV>": 0, "$KEEP": 1}
    idx = len(label2id)
    for tag in raw:
        tag = tag.strip()
        if tag and tag not in label2id:
            label2id[tag] = idx
            idx += 1
    label2id["<PAD>"] = idx
    return VocabConfig(label2id=label2id, d_label2id=_D_LABEL2ID)


def build_vocab_from_frequencies(
    label_freq: Counter,
    min_freq: int = 1,
    max_labels: int | None = None,
    extra_labels: Iterable[str] | None = None,
) -> VocabConfig:
    """Build a vocabulary as <OOV>, $KEEP, tags by frequency, <PAD>.

    Ids are positional, so that order is part of the checkpoint format.
    extra_labels are kept regardless, which is how a warm-started run inherits
    the tag space of its checkpoint.
    """
    if not label_freq:
        raise ValueError(
            "label_freq is empty; nothing to build a vocabulary from. "
            "Did preprocessing produce any tagged output?"
        )

    reserved = {"$KEEP", "<OOV>", "<PAD>"}
    candidates = [
        (tag, count)
        for tag, count in label_freq.items()
        if tag not in reserved and count >= min_freq
    ]
    # Alphabetical tiebreak keeps runs reproducible.
    candidates.sort(key=lambda pair: (-pair[1], pair[0]))

    if max_labels is not None:
        candidates = candidates[:max_labels]

    kept_tags = [tag for tag, _ in candidates]

    for tag in extra_labels or []:
        if tag not in reserved and tag not in kept_tags:
            kept_tags.append(tag)

    if not kept_tags:
        raise ValueError(
            "No tags survived min_freq/max_labels filtering. "
            f"Saw {len(label_freq)} distinct tags in label_freq; "
            f"min_freq={min_freq}, max_labels={max_labels}."
        )

    label2id: dict[str, int] = {"<OOV>": 0, "$KEEP": 1}
    idx = len(label2id)
    for tag in kept_tags:
        label2id[tag] = idx
        idx += 1
    label2id["<PAD>"] = idx

    return VocabConfig(label2id=label2id, d_label2id=_D_LABEL2ID)
