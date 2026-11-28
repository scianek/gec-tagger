"""Score a checkpoint, or saved hypotheses, against an M2 gold file.

The official M2 (MaxMatch) and ERRANT scorers live in the separate
``gec-scorer`` package, imported on first use so training and inference never
pay for its spaCy dependency.

M2 sources are already whitespace-tokenized, so evaluation always runs the
predictor with ``pretokenized=True``: tokenizing them again moves punctuation
off the tokens the gold edits are indexed against.
"""

from __future__ import annotations

import builtins
import contextlib
import locale
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .predictor import Predictor

__all__ = [
    "METRICS",
    "EvaluationResult",
    "TuningResult",
    "TuningTrial",
    "evaluate",
    "evaluate_checkpoint",
    "score_hypotheses",
    "tune_inference_params",
]

METRICS = ("m2", "errant")

#: Default sweep for tune_inference_params(). The F0.5 optima found so far sit
#: at the conservative end (0.4 and 0.6), so the grid has to reach past them.
DEFAULT_KEEP_CONFIDENCE_GRID = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
DEFAULT_MIN_ERROR_PROB_GRID = (0.0, 0.35, 0.40, 0.45, 0.50, 0.55)

# An M2 block is a source sentence with its annotations, separated from the
# next one by a blank line.
_BLOCK_SEPARATOR = re.compile(r"\n[ \t]*\n")


def _is_utf8(encoding: str) -> bool:
    return encoding.lower().replace("-", "") == "utf8"


def _prefer_utf8_decoding() -> None:
    """Move the process's ctype locale to UTF-8 when it is not already.

    Under LC_ALL=C, unencoded files are otherwise decoded as ASCII.
    """
    if _is_utf8(locale.getpreferredencoding(False)):
        return
    for name in ("C.UTF-8", "C.utf8", "en_US.UTF-8"):
        try:
            locale.setlocale(locale.LC_CTYPE, name)
        except locale.Error:
            continue
        return


@contextlib.contextmanager
def _utf8_open_default():
    """Open text files as UTF-8 for one block, whatever the locale says."""

    opener = builtins.open

    def open_utf8(file, mode="r", *args, encoding=None, **kwargs):
        if encoding is None and "b" not in mode and len(args) < 3:
            encoding = "utf-8"
        return opener(file, mode, *args, encoding=encoding, **kwargs)

    builtins.open = open_utf8
    try:
        yield
    finally:
        builtins.open = opener


def _import_errant_resources() -> None:
    """Load ERRANT's Hunspell word list and POS map as UTF-8.

    ERRANT reads both with a bare ``open``, so an ASCII locale aborts on the
    first non-ASCII entry. They are read once, at import of
    ``errant.en.classifier``, which is why this has to happen here.
    """
    try:
        with _utf8_open_default():
            import errant.en.classifier  # noqa: F401
    except ImportError:
        return  # no eval extra installed: _import_scorer() explains that


def _import_scorer():
    _prefer_utf8_decoding()
    _import_errant_resources()
    try:
        import gec_scorer
    except ImportError as error:
        # A missing gec_scorer means the eval extra is not installed. A missing
        # dependency of gec_scorer itself is a different problem, and repeating
        # the extra's install line would send the reader round in circles.
        missing = getattr(error, "name", None)
        if missing is not None and missing != "gec_scorer":
            raise ImportError(
                f"evaluation needs the {missing!r} package, which 'gec-scorer' "
                f"imports: install it with pip install {missing}"
            ) from error
        raise ImportError(
            "evaluation needs the 'gec-scorer' package: install it with "
            "pip install 'gec-tagger[eval]'"
        ) from error
    return gec_scorer


def _check_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {', '.join(METRICS)}")


def _read_m2_text(m2: str | Path) -> str:
    if isinstance(m2, Path):
        return _import_scorer().io.read_text(m2)
    if "\n" in m2 or m2.lstrip().startswith("S "):
        return m2
    if not Path(m2).is_file():
        raise FileNotFoundError(f"M2 file not found: {m2!r}")
    return _import_scorer().io.read_text(m2)


def _limit_blocks(text: str, limit: int) -> str:
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    blocks = [block for block in _BLOCK_SEPARATOR.split(text.strip()) if block.strip()]
    return "\n\n".join(blocks[:limit]) + "\n"


def _write_predictions(path: str | Path, hypotheses: Sequence[str]) -> None:
    Path(path).write_text(
        "".join(f"{sentence}\n" for sentence in hypotheses), encoding="utf-8"
    )


@dataclass(frozen=True)
class EvaluationResult:
    """Edit counts plus the scores and timings derived from them.

    A system that proposes no edits has precision 1.0, and a reference with no
    edits gives recall 1.0.
    """

    metric: str
    beta: float
    tp: int
    fp: int
    fn: int
    n_sentences: int
    n_tokens: int = 0
    seconds: float = 0.0

    @property
    def proposed(self) -> int:
        return self.tp + self.fp

    @property
    def gold(self) -> int:
        return self.tp + self.fn

    @property
    def precision(self) -> float:
        return self.tp / self.proposed if self.proposed else 1.0

    @property
    def recall(self) -> float:
        return self.tp / self.gold if self.gold else 1.0

    @property
    def f_beta(self) -> float:
        precision, recall = self.precision, self.recall
        if precision + recall == 0.0:
            return 0.0
        beta_squared = self.beta * self.beta
        return (
            (1 + beta_squared)
            * precision
            * recall
            / (beta_squared * precision + recall)
        )

    @property
    def tokens_per_second(self) -> float | None:
        return self.n_tokens / self.seconds if self.seconds > 0 else None


@dataclass(frozen=True)
class TuningTrial:
    """One (keep_confidence, min_error_prob) pair of a tuning sweep."""

    keep_confidence: float
    min_error_prob: float
    result: EvaluationResult


@dataclass(frozen=True)
class TuningResult:
    metric: str
    beta: float
    keep_confidence: float
    min_error_prob: float
    best: EvaluationResult
    trials: tuple[TuningTrial, ...]


def _reextract_gold(metric: str, requested: bool | None) -> bool:
    """Whether to re-extract gold edits with the local ERRANT pipeline.

    None asks for the metric's usual convention: re-extracted for ERRANT, and
    the M2 annotation as given for MaxMatch, where the flag has no effect.
    """
    return metric == "errant" if requested is None else requested


def _read_sources(m2: str | Path, limit: int | None) -> tuple[str, list[str]]:
    """The M2 text and its source sentences, after any limit.

    Read once per evaluation, not once per trial.
    """
    text = _read_m2_text(m2)
    if limit is not None:
        text = _limit_blocks(text, limit)
    return text, _import_scorer().parse_m2(text)[0]


def _correct(predictor: Predictor, sources: Sequence[str]) -> tuple[list[str], float]:
    started = time.perf_counter()
    results = predictor.correct(list(sources), pretokenized=True)
    return [result.corrected for result in results], time.perf_counter() - started


def _score(
    hypotheses: Sequence[str],
    m2_text: str,
    metric: str,
    beta: float,
    n_tokens: int,
    seconds: float,
    reextract_gold: bool | None = None,
) -> EvaluationResult:
    counts = _import_scorer().count_edits(
        list(hypotheses),
        m2_text,
        metric=metric,
        beta=beta,
        reextract_gold=_reextract_gold(metric, reextract_gold),
    )
    return EvaluationResult(
        metric=metric,
        beta=beta,
        tp=counts.tp,
        fp=counts.fp,
        fn=counts.fn,
        n_sentences=len(hypotheses),
        n_tokens=n_tokens,
        seconds=seconds,
    )


def evaluate(
    predictor: Predictor,
    m2: str | Path,
    *,
    metric: str = "m2",
    beta: float = 0.5,
    limit: int | None = None,
    predictions_out: str | Path | None = None,
    reextract_gold: bool | None = None,
) -> EvaluationResult:
    """Correct every source sentence of an M2 file and score the result.

    m2 is a path, a gzipped path or M2 text. Limit scores only the first
    blocks. predictions_out writes the corrected sentences for inspection.
    """
    _check_metric(metric)
    text, sources = _read_sources(m2, limit)
    hypotheses, seconds = _correct(predictor, sources)

    if predictions_out is not None:
        _write_predictions(predictions_out, hypotheses)

    n_tokens = sum(len(sentence.split()) for sentence in sources)
    return _score(hypotheses, text, metric, beta, n_tokens, seconds, reextract_gold)


def evaluate_checkpoint(
    checkpoint: str | Path,
    m2: str | Path,
    *,
    metric: str = "m2",
    beta: float = 0.5,
    limit: int | None = None,
    predictions_out: str | Path | None = None,
    batch_size: int = 128,
    n_iterations: int = 5,
    keep_confidence: float = 0.0,
    min_error_prob: float = 0.0,
    device: torch.device | None = None,
    reextract_gold: bool | None = None,
) -> EvaluationResult:
    """Load a checkpoint (PyTorch or ONNX) and call evaluate() on it."""
    from .predictor import Predictor

    predictor = Predictor.from_pretrained(
        str(checkpoint),
        batch_size=batch_size,
        n_iterations=n_iterations,
        keep_confidence=keep_confidence,
        min_error_prob=min_error_prob,
        device=device,
    )
    return evaluate(
        predictor,
        m2,
        metric=metric,
        beta=beta,
        limit=limit,
        predictions_out=predictions_out,
        reextract_gold=reextract_gold,
    )


def score_hypotheses(
    hypotheses: Sequence[str],
    m2: str | Path,
    *,
    metric: str = "m2",
    beta: float = 0.5,
    limit: int | None = None,
    reextract_gold: bool | None = None,
) -> EvaluationResult:
    """Score sentences produced elsewhere, without loading a model.

    hypotheses holds one tokenized sentence per source sentence of the M2
    file, the format predictions_out uses.
    """
    _check_metric(metric)
    text = _read_m2_text(m2)
    sentences = list(hypotheses)
    if limit is not None:
        text = _limit_blocks(text, limit)
        sentences = sentences[:limit]
    return _score(
        sentences,
        text,
        metric,
        beta,
        n_tokens=0,
        seconds=0.0,
        reextract_gold=reextract_gold,
    )


def tune_inference_params(
    predictor: Predictor,
    m2: str | Path,
    *,
    metric: str = "m2",
    beta: float = 0.5,
    limit: int | None = None,
    keep_confidence_grid: Sequence[float] = DEFAULT_KEEP_CONFIDENCE_GRID,
    min_error_prob_grid: Sequence[float] = DEFAULT_MIN_ERROR_PROB_GRID,
    predictions_out: str | Path | None = None,
    on_trial: Callable[[TuningTrial], None] | None = None,
    reextract_gold: bool | None = None,
) -> TuningResult:
    """Sweep keep_confidence and min_error_prob on an M2 file.

    The best F-beta pair wins. Ties keep the first one reached, which is the
    least conservative. The predictor is left at the winning settings, and
    predictions_out holds the winning trial's corrections.
    """
    _check_metric(metric)
    if not keep_confidence_grid or not min_error_prob_grid:
        raise ValueError("both parameter grids must hold at least one value")

    text, sources = _read_sources(m2, limit)
    n_tokens = sum(len(sentence.split()) for sentence in sources)

    trials: list[TuningTrial] = []
    best: TuningTrial | None = None
    best_hypotheses: list[str] = []

    for keep_confidence in keep_confidence_grid:
        for min_error_prob in min_error_prob_grid:
            predictor.keep_confidence = keep_confidence
            predictor.min_error_prob = min_error_prob
            hypotheses, seconds = _correct(predictor, sources)
            result = _score(
                hypotheses, text, metric, beta, n_tokens, seconds, reextract_gold
            )
            trial = TuningTrial(
                keep_confidence=keep_confidence,
                min_error_prob=min_error_prob,
                result=result,
            )
            trials.append(trial)
            if on_trial is not None:
                on_trial(trial)
            if best is None or result.f_beta > best.result.f_beta:
                best = trial
                best_hypotheses = hypotheses

    assert best is not None  # the grids are non-empty, so a trial always runs

    predictor.keep_confidence = best.keep_confidence
    predictor.min_error_prob = best.min_error_prob
    if predictions_out is not None:
        # The winning trial's own corrections, not a second pass that repeats
        # the whole dev set to produce the same file.
        _write_predictions(predictions_out, best_hypotheses)

    return TuningResult(
        metric=metric,
        beta=beta,
        keep_confidence=best.keep_confidence,
        min_error_prob=best.min_error_prob,
        best=best.result,
        trials=tuple(trials),
    )
