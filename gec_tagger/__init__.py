"""Encoder-only GEC tagger: corpora readers, training, inference, ONNX export
and M2/ERRANT evaluation.

The torch/transformers-backed names are looked up on first use (PEP 562), so
``import gec_tagger`` stays cheap for callers that only need ``read_tsv``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .corpora import (
    read_m2,
    read_parallel_files,
    read_tsv,
    resolve_dataset_source,
    split_corpus,
)
from .evaluation import (
    EvaluationResult,
    TuningResult,
    TuningTrial,
    evaluate,
    evaluate_checkpoint,
    score_hypotheses,
    tune_inference_params,
)
from .tokenize import detokenize_sentence, tokenize_sentence

if TYPE_CHECKING:
    # Static view of the names __getattr__ serves at runtime.
    from .align import align_tokens
    from .config import TaggerConfig
    from .dataset import TaggerDataset, load_dataset
    from .export import export_to_onnx
    from .modeling import Tagger, TaggerOutput, TaggerPredictionOutput
    from .pipeline import TrainResult, train_tagger
    from .predictor import Predictor
    from .training import Trainer, TrainingArguments
    from .types import CorrectionResult, EditSpan, IterationState
    from .vocab import (
        VocabConfig,
        build_vocab_from_frequencies,
        load_vocab_from_labels_file,
    )

__all__ = [
    "CorrectionResult",
    "EditSpan",
    "EvaluationResult",
    "IterationState",
    "Predictor",
    "Tagger",
    "TaggerConfig",
    "TaggerDataset",
    "TaggerOutput",
    "TaggerPredictionOutput",
    "TrainResult",
    "Trainer",
    "TrainingArguments",
    "TuningResult",
    "TuningTrial",
    "VocabConfig",
    "align_tokens",
    "build_vocab_from_frequencies",
    "detokenize_sentence",
    "evaluate",
    "evaluate_checkpoint",
    "export_to_onnx",
    "load_dataset",
    "load_vocab_from_labels_file",
    "read_m2",
    "read_parallel_files",
    "read_tsv",
    "resolve_dataset_source",
    "score_hypotheses",
    "split_corpus",
    "tokenize_sentence",
    "train_tagger",
    "tune_inference_params",
]

#: Where each deferred name lives, keyed by the name it is imported as.
_LAZY_IMPORTS = {
    "CorrectionResult": ".types",
    "EditSpan": ".types",
    "IterationState": ".types",
    "Predictor": ".predictor",
    "Tagger": ".modeling",
    "TaggerConfig": ".config",
    "TaggerDataset": ".dataset",
    "TaggerOutput": ".modeling",
    "TaggerPredictionOutput": ".modeling",
    "TrainResult": ".pipeline",
    "Trainer": ".training",
    "TrainingArguments": ".training",
    "VocabConfig": ".vocab",
    "align_tokens": ".align",
    "build_vocab_from_frequencies": ".vocab",
    "export_to_onnx": ".export",
    "load_dataset": ".dataset",
    "load_vocab_from_labels_file": ".vocab",
    "train_tagger": ".pipeline",
}


def __getattr__(name: str) -> Any:
    try:
        module_name = _LAZY_IMPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
