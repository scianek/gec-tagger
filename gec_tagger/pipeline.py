"""Train a tagger from (source, target) pairs in one call.

Handles $START registration and the tag vocabulary.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import torch
from transformers import AutoTokenizer

from .config import TaggerConfig
from .corpora import DatasetSpec, resolve_dataset_source, split_corpus
from .dataset import load_dataset
from .modeling import Tagger
from .predictor import Predictor
from .preprocessing import preprocess_parallel_corpus, verify_tags
from .progress import quiet
from .training import Trainer, TrainingArguments
from .vocab import VocabConfig, build_vocab_from_frequencies

PathLike = str | Path
Pairs = Iterable[tuple[str, str]]


@dataclass
class TrainResult:
    output_dir: Path
    best: Path
    vocab: VocabConfig
    n_train: int
    n_valid: int
    history: dict[str, list]
    summary: dict[str, Any]

    def predictor(self, **kwargs: Any) -> Predictor:
        """Load the model this run produced."""
        return Predictor.from_pretrained(self.best, **kwargs)


def _build_tokenizer(base_model: str):
    try:
        # RoBERTa/Longformer-style tokenizers need this for pretokenized input.
        tokenizer = AutoTokenizer.from_pretrained(base_model, add_prefix_space=True)
    except TypeError:
        # BERT/DeBERTa tokenizers don't take add_prefix_space.
        tokenizer = AutoTokenizer.from_pretrained(base_model)

    if not tokenizer.is_fast:
        raise ValueError(
            f"{base_model} has no fast tokenizer; subword label alignment needs one."
        )

    tokenizer.add_special_tokens({"additional_special_tokens": ["$START"]})
    return tokenizer


def _emit_tagged(
    buffer: list, out: TextIO, verify: bool = True
) -> tuple[int, int, int]:
    """Write the buffered pairs, returning (exact, lossy, rejected) counts."""
    tagged = preprocess_parallel_corpus(
        [src for src, _ in buffer], [tgt for _, tgt in buffer], verify=verify
    )
    exact = lossy = rejected = 0
    for line, (_, tgt) in zip(tagged, buffer):
        if line is None:
            rejected += 1
            continue
        if verify or verify_tags(line, tgt):
            exact += 1
        else:
            lossy += 1
        out.write(f"{line}\n")
    buffer.clear()
    return exact, lossy, rejected


def _notice(message: str) -> None:
    print(f"· {message}")


def _tagger_checkpoint(base_model: str | Path) -> Path | None:
    """The path when base_model is a saved tagger rather than a hub id."""
    path = Path(base_model)
    config_file = path / "config.json"
    if not path.is_dir() or not config_file.is_file():
        return None
    try:
        saved = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if "Tagger" in (saved.get("architectures") or []):
        return path
    return path if saved.get("model_type") == TaggerConfig.model_type else None


def _reusing_tagged(path: Path, resuming: bool) -> bool:
    """Whether a resumed run can reuse its existing tagged file.

    The file holds the labels its vocabulary was built from.
    """
    return resuming and path.is_file() and path.stat().st_size > 0


@dataclass(frozen=True)
class _TaggedCounts:
    total: int
    kept: int
    exact: int
    lossy: int
    rejected: int
    skipped_equal: int


def _write_tagged(
    pairs: Pairs,
    path: Path,
    skip_equal: bool,
    chunk_size: int = 20_000,
    verify: bool = True,
) -> _TaggedCounts:
    """Write one tagged line per pair.

    verify=False keeps pairs whose tags can't reproduce the target, which
    validation needs so a sentence is not dropped from the score.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    total = skipped_equal = exact = lossy = rejected = 0
    buffer: list = []
    with open(path, "w", encoding="utf-8") as out:
        for src, tgt in pairs:
            src, tgt = src.strip(), tgt.strip()
            total += 1
            if not src or not tgt:
                rejected += 1
                continue
            if skip_equal and src == tgt:
                skipped_equal += 1
                continue
            buffer.append((src, tgt))
            if len(buffer) >= chunk_size:
                kept_chunk, lossy_chunk, rejected_chunk = _emit_tagged(
                    buffer, out, verify
                )
                exact += kept_chunk
                lossy += lossy_chunk
                rejected += rejected_chunk
        kept_chunk, lossy_chunk, rejected_chunk = _emit_tagged(buffer, out, verify)
        exact += kept_chunk
        lossy += lossy_chunk
        rejected += rejected_chunk

    kept = exact + lossy
    notes = []
    if skipped_equal:
        notes.append(f"{skipped_equal:,} unchanged skipped")
    if lossy:
        notes.append(f"{lossy:,} with unrepresentable edits")
    if rejected:
        notes.append(f"{rejected:,} rejected")
    suffix = f" ({', '.join(notes)})" if notes else ""
    _notice(f"{path.name}: {kept:,} of {total:,} pairs{suffix}")

    return _TaggedCounts(
        total=total,
        kept=kept,
        exact=exact,
        lossy=lossy,
        rejected=rejected,
        skipped_equal=skipped_equal,
    )


def _resolve_precision(precision: str, device: str) -> str:
    if precision != "auto":
        return precision
    if torch.device(device).type != "cuda":
        return "fp32"
    # bf16 first: fp16 overflows in DeBERTa's LayerNorm/disentangled attention
    # and turns the loss into NaN.
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


# Pipeline names that predate the TrainingArguments fields they set.
_ALIASES = {"epochs": "n_epochs", "cold_epochs": "n_cold_epochs"}


def _training_arguments(
    output_dir: Path,
    args: TrainingArguments | None,
    kwargs: dict[str, Any],
) -> TrainingArguments:
    if args is not None:
        if kwargs:
            raise TypeError(
                "training settings belong in the TrainingArguments instance, "
                f"not alongside it: {sorted(kwargs)}"
            )
        args.output_dir = output_dir
        return args

    kwargs = dict(kwargs)
    for alias, field in _ALIASES.items():
        if alias not in kwargs:
            continue
        if field in kwargs:
            raise TypeError(f"pass either {alias} or {field}, not both")
        kwargs[field] = kwargs.pop(alias)
    # eval_steps used to mean 0 = once per epoch.
    if "eval_steps" in kwargs and "eval_strategy" not in kwargs:
        kwargs["eval_strategy"] = "steps" if kwargs["eval_steps"] else "epoch"
    return TrainingArguments(output_dir=output_dir, **kwargs)


def train_tagger(
    train: DatasetSpec | None = None,
    output_dir: PathLike | None = None,
    valid: DatasetSpec | None = None,
    args: TrainingArguments | None = None,
    *,
    data: DatasetSpec | None = None,
    valid_size: int = 5_000,
    keep_ratio: float = 1.0,
    base_model: str = "roberta-base",
    max_length: int = 128,
    max_labels: int = 5_000,
    min_freq: int = 1,
    skip_equal: bool = False,
    lazy: bool = False,
    label_smoothing: float = 0.0,
    p_dropout: float = 0.0,
    **kwargs: Any,
) -> TrainResult:
    """Tag, index and train on the given pairs, or on one or more corpora.

    train, valid and data take pairs, corpus files, dataset mappings or lists
    of those. The data= argument splits the corpus itself around valid_size. Training
    settings come either as a ready TrainingArguments in args or as keyword
    arguments forwarded to it. base_model may be a saved tagger directory, in
    which case the run warm-starts from it.

    See the README for the full set of options.
    """
    # Tokenizers' fork warnings corrupt the progress display.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if output_dir is None:
        raise TypeError("train_tagger() requires output_dir")
    split_seed = args.seed if args is not None else kwargs.get("seed", 42)
    if data is not None:
        if train is not None or valid is not None:
            raise TypeError(
                "pass either data= (corpora to split) or train=/valid=, not both"
            )
        train, valid = split_corpus(
            data, valid_size=valid_size, keep_ratio=keep_ratio, seed=split_seed
        )
        valid = valid or None
    elif train is None:
        raise TypeError("train_tagger() requires either train= or data=")
    else:
        # Paths and mappings are read here. Inline pairs pass through.
        train = resolve_dataset_source(
            train, default_keep_ratio=keep_ratio, seed=split_seed
        )
        if valid is not None:
            valid = resolve_dataset_source(valid, seed=split_seed)

    output_dir = Path(output_dir)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    verbose = bool(kwargs.get("verbose", args.verbose if args is not None else False))

    checkpoint = _tagger_checkpoint(base_model)
    if checkpoint is not None:
        _notice(f"Warm-starting from {checkpoint}")
    with quiet(verbose):
        tokenizer = _build_tokenizer(base_model)

    # "auto" is the TrainingArguments default, so a run whose directory still
    # holds tagged files keeps them instead of re-aligning the corpus.
    requested_resume = (
        args.resume_from_checkpoint
        if args is not None
        else kwargs.get("resume_from_checkpoint", "auto")
    )
    resuming = requested_resume is not None and requested_resume is not False

    train_tagged = data_dir / "train.tagged"
    if _reusing_tagged(train_tagged, resuming):
        _notice(f"Reusing existing tagged training file: {train_tagged}")
    else:
        train_counts = _write_tagged(train, train_tagged, skip_equal)
        if train_counts.kept == 0:
            raise ValueError(
                "No training pairs survived alignment and round-trip verification."
            )
    train_ds = load_dataset(train_tagged, tokenizer, max_length=max_length, lazy=lazy)

    valid_ds = None
    if valid is not None:
        valid_tagged = data_dir / "valid.tagged"
        if _reusing_tagged(valid_tagged, resuming):
            _notice(f"Reusing existing tagged validation file: {valid_tagged}")
        # Validation keeps clean sentences and unrepresentable pairs. Dropping
        # either would stop its score from measuring the real distribution.
        else:
            valid_counts = _write_tagged(
                valid, valid_tagged, skip_equal=False, verify=False
            )
            if valid_counts.kept == 0:
                raise ValueError("No validation pairs survived alignment.")
        valid_ds = load_dataset(
            valid_tagged, tokenizer, max_length=max_length, lazy=lazy
        )

    # On top of a warm-started checkpoint's tag space: rebuilding from the new
    # corpus alone would give its missing tags fresh head rows.
    inherited = None
    if checkpoint is not None:
        inherited = list(TaggerConfig.from_pretrained(str(checkpoint)).label2id)
    label_freq, _ = train_ds.label_frequencies()
    vocab = build_vocab_from_frequencies(
        label_freq,
        min_freq=min_freq,
        max_labels=max_labels,
        extra_labels=inherited,
    )
    train_ds.encode_labels(vocab)
    if valid_ds is not None:
        valid_ds.encode_labels(vocab)

    # Keep naming the encoder the model came from, not the local checkpoint
    # path, so a moved directory still loads.
    model_id = base_model
    if checkpoint is not None:
        model_id = TaggerConfig.from_pretrained(str(checkpoint)).model_id or base_model

    tagger_config = TaggerConfig(
        model_id=model_id,
        # The tokenizer has already grown by $START and any other special
        # tokens, so its width is what the encoder has to match.
        encoder_vocab_size=len(tokenizer),
        label2id=vocab.label2id,
        max_length=max_length,
        label_smoothing=label_smoothing,
        p_dropout=p_dropout,
    )
    with quiet(verbose):
        if checkpoint is not None:
            model = Tagger.from_tagger_checkpoint(checkpoint, tagger_config)
        else:
            model = Tagger.from_base_encoder(base_model, tagger_config)

    if args is None:
        device = kwargs.pop("device", None) or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        kwargs["device"] = device
        kwargs["precision"] = _resolve_precision(
            kwargs.pop("precision", "auto"), device
        )
    train_args = _training_arguments(output_dir, args, kwargs)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        args=train_args,
    )
    summary = trainer.train()

    best = trainer.best_model_checkpoint or output_dir

    return TrainResult(
        output_dir=output_dir,
        best=best,
        vocab=vocab,
        n_train=len(train_ds),
        n_valid=len(valid_ds) if valid_ds is not None else 0,
        history=trainer.history,
        summary=summary,
    )
