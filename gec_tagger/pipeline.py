"""Train a tagger from (source, target) pairs in one call.

Handles $START registration and the tag vocabulary.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import torch
from transformers import AutoTokenizer

from .config import TaggerConfig
from .dataset import load_dataset
from .modeling import Tagger
from .predictor import Predictor
from .preprocessing import preprocess_parallel_corpus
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
        return Predictor.from_pretrained(str(self.best), **kwargs)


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


def _emit_tagged(buffer: list, out: TextIO) -> int:
    tagged = preprocess_parallel_corpus(
        [src for src, _ in buffer], [tgt for _, tgt in buffer]
    )
    kept = 0
    for line in tagged:
        if line is not None:
            out.write(f"{line}\n")
            kept += 1
    buffer.clear()
    return kept


def _write_tagged(
    pairs: Pairs,
    path: Path,
    skip_equal: bool,
    chunk_size: int = 20_000,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    buffer: list = []
    with open(path, "w", encoding="utf-8") as out:
        for src, tgt in pairs:
            src, tgt = src.strip(), tgt.strip()
            if not src or not tgt or (skip_equal and src == tgt):
                continue
            buffer.append((src, tgt))
            if len(buffer) >= chunk_size:
                kept += _emit_tagged(buffer, out)
        kept += _emit_tagged(buffer, out)
    return kept


def _resolve_precision(precision: str, device: str) -> str:
    if precision != "auto":
        return precision
    if torch.device(device).type != "cuda":
        return "fp32"
    # bf16 first: fp16 overflows in DeBERTa's LayerNorm/disentangled attention
    # and turns the loss into NaN.
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def train_tagger(
    train: Pairs,
    output_dir: PathLike,
    valid: Pairs | None = None,
    *,
    base_model: str = "roberta-base",
    max_length: int = 128,
    max_labels: int = 5_000,
    min_freq: int = 1,
    skip_equal: bool = False,
    lazy: bool = False,
    epochs: int = 3,
    cold_epochs: int = 1,
    batch_size: int = 16,
    grad_accumulation: int = 1,
    lr: float = 1e-5,
    cold_lr: float = 1e-3,
    scheduler: str = "linear",
    warmup_steps: int = 500,
    weight_decay: float = 0.0,
    max_grad_norm: float = 1.0,
    label_smoothing: float = 0.0,
    p_dropout: float = 0.0,
    eval_steps: int = 0,
    early_stopping_patience: int = 0,
    precision: str = "auto",
    device: str | None = None,
    num_workers: int = 0,
    log_every: int = 100,
    gradient_checkpointing: bool = False,
    seed: int = 42,
) -> TrainResult:
    """Tag, index and train on the given pairs.

    Inputs are whitespace-tokenized sentences, and any iterable works, so a
    generator keeps memory bounded. With valid pairs, saves are
    output_dir/checkpoint-<step> directories, and the model of the best one is
    left in output_dir itself when training ends.

    skip_equal drops unchanged pairs, which are what teach $KEEP.

    lazy=True aligns the labels without holding the tokenized corpus in
    memory, so each item is tokenized once more as it is read.

    eval_steps > 0 evaluates every N optimizer steps instead of once per
    epoch. early_stopping_patience stops the warm phase once validation loss
    has not improved for that many evaluations. 0 disables it.
    """
    output_dir = Path(output_dir)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _build_tokenizer(base_model)

    train_tagged = data_dir / "train.tagged"
    if _write_tagged(train, train_tagged, skip_equal) == 0:
        raise ValueError(
            "No training pairs survived alignment and round-trip verification."
        )
    train_ds = load_dataset(
        train_tagged, tokenizer, max_length=max_length, lazy=lazy
    )

    valid_ds = None
    if valid is not None:
        valid_tagged = data_dir / "valid.tagged"
        if _write_tagged(valid, valid_tagged, skip_equal) == 0:
            raise ValueError(
                "No validation pairs survived alignment and round-trip verification."
            )
        valid_ds = load_dataset(
            valid_tagged, tokenizer, max_length=max_length, lazy=lazy
        )

    # Vocabulary from the training half only.
    label_freq, _ = train_ds.label_frequencies()
    vocab = build_vocab_from_frequencies(
        label_freq, min_freq=min_freq, max_labels=max_labels
    )
    train_ds.encode_labels(vocab)
    if valid_ds is not None:
        valid_ds.encode_labels(vocab)

    tagger_config = TaggerConfig(
        model_id=base_model,
        # The tokenizer has already grown by $START and any other special
        # tokens, so its width is what the encoder has to match.
        encoder_vocab_size=len(tokenizer),
        label2id=vocab.label2id,
        max_length=max_length,
        label_smoothing=label_smoothing,
        p_dropout=p_dropout,
    )
    model = Tagger.from_base_encoder(base_model, tagger_config)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    precision = _resolve_precision(precision, device)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        args=TrainingArguments(
            output_dir=output_dir,
            n_epochs=epochs,
            n_cold_epochs=cold_epochs,
            batch_size=batch_size,
            grad_accumulation=grad_accumulation,
            lr=lr,
            cold_lr=cold_lr,
            scheduler=scheduler,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            eval_strategy="steps" if eval_steps else "epoch",
            eval_steps=eval_steps,
            early_stopping_patience=early_stopping_patience,
            num_workers=num_workers,
            log_every=log_every,
            gradient_checkpointing=gradient_checkpointing,
            precision=precision,
            device=device,
            seed=seed,
        ),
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
