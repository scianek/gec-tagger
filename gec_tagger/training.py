"""Two-phase training: cold epochs on a frozen encoder, then full fine-tuning.

$START is passed as the first input word, so it gets its own supervised slot.
Leading insertions are tagged there.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

# torch ships GradScaler but its stub's __all__ does not list it.
from torch.amp import GradScaler  # pyright: ignore[reportPrivateImportUsage]
from torch.utils.data import DataLoader
from transformers import get_scheduler

from .metrics import GREATER_IS_BETTER, EditCounts, edit_counts, edits_from_tags
from .modeling import Tagger, _move_to_device
from .progress import TrainingUI, quiet

PathLike = str | Path

_PRECISION_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _resolve_precision(precision: str, device: torch.device) -> str:
    """Resolve "auto" to a dtype the device supports.

    bf16 is preferred because fp16 can overflow in LayerNorm-heavy encoders.
    """
    if precision != "auto":
        return precision
    if device.type != "cuda":
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def _resume_position(
    n_batches: int,
    grad_accumulation: int,
    saved_epoch: int,
    saved_step: int,
) -> tuple[int, int]:
    """Epoch to start from and the batches of it to skip, from a checkpoint.

    An epoch takes len(loader) // grad_accumulation steps. The scheduler
    and progress bar use the rounded-up count instead.
    """
    epoch_steps = max(n_batches // grad_accumulation, 1)
    steps_in_epoch = saved_step % epoch_steps
    if steps_in_epoch == 0 and saved_step > 0:
        return saved_epoch + 1, 0  # saved at the end of its epoch
    return saved_epoch, steps_in_epoch * grad_accumulation


# Values accepted by save_strategy and eval_strategy. "no" disables.
_STRATEGIES = ("no", "epoch", "steps")


@dataclass
class TrainingArguments:
    """Hyperparameters for Trainer. Label smoothing lives on TaggerConfig.

    metric_for_best_model names the score "best" refers to: "loss",
    "accuracy", "accuracy_d", or "f05", an exact-span edit F0.5 over the tag
    vocabulary (not the ERRANT or MaxMatch score a benchmark reports).

    eval_strategy picks when validation runs, and metric_for_best_model names
    the score "best" refers to: "loss", "accuracy", "accuracy_d" or "f05",
    the edit-level F0.5 GEC is judged by. greater_is_better overrides the
    direction inferred from the metric. load_best_model_at_end reloads the
    best checkpoint's weights once training finishes and writes that model to
    output_dir. Early stopping counts evaluations without a new best on the
    same score.

    overwrite_output_dir lets a fresh run reuse a directory that already
    holds checkpoints, clearing them first. It only applies to fresh runs:
    with resume_from_checkpoint="auto" or True, such a directory is resumed
    instead, and an explicit False without overwrite raises.

    resume_from_checkpoint="auto" (the default) continues from the latest
    checkpoint-<step> when output_dir holds one, and starts fresh when it does
    not, so the same call works before and after the first run. True is the
    strict form: it also resumes, but raises when there is nothing to resume
    from. None or False always start fresh, and a path resumes from that
    checkpoint. train()'s argument overrides this field.

    verbose=True shows library logs and warnings that training otherwise
    hides behind the progress display.
    """

    output_dir: PathLike
    overwrite_output_dir: bool = False

    save_strategy: str = "epoch"
    save_steps: int = 500
    save_total_limit: int | None = None

    eval_strategy: str = "epoch"
    eval_steps: int = 500

    metric_for_best_model: str = "loss"
    greater_is_better: bool | None = None
    load_best_model_at_end: bool = True

    resume_from_checkpoint: bool | PathLike | str | None = "auto"

    # The tagger's two-phase schedule.
    n_epochs: int = 10
    n_cold_epochs: int = 2
    batch_size: int = 16
    grad_accumulation: int = 1
    lr: float = 1e-5
    cold_lr: float = 1e-3
    scheduler: str = "linear"
    warmup_steps: int = 500
    weight_decay: float = 0.0
    early_stopping_patience: int = 0  # evaluations without a new best. 0 disables
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = False
    seed: int = 42
    num_workers: int = 0
    precision: str = "fp32"
    log_every: int = 100  # refresh metrics every N batches. 0 is every batch
    device: str | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.save_strategy not in _STRATEGIES:
            raise ValueError(
                f"save_strategy must be one of {list(_STRATEGIES)}, "
                f"got {self.save_strategy!r}"
            )
        if self.eval_strategy not in _STRATEGIES:
            raise ValueError(
                f"eval_strategy must be one of {list(_STRATEGIES)}, "
                f"got {self.eval_strategy!r}"
            )
        if self.save_strategy == "steps" and self.save_steps < 1:
            raise ValueError(f"save_steps must be at least 1, got {self.save_steps}")
        if self.eval_strategy == "steps" and self.eval_steps < 1:
            raise ValueError(f"eval_steps must be at least 1, got {self.eval_steps}")
        if self.metric_for_best_model not in GREATER_IS_BETTER:
            raise ValueError(
                "metric_for_best_model must be one of "
                f"{sorted(GREATER_IS_BETTER)}, got {self.metric_for_best_model!r}"
            )
        if self.greater_is_better is None:
            self.greater_is_better = GREATER_IS_BETTER[self.metric_for_best_model]
        if self.load_best_model_at_end:
            if self.save_strategy != self.eval_strategy:
                raise ValueError(
                    "load_best_model_at_end requires the save and eval strategy "
                    "to match, but found\n- Evaluation strategy: "
                    f"{self.eval_strategy}\n- Save strategy: {self.save_strategy}"
                )
            if self.save_strategy == "no":
                raise ValueError(
                    "load_best_model_at_end=True needs saving and evaluation; "
                    "set both strategies to 'epoch' or 'steps', or turn "
                    "load_best_model_at_end off"
                )
            if self.save_strategy == "steps" and self.save_steps % self.eval_steps:
                raise ValueError(
                    "load_best_model_at_end requires save_steps to be a round "
                    f"multiple of eval_steps, but found save_steps={self.save_steps} "
                    f"and eval_steps={self.eval_steps}"
                )
        if self.early_stopping_patience > 0 and self.eval_strategy == "no":
            raise ValueError(
                "early_stopping_patience needs an eval_strategy other than 'no'"
            )
        if self.n_epochs < 1:
            raise ValueError(f"n_epochs must be at least 1, got {self.n_epochs}")
        if self.precision not in ("fp32", "auto", *_PRECISION_DTYPES):
            raise ValueError(
                "precision must be one of "
                f"{sorted(('fp32', 'auto', *_PRECISION_DTYPES))}, "
                f"got {self.precision!r}"
            )
        if self.n_cold_epochs < 0 or self.n_cold_epochs > self.n_epochs:
            raise ValueError(
                "n_cold_epochs must satisfy 0 <= n_cold_epochs <= n_epochs, "
                f"got n_cold_epochs={self.n_cold_epochs}, n_epochs={self.n_epochs}"
            )


class Trainer:
    """Two-phase trainer. The tokenizer must already hold $START."""

    def __init__(
        self,
        model: Tagger,
        tokenizer,
        train_dataset,
        eval_dataset=None,
        args: TrainingArguments | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.args = args or TrainingArguments(output_dir="runs/default")

        # Tokenizers' fork warnings corrupt the progress display.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        device_str = self.args.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(device_str)
        self.args.precision = _resolve_precision(self.args.precision, self.device)
        if self.args.precision != "fp32" and self.device.type != "cuda":
            raise ValueError(
                f"precision={self.args.precision!r} requires a CUDA device, "
                f"got device={self.device}"
            )

        self.ui = TrainingUI(verbose=self.args.verbose)
        self.history: dict[str, list] = {"train": [], "eval": []}
        self.best_score: float = self._initial_score()
        self.best_eval_loss: float = float("inf")
        self.best_model_checkpoint: Path | None = None
        self.global_step = 0
        self.patience_counter = 0
        self._last_saved_step: int | None = None
        self._stop_training = False

    def train(
        self,
        resume_from_checkpoint: bool | PathLike | str | None = None,
    ) -> dict[str, Any]:
        """Run the full two-phase schedule and return a summary dict.

        None falls back to TrainingArguments.resume_from_checkpoint. The other
        values are described there.
        """
        self.ui = TrainingUI(verbose=self.args.verbose)
        with quiet(self.args.verbose), self.ui:
            summary = self._train(resume_from_checkpoint)
        self.ui.summary(
            output_dir=Path(self.args.output_dir),
            epochs_trained=summary["epochs_trained"],
            n_epochs=self.args.n_epochs,
            best_eval_loss=self.best_eval_loss,
            metric=self.args.metric_for_best_model,
            best_score=self.best_score,
            best_checkpoint=self.best_model_checkpoint,
        )
        return summary

    def _train(
        self,
        resume_from_checkpoint: bool | PathLike | str | None,
    ) -> dict[str, Any]:
        args = self.args
        self._seed_everything(args.seed)
        self.history = {"train": [], "eval": []}
        self.best_score = self._initial_score()
        self.best_eval_loss = float("inf")
        self.best_model_checkpoint = None
        self.global_step = 0
        self.patience_counter = 0
        self._last_saved_step = None
        self._stop_training = False

        output_dir = Path(args.output_dir)
        self._check_metric()
        checkpoint = self._resolve_resume(resume_from_checkpoint)
        self._prepare_output_dir(output_dir, checkpoint is not None)
        with open(output_dir / "training_args.json", "w", encoding="utf-8") as f:
            json.dump(asdict(args), f, indent=2, default=str)

        trainer_state = None
        if checkpoint is not None:
            trainer_state = self._load_trainer_state(checkpoint)
            self._load_model_state(checkpoint)
            self.ui.resumed(
                checkpoint=checkpoint,
                epoch=int(trainer_state["epoch"]) + 1,
                step=int(trainer_state["global_step"]),
            )

        train_loader = self._make_loader(self.train_dataset, shuffle=True)
        eval_loader = None
        if self.eval_dataset is not None and args.eval_strategy != "no":
            eval_loader = self._make_loader(self.eval_dataset, shuffle=False)

        _move_to_device(self.model, self.device)
        if args.gradient_checkpointing:
            self.model.bert.gradient_checkpointing_enable()
        optimizer = self._build_optimizer()

        n_warm_epochs = args.n_epochs - args.n_cold_epochs
        steps_per_epoch = math.ceil(len(train_loader) / args.grad_accumulation)
        total_warm_steps = steps_per_epoch * n_warm_epochs
        lr_scheduler = None
        if total_warm_steps > 0:
            lr_scheduler = get_scheduler(
                name=args.scheduler,
                optimizer=optimizer,
                num_warmup_steps=args.warmup_steps,
                num_training_steps=total_warm_steps,
            )

        autocast_dtype = _PRECISION_DTYPES.get(args.precision)
        scaler = GradScaler(
            self.device.type, enabled=args.precision == "fp16"
        )

        start_epoch = 0
        batches_to_skip = 0
        if trainer_state is not None:
            optimizer.load_state_dict(trainer_state["optimizer"])
            if lr_scheduler is not None and trainer_state["scheduler"] is not None:
                lr_scheduler.load_state_dict(trainer_state["scheduler"])
            scaler.load_state_dict(trainer_state["scaler"])
            self.global_step = int(trainer_state["global_step"])
            self.best_eval_loss = float(trainer_state["best_eval_loss"])
            saved_metric = trainer_state.get("metric", "loss")
            if saved_metric == args.metric_for_best_model:
                self.best_score = float(
                    trainer_state.get("best_score", trainer_state["best_eval_loss"])
                )
            else:
                # The old best is for a different metric, so it can't be compared.
                self.ui.notice(
                    f"checkpoint selected on {saved_metric} · "
                    f"best {args.metric_for_best_model} restarts from here"
                )
            self.patience_counter = int(trainer_state["patience_counter"])
            self.history = trainer_state["history"]
            saved_best = trainer_state.get("best_model_checkpoint")
            self.best_model_checkpoint = Path(saved_best) if saved_best else None
            self._restore_rng(trainer_state["rng"])

            # A step-strategy checkpoint can land mid-epoch. Resuming at the
            # next epoch would drop the rest of this one.
            start_epoch, batches_to_skip = _resume_position(
                n_batches=len(train_loader),
                grad_accumulation=args.grad_accumulation,
                saved_epoch=int(trainer_state["epoch"]),
                saved_step=int(trainer_state["global_step"]),
            )

            if start_epoch >= args.n_cold_epochs:
                self.model.unfreeze_encoder()

        if start_epoch >= args.n_epochs:
            self.ui.notice(
                f"checkpoint already finished epoch {args.n_epochs}/"
                f"{args.n_epochs} · nothing left to train"
            )
            return self._summary(output_dir)

        for epoch in range(start_epoch, args.n_epochs):
            cold = epoch < args.n_cold_epochs
            if cold:
                self.model.freeze_encoder()
                self._set_lr(optimizer, args.cold_lr)
            elif epoch == args.n_cold_epochs and batches_to_skip == 0:
                # A mid-epoch resume already ran this transition. Repeating it
                # would overwrite the learning rate the scheduler restored.
                self.model.unfreeze_encoder()
                self._set_lr(optimizer, args.lr)
                self.patience_counter = 0

            phase = "cold" if cold else "warm"
            train_log, train_seconds = self._run_epoch(
                loader=train_loader,
                optimizer=optimizer,
                # Cold epochs hold cold_lr. Stepping the scheduler would
                # overwrite it and consume the warmup budget.
                lr_scheduler=lr_scheduler if not cold else None,
                scaler=scaler,
                autocast_dtype=autocast_dtype,
                epoch=epoch,
                training=True,
                eval_loader=eval_loader,
                batches_to_skip=batches_to_skip,
            )
            batches_to_skip = 0
            self.history["train"].append({"epoch": epoch, "phase": phase, **train_log})
            self.ui.epoch_done(
                epoch=epoch + 1,
                n_epochs=args.n_epochs,
                phase=phase,
                log=train_log,
                steps=steps_per_epoch,
                seconds=train_seconds,
            )

            stop = self._stop_training
            if eval_loader is not None and args.eval_strategy == "epoch":
                eval_log = self._evaluate(eval_loader, epoch, autocast_dtype)
                stop = (
                    self._track(
                        eval_log,
                        epoch=epoch,
                        step=self.global_step,
                        cold=cold,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        scaler=scaler,
                    )
                    or stop
                )

            if args.save_strategy == "epoch" and self.global_step > 0:
                self._save_checkpoint(
                    epoch=epoch,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    scaler=scaler,
                )
            self._write_history(output_dir / "log.json")

            if stop:
                break

        self._finish(output_dir)
        return self._summary(output_dir)

    def _summary(self, output_dir: Path) -> dict[str, Any]:
        return {
            "output_dir": str(output_dir),
            "n_epochs": self.args.n_epochs,
            "epochs_trained": len(self.history["train"]),
            "best_eval_loss": self.best_eval_loss,
            "metric_for_best_model": self.args.metric_for_best_model,
            "best_score": self.best_score,
            "best_model_checkpoint": (
                None
                if self.best_model_checkpoint is None
                else str(self.best_model_checkpoint)
            ),
        }

    def _finish(self, output_dir: Path) -> None:
        """Leave a loadable model in output_dir, best weights when enabled."""
        if self.args.load_best_model_at_end and self.best_model_checkpoint is not None:
            self._load_model_state(self.best_model_checkpoint)
            _move_to_device(self.model, self.device)
            self.ui.notice(f"loaded best checkpoint {self.best_model_checkpoint}")
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        self._write_state_json(output_dir, self._last_epoch())

    def _last_epoch(self) -> int | None:
        if not self.history["train"]:
            return None
        return int(self.history["train"][-1]["epoch"])

    def _initial_score(self) -> float:
        if self.args.greater_is_better:
            return float("-inf")
        return float("inf")

    def _is_improvement(self, log: dict[str, float]) -> bool:
        value = log.get(self.args.metric_for_best_model)
        if value is None:
            return False
        if self.args.greater_is_better:
            return value > self.best_score
        return value < self.best_score

    def _check_metric(self) -> None:
        """F0.5 is scored against gold tags, which only TaggerDataset keeps."""
        if self.args.metric_for_best_model != "f05":
            return
        if self.eval_dataset is None or not hasattr(self.eval_dataset, "gold_tags"):
            raise ValueError(
                "metric_for_best_model='f05' needs an eval_dataset built by "
                "load_dataset(), so the gold tags can be recovered"
            )

    def _evaluate(
        self,
        loader: DataLoader,
        epoch: int,
        autocast_dtype: torch.dtype | None,
        step: int | None = None,
    ) -> dict[str, float]:
        log, _ = self._run_epoch(
            loader=loader,
            optimizer=None,
            lr_scheduler=None,
            scaler=None,
            autocast_dtype=autocast_dtype,
            epoch=epoch,
            training=False,
            gold_dataset=self.eval_dataset,
        )
        entry: dict[str, float] = {"epoch": epoch}
        if step is not None:
            entry["step"] = step
        entry.update(log)
        self.history["eval"].append(entry)
        self.ui.evaluation(
            epoch=epoch + 1, n_epochs=self.args.n_epochs, log=log, step=step
        )
        return log

    def _track(
        self,
        eval_log: dict[str, float],
        *,
        epoch: int,
        step: int,
        cold: bool,
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        scaler: GradScaler,
    ) -> bool:
        """Track one evaluation. True means training should stop.

        Cold evaluations can't own the best checkpoint or count against
        patience.
        """
        args = self.args
        where = (
            f"epoch {epoch + 1}/{args.n_epochs}"
            if args.eval_strategy == "epoch"
            else f"step {step}"
        )
        improved = not cold and self._is_improvement(eval_log)
        if improved:
            self.best_score = eval_log[args.metric_for_best_model]
            self.best_eval_loss = eval_log["loss"]
            if args.save_strategy != "no":
                self.best_model_checkpoint = self._save_checkpoint(
                    epoch=epoch,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    scaler=scaler,
                )
                self.ui.improved(
                    where=where,
                    metric=args.metric_for_best_model,
                    value=self.best_score,
                    checkpoint=self.best_model_checkpoint,
                )
        if cold:
            return False
        if improved:
            self.patience_counter = 0
            return False

        self.patience_counter += 1
        if args.early_stopping_patience <= 0:
            return False
        self.ui.patience(
            where=where,
            count=self.patience_counter,
            limit=args.early_stopping_patience,
        )
        if self.patience_counter < args.early_stopping_patience:
            return False
        self.ui.stopping_early(where=where, count=self.patience_counter)
        return True

    def _prepare_output_dir(self, output_dir: Path, resuming: bool) -> None:
        """Refuse to reuse a directory holding another run's checkpoints."""
        existing = (
            [
                path
                for path in output_dir.glob("checkpoint-*")
                if path.name.removeprefix("checkpoint-").isdigit() and path.is_dir()
            ]
            if output_dir.exists()
            else []
        )
        if not resuming and existing:
            if not self.args.overwrite_output_dir:
                raise ValueError(
                    f"Output directory ({output_dir}) already exists and contains "
                    "checkpoints. Use overwrite_output_dir=True or "
                    "resume_from_checkpoint=True."
                )
            for path in existing:
                shutil.rmtree(path, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_resume(
        self, resume_from_checkpoint: bool | PathLike | str | None
    ) -> Path | None:
        """Checkpoint to resume from, or None for a fresh run."""
        requested = (
            self.args.resume_from_checkpoint
            if resume_from_checkpoint is None
            else resume_from_checkpoint
        )
        if requested is None or requested is False:
            return None
        if requested is True:
            checkpoint = self._find_last_checkpoint(Path(self.args.output_dir))
            if checkpoint is None:
                raise ValueError(
                    "resume_from_checkpoint=True, but no checkpoint-* directory "
                    f"was found in {self.args.output_dir}"
                )
            return checkpoint
        if requested == "auto":
            return self._find_last_checkpoint(Path(self.args.output_dir))
        path = Path(requested)
        if not path.exists():
            raise ValueError(f"checkpoint not found: {path}")
        return path

    @staticmethod
    def _find_last_checkpoint(output_dir: Path) -> Path | None:
        """The highest-numbered checkpoint-<step> in output_dir."""
        checkpoints = [
            (int(path.name.removeprefix("checkpoint-")), path)
            for path in output_dir.glob("checkpoint-*")
            if path.name.removeprefix("checkpoint-").isdigit() and path.is_dir()
        ]
        if not checkpoints:
            return None
        return max(checkpoints)[1]

    def evaluate(self) -> dict[str, float]:
        if self.eval_dataset is None:
            raise ValueError("evaluate() requires an eval_dataset")
        eval_loader = self._make_loader(self.eval_dataset, shuffle=False)
        self._check_metric()
        with quiet(self.args.verbose), self.ui:
            metrics, _ = self._run_epoch(
                loader=eval_loader,
                optimizer=None,
                lr_scheduler=None,
                scaler=None,
                autocast_dtype=_PRECISION_DTYPES.get(self.args.precision),
                epoch=0,
                training=False,
                gold_dataset=self.eval_dataset,
                label="evaluate",
            )
        return metrics

    def _make_loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=shuffle,
            num_workers=self.args.num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def _run_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer | None,
        lr_scheduler,
        scaler: GradScaler | None,
        autocast_dtype: torch.dtype | None,
        epoch: int,
        training: bool,
        eval_loader: DataLoader | None = None,
        label: str | None = None,
        gold_dataset=None,
        batches_to_skip: int = 0,
    ) -> tuple[dict[str, float], float]:
        """One pass over loader: averaged metrics plus seconds spent.

        gold_dataset is the TaggerDataset behind loader. When given, eval also
        scores edit-level F0.5 against its gold tags.
        """
        args = self.args
        cold = epoch < args.n_cold_epochs
        accum = args.grad_accumulation if training else 1
        totals = {"loss": 0.0, "accuracy": 0.0, "accuracy_d": 0.0}
        n_batches = 0
        can_score_edits = gold_dataset is not None and hasattr(
            gold_dataset, "gold_tags"
        )
        counts = EditCounts() if can_score_edits else None
        row = 0

        if training:
            self.model.train()
        else:
            self.model.eval()

        if label is None:
            kind = "train" if training else "eval"
            label = f"{kind} · epoch {epoch + 1}/{args.n_epochs}"
            if training:
                label += f" · {'cold' if cold else 'warm'}"
        task = self.ui.task(label, total=len(loader))
        if batches_to_skip:
            # Advance in one call: ticking per batch corrupts rich's speed estimate.
            self.ui.fast_forward(task, batches_to_skip)
        for step, batch in enumerate(loader):
            if step < batches_to_skip:
                continue
            batch = {
                k: v.to(self.device, non_blocking=self.device.type == "cuda")
                for k, v in batch.items()
            }
            with torch.autocast(
                device_type=self.device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                outputs = self.model(**batch)
                loss = outputs.loss
                if training and accum > 1:
                    loss = loss / accum

            if training:
                assert optimizer is not None and scaler is not None
                scaler.scale(loss).backward()
                if (step + 1) % accum == 0:
                    if args.max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), args.max_grad_norm
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if lr_scheduler is not None:
                        lr_scheduler.step()
                    self.global_step += 1

                    if (
                        args.save_strategy == "steps"
                        and self.global_step > 0
                        and self.global_step % args.save_steps == 0
                    ):
                        self._save_checkpoint(
                            epoch=epoch,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            scaler=scaler,
                        )

                    if (
                        eval_loader is not None
                        and args.eval_strategy == "steps"
                        and self.global_step % args.eval_steps == 0
                    ):
                        eval_log = self._evaluate(
                            eval_loader, epoch, autocast_dtype, step=self.global_step
                        )
                        self.model.train()
                        if self._track(
                            eval_log,
                            epoch=epoch,
                            step=self.global_step,
                            cold=cold,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            scaler=scaler,
                        ):
                            self._stop_training = True
                            break

            totals["loss"] += loss.item() * (accum if training else 1)
            totals["accuracy"] += outputs.accuracy.item()
            totals["accuracy_d"] += outputs.accuracy_d.item()
            n_batches += 1

            if counts is not None:
                counts += self._f05_counts(batch, outputs, gold_dataset, row)
            row += len(batch["input_ids"])

            if (
                args.log_every == 0
                or step == 0  # a bar without numbers looks stuck
                or (step + 1) % args.log_every == 0
                or step + 1 == len(loader)
            ):
                self.ui.advance(
                    task,
                    self.ui.metrics(
                        totals["loss"] / n_batches,
                        totals["accuracy"] / n_batches,
                        totals["accuracy_d"] / n_batches,
                        None if optimizer is None else optimizer.param_groups[0]["lr"],
                        step=self.global_step,
                    ),
                )
            else:
                self.ui.advance(task)

        # A trailing partial group never reached an optimizer step, so drop
        # its gradients instead of carrying them into the next epoch.
        if training and len(loader) % accum != 0:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)

        log = {k: v / max(n_batches, 1) for k, v in totals.items()}
        if counts is not None:
            log["f05"] = counts.f_beta(0.5)
        return log, self.ui.finish(task)

    def _f05_counts(self, batch, outputs, gold_dataset, row: int) -> EditCounts:
        """Edit matches for one eval batch, by plain argmax."""
        pred_ids = outputs.logits_labels.argmax(dim=-1)
        id2label = self.model.config.id2label
        counts = EditCounts()
        for offset in range(len(batch["input_ids"])):
            tokens, gold_tags = gold_dataset.gold_tags(row + offset)
            slots = batch["word_masks"][offset].nonzero(as_tuple=True)[0]
            pred_tags = [id2label[int(pred_ids[offset, slot])] for slot in slots]
            counts += edit_counts(
                edits_from_tags(tokens, gold_tags),
                edits_from_tags(tokens, pred_tags[: len(tokens)]),
            )
        return counts

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Built before the encoder unfreezes, so frozen params are in it too."""
        args = self.args
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if param.ndim <= 1 or name.endswith("bias"):
                no_decay.append(param)
            else:
                decay.append(param)
        groups = [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=args.lr)

    @staticmethod
    def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = lr

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _save_checkpoint(
        self,
        *,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        scaler: GradScaler,
    ) -> Path:
        """Write output_dir/checkpoint-<global_step> and prune old ones."""
        output_dir = Path(self.args.output_dir)
        path = output_dir / f"checkpoint-{self.global_step}"
        path.mkdir(parents=True, exist_ok=True)
        if self._last_saved_step != self.global_step:
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
            self._last_saved_step = self.global_step
        self._save_trainer_state(path, optimizer, lr_scheduler, scaler, epoch)
        self._rotate_checkpoints(output_dir, self.args.save_total_limit)
        self.ui.notice(f"Saved checkpoint to {path.name}")
        return path

    def _rotate_checkpoints(self, output_dir: Path, limit: int | None) -> None:
        """Delete all but the newest limit checkpoints, keeping the best one."""
        if limit is None or limit <= 0:
            return
        checkpoints = sorted(
            (int(path.name.removeprefix("checkpoint-")), path)
            for path in output_dir.glob("checkpoint-*")
            if path.name.removeprefix("checkpoint-").isdigit() and path.is_dir()
        )
        newest = {path for _, path in checkpoints[-limit:]}
        for _, path in checkpoints:
            if path in newest or path == self.best_model_checkpoint:
                continue
            shutil.rmtree(path, ignore_errors=True)

    def _save_trainer_state(
        self,
        path: Path,
        optimizer: torch.optim.Optimizer,
        lr_scheduler,
        scaler: GradScaler,
        epoch: int,
    ) -> None:
        state = {
            "version": 2,
            "epoch": epoch,
            "global_step": self.global_step,
            "best_eval_loss": self.best_eval_loss,
            "best_score": self.best_score,
            "metric": self.args.metric_for_best_model,
            "best_model_checkpoint": (
                None
                if self.best_model_checkpoint is None
                else str(self.best_model_checkpoint)
            ),
            "patience_counter": self.patience_counter,
            "history": self.history,
            "optimizer": optimizer.state_dict(),
            "scheduler": None if lr_scheduler is None else lr_scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            },
        }
        torch.save(state, path / "trainer_state.pt")
        self._write_state_json(path, epoch)

    def _write_state_json(self, path: Path, epoch: int | None) -> None:
        state = {
            "global_step": self.global_step,
            "epoch": epoch,
            "best_metric": self.args.metric_for_best_model,
            "best_metric_value": (
                self.best_score if math.isfinite(self.best_score) else None
            ),
            "best_model_checkpoint": (
                None
                if self.best_model_checkpoint is None
                else str(self.best_model_checkpoint)
            ),
            "eval_history": self.history["eval"],
        }
        with open(path / "trainer_state.json", "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    @staticmethod
    def _load_trainer_state(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise ValueError(f"checkpoint not found: {path}")
        state_path = path / "trainer_state.pt"
        if not state_path.exists():
            raise ValueError(
                f"{path} has no trainer_state.pt; resume from a checkpoint-N "
                "directory written by this Trainer"
            )
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("version") not in (1, 2):
            raise ValueError(
                f"unsupported trainer state version in {state_path}: "
                f"{state.get('version')}"
            )
        return state

    def _load_model_state(self, path: Path) -> None:
        self.model = type(self.model).from_pretrained(path)

    @staticmethod
    def _restore_rng(rng: dict[str, Any]) -> None:
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda"):
            torch.cuda.set_rng_state_all(rng["cuda"])

    def _write_history(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
