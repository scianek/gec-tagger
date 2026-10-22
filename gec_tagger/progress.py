"""Rich display for training runs.

One bar per epoch shows step, loss, accuracy, LR and timing. Eval results,
checkpoint saves and early-stopping notices print above it and stay in the
scrollback.
"""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

# typing.Self is 3.11+. typing_extensions provides it on the 3.10 floor.
from typing_extensions import Self

# These log to stderr around the progress bar.
_NOISY_LOGGERS = (
    "filelock",
    "huggingface_hub",
    "sentencepiece",
    "tokenizers",
    "torch",
    "transformers",
    "urllib3",
)


@contextlib.contextmanager
def quiet(verbose: bool = False) -> Iterator[None]:
    """Hide library logs and warnings unless verbose."""
    if verbose:
        yield
        return

    previous = {name: logging.getLogger(name).level for name in _NOISY_LOGGERS}
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            yield
        finally:
            for name, level in previous.items():
                logging.getLogger(name).setLevel(level)


class TrainingUI:
    """Progress bars and log lines for Trainer.

    Bars are disabled without a terminal. The printed lines carry the numbers.
    """

    def __init__(self, verbose: bool = False, console: Console | None = None):
        self.verbose = verbose
        self.console = console or Console(highlight=False)
        self._progress = Progress(
            TextColumn("[bold]{task.description}"),
            # Fixed width leaves room for the metrics and ETA columns.
            BarColumn(bar_width=24),
            MofNCompleteColumn(),
            TextColumn("{task.fields[metrics]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(compact=True, elapsed_when_finished=False),
            console=self.console,
            transient=True,
            refresh_per_second=6,
            disable=not self.console.is_terminal,
        )
        self._started: dict[TaskID, float] = {}

    def __enter__(self) -> Self:
        self._progress.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._progress.stop()

    def task(self, description: str, total: int) -> TaskID:
        task = self._progress.add_task(description, total=total, metrics="")
        self._started[task] = time.monotonic()
        return task

    def advance(self, task: TaskID, metrics: str | None = None) -> None:
        if metrics is None:
            self._progress.advance(task)
        else:
            self._progress.update(task, advance=1, metrics=metrics)

    def fast_forward(self, task: TaskID, batches: int) -> None:
        """Advance a bar past batches a resumed run already trained.

        The clock restarts so elapsed and ETA cover only the remaining work.
        """
        if batches <= 0:
            return
        self._progress.advance(task, batches)
        now = time.monotonic()
        for task_state in self._progress.tasks:
            if task_state.id == task:
                task_state.start_time = now
                break
        self._started[task] = now

    def finish(self, task: TaskID) -> float:
        self._progress.remove_task(task)
        return time.monotonic() - self._started.pop(task, time.monotonic())

    @staticmethod
    def metrics(
        loss: float,
        accuracy: float,
        accuracy_d: float,
        lr: float | None = None,
        step: int | None = None,
    ) -> str:
        """Bar fields. Step is the optimizer step, as in checkpoint-N names."""
        parts = [] if step is None else [f"step {step}"]
        parts += [
            f"loss {loss:.4f}",
            f"acc {accuracy:.1%}",
            f"acc_d {accuracy_d:.1%}",
        ]
        if lr is not None:
            parts.append(f"lr {lr:.2e}")
        return " · ".join(parts)

    def epoch_done(
        self,
        *,
        epoch: int,
        n_epochs: int,
        phase: str,
        log: dict[str, float],
        steps: int,
        seconds: float,
    ) -> None:
        self.console.print(
            f"[green]✓[/green] epoch {epoch}/{n_epochs} · {phase} · "
            f"loss [bold]{log['loss']:.4f}[/bold] · "
            f"acc {log['accuracy']:.1%} · acc_d {log['accuracy_d']:.1%} · "
            f"{steps} steps · {seconds:.0f}s"
        )

    def evaluation(
        self,
        *,
        epoch: int,
        n_epochs: int,
        log: dict[str, float],
        step: int | None = None,
    ) -> None:
        where = f"step {step}" if step is not None else f"epoch {epoch}/{n_epochs}"
        edits = f" · f0.5 {log['f05']:.4f}" if "f05" in log else ""
        self.console.print(
            f"[cyan]◇[/cyan] eval {where} · "
            f"loss [bold]{log['loss']:.4f}[/bold] · "
            f"acc {log['accuracy']:.1%} · acc_d {log['accuracy_d']:.1%}{edits}"
        )

    def improved(
        self,
        *,
        where: str,
        metric: str,
        value: float,
        checkpoint: Path,
    ) -> None:
        name = "eval loss" if metric == "loss" else metric
        self.console.print(
            f"[green]★[/green] new best {name} {value:.4f} at {where} → {checkpoint}"
        )

    def patience(self, *, where: str, count: int, limit: int) -> None:
        dots = "●" * count + "○" * max(limit - count, 0)
        self.console.print(
            f"[yellow]◌[/yellow] no improvement at {where} · "
            f"patience [yellow]{dots}[/yellow] {count}/{limit}"
        )

    def stopping_early(self, *, where: str, count: int) -> None:
        self.console.print(
            f"[yellow]■[/yellow] stopping early: no new best in {count} evals "
            f"(last eval at {where})"
        )

    def notice(self, message: str) -> None:
        self.console.print(f"[dim]· {message}[/dim]")

    def resumed(self, *, checkpoint: Path, epoch: int, step: int) -> None:
        self.console.print(
            f"[cyan]↻[/cyan] resuming from {checkpoint} "
            f"(saved after epoch {epoch}, step {step})"
        )

    def summary(
        self,
        *,
        output_dir: Path,
        epochs_trained: int,
        n_epochs: int,
        best_eval_loss: float,
        metric: str = "loss",
        best_score: float = float("-inf"),
        best_checkpoint: Path | None = None,
    ) -> None:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="dim", justify="right")
        table.add_column()
        table.add_row("epochs", f"{epochs_trained}/{n_epochs}")
        if best_checkpoint is not None:
            name = "eval loss" if metric == "loss" else metric
            table.add_row(f"best {name}", f"{best_score:.4f}")
            if metric != "loss":
                table.add_row("eval loss", f"{best_eval_loss:.4f}")
            table.add_row("best checkpoint", str(best_checkpoint))
        table.add_row("model", str(output_dir))
        self.console.print(
            Panel(table, title="training complete", border_style="green", expand=False)
        )
