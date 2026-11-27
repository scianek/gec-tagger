"""Command line interface: training from a spec, prediction, evaluation and
ONNX export.

    gec-tagger train spec.yaml
    gec-tagger predict runs/exp1 "He have car ."
    gec-tagger eval runs/exp1 --m2 dev.m2 --metric errant
    gec-tagger export runs/exp1 runs/exp1-onnx --quantize int8

A spec is a flat mapping of ``train_tagger()`` keyword arguments, written as
YAML (``.yaml``/``.yml``) or TOML (``.toml``). Flags override single values
without editing the file.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Nothing heavy at import time: torch and transformers cost seconds to load,
# and "gec-tagger --help" should not pay for them. Each subcommand imports
# what it runs, and the package __init__ defers its exports the same way.
if TYPE_CHECKING:
    from .types import CorrectionResult

__all__ = ["main"]

_PRECISIONS = ("fp32", "fp16", "bf16", "auto")
_RESUME_MODES = {"auto": "auto", "true": True, "false": False}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gec-tagger",
        description="Train, run and export grammatical error correction taggers.",
    )
    subparsers = parser.add_subparsers(dest="command")

    train = subparsers.add_parser(
        "train", help="train from a YAML or TOML spec of train_tagger() settings"
    )
    train.add_argument("config", type=Path, help="spec file (.yaml, .yml or .toml)")
    # argparse.SUPPRESS keeps flags that were not given out of the namespace, so
    # only the ones the user typed override the spec.
    train.add_argument("--output-dir", type=Path, default=argparse.SUPPRESS)
    train.add_argument("--base-model", default=argparse.SUPPRESS)
    train.add_argument("--epochs", type=int, default=argparse.SUPPRESS)
    train.add_argument("--batch-size", type=int, default=argparse.SUPPRESS)
    train.add_argument("--lr", type=float, default=argparse.SUPPRESS)
    train.add_argument("--device", default=argparse.SUPPRESS)
    train.add_argument("--precision", choices=_PRECISIONS, default=argparse.SUPPRESS)
    train.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    train.add_argument("--valid-size", type=int, default=argparse.SUPPRESS)
    train.add_argument("--keep-ratio", type=float, default=argparse.SUPPRESS)
    train.add_argument(
        "--resume",
        choices=tuple(_RESUME_MODES),
        default=argparse.SUPPRESS,
        help="auto continues when output_dir holds a checkpoint, true raises "
        "without one, false starts fresh",
    )
    train.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS)
    train.set_defaults(handler=_train)

    predict = subparsers.add_parser(
        "predict", help="correct text, or start a prompt when text is omitted"
    )
    predict.add_argument("checkpoint", type=Path, help="checkpoint or ONNX directory")
    predict.add_argument(
        "text", nargs="*", help="sentence to correct; omit for an interactive prompt"
    )
    predict.add_argument(
        "--iterations",
        dest="n_iterations",
        type=int,
        default=argparse.SUPPRESS,
        help="cap on correction passes",
    )
    predict.add_argument(
        "--keep-confidence",
        type=float,
        default=argparse.SUPPRESS,
        help="higher is safer",
    )
    predict.add_argument(
        "--min-error-prob",
        type=float,
        default=argparse.SUPPRESS,
        help="detection threshold per sentence",
    )
    predict.add_argument("--batch-size", type=int, default=argparse.SUPPRESS)
    predict.add_argument("--device", default=argparse.SUPPRESS)
    predict.add_argument(
        "--pretokenized",
        action="store_true",
        default=argparse.SUPPRESS,
        help="input is already whitespace-tokenized, as in the benchmark files",
    )
    predict.set_defaults(handler=_predict)

    evaluate_parser = subparsers.add_parser(
        "eval", help="score a checkpoint against an M2 gold file"
    )
    evaluate_parser.add_argument(
        "checkpoint", type=Path, help="checkpoint or ONNX directory"
    )
    evaluate_parser.add_argument(
        "--m2",
        type=Path,
        required=True,
        help="gold M2 file (CoNLL-2014, BEA-2019)",
    )
    evaluate_parser.add_argument(
        "--metric",
        choices=("m2", "errant"),
        default="m2",
        help="maxmatch for CoNLL, errant for BEA",
    )
    evaluate_parser.add_argument(
        "--beta", type=float, default=0.5, help="recall weight of F-beta"
    )
    evaluate_parser.add_argument(
        "--no-reextract-gold",
        dest="reextract_gold",
        action="store_false",
        default=None,
        help="score ERRANT against the M2 annotations as written, instead of "
        "re-extracting gold edits from the corrected sentences (the default, "
        "and the convention published BEA-2019 numbers use)",
    )
    evaluate_parser.add_argument(
        "--limit", type=int, default=None, help="score only the first N sentences"
    )
    evaluate_parser.add_argument("--batch-size", type=int, default=128)
    evaluate_parser.add_argument(
        "--iterations", dest="n_iterations", type=int, default=5
    )
    evaluate_parser.add_argument("--keep-confidence", type=float, default=0.0)
    evaluate_parser.add_argument("--min-error-prob", type=float, default=0.0)
    evaluate_parser.add_argument("--device", default=None)
    evaluate_parser.add_argument(
        "--output", type=Path, default=None, help="write the corrected sentences here"
    )
    evaluate_parser.add_argument(
        "--tune",
        action="store_true",
        help="sweep keep_confidence and min_error_prob, keeping the best pair",
    )
    evaluate_parser.add_argument(
        "--keep-confidence-grid", type=float, nargs="+", default=None
    )
    evaluate_parser.add_argument(
        "--min-error-prob-grid", type=float, nargs="+", default=None
    )
    evaluate_parser.set_defaults(handler=_eval)

    export = subparsers.add_parser(
        "export", help="write a checkpoint out as a self-contained ONNX directory"
    )
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output_dir", type=Path)
    export.add_argument(
        "--quantize", choices=("int8", "fp16"), default=None, help="weight precision"
    )
    export.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    export.set_defaults(handler=_export)

    return parser


def _load_spec(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        import yaml

        with open(path, encoding="utf-8") as handle:
            spec = yaml.safe_load(handle) or {}
    elif suffix == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            # Only installed on the 3.10 floor, so the type checker cannot see it.
            import tomli as tomllib  # pyright: ignore[reportMissingImports]

        with open(path, "rb") as handle:
            spec = tomllib.load(handle)
    else:
        raise ValueError(f"unsupported spec {path}: expected .yaml, .yml or .toml")

    if not isinstance(spec, dict):
        raise TypeError(f"{path} must hold a mapping of train_tagger() settings")
    return spec


def _pairs(value: Any) -> Any:
    """YAML lists for train/valid become the tuples train_tagger() expects.

    A list of dataset paths or mappings is left alone. Only a nested list,
    which is one (source, target) pair, becomes a tuple.
    """
    if isinstance(value, list):
        return [
            tuple(item) if isinstance(item, (list, tuple)) else item for item in value
        ]
    return value


def _train(args: argparse.Namespace) -> int:
    from .pipeline import train_tagger

    spec = _load_spec(args.config)
    # YAML 1.1, which PyYAML implements, reads the bare "no" in
    # "save_strategy: no" as False. The setting wants the string.
    for key in ("save_strategy", "eval_strategy"):
        if spec.get(key) is False:
            spec[key] = "no"

    overrides = {
        key: value
        for key, value in vars(args).items()
        if key not in ("command", "config", "handler")
    }
    if "resume" in overrides:
        overrides["resume_from_checkpoint"] = _RESUME_MODES[overrides.pop("resume")]
    spec.update(overrides)

    for key in ("train", "valid"):
        if key in spec:
            spec[key] = _pairs(spec[key])
    if "output_dir" not in spec:
        raise ValueError(f"{args.config} needs an output_dir")

    result = train_tagger(**spec)
    print(f"best checkpoint: {result.best}")
    return 0


def _format_result(result: CorrectionResult) -> str:
    lines = [f"original : {result.original}", f"corrected: {result.corrected}"]
    if not result.edits:
        lines.append("edits    : none")
        return "\n".join(lines)

    lines.append(f"edits    : {len(result.edits)} over {result.iterations} pass(es)")
    for edit in result.edits:
        source = edit.source_token or "(start)"
        lines.append(
            f"  [{edit.token_index}] {source} -> {edit.tag} (pass {edit.iteration + 1})"
        )
    return "\n".join(lines)


def _predict(args: argparse.Namespace) -> int:
    import torch

    from .predictor import Predictor

    options = {
        key: value
        for key, value in vars(args).items()
        if key not in ("command", "checkpoint", "text", "handler", "pretokenized")
    }
    if "device" in options:
        options["device"] = torch.device(options["device"])

    predictor = Predictor.from_pretrained(args.checkpoint, **options)
    # Natural text unless told otherwise, so typed punctuation needs no spaces.
    pretokenized = getattr(args, "pretokenized", False)

    if args.text:
        print(_format_result(predictor(" ".join(args.text), pretokenized=pretokenized)))
        return 0

    print("Type a sentence to correct it. 'exit' or Ctrl+C stops.")
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.strip().lower() in ("exit", "quit"):
            return 0
        if line.strip():
            print(_format_result(predictor(line, pretokenized=pretokenized)))


def _format_score(result) -> str:
    head = (
        f"{result.metric.upper()} F{result.beta:g} = {result.f_beta * 100:.2f} | "
        f"P = {result.precision * 100:.2f} | R = {result.recall * 100:.2f}"
    )
    parts = [f"{result.n_sentences:,} sentences"]
    if result.n_tokens:
        parts.append(f"{result.n_tokens:,} tokens")
    if result.tokens_per_second is not None:
        parts.append(f"{result.tokens_per_second:,.0f} tok/s")
    parts.append(f"tp {result.tp:,} fp {result.fp:,} fn {result.fn:,}")
    return f"{head}\n{' | '.join(parts)}"


def _eval(args: argparse.Namespace) -> int:
    import torch

    from .evaluation import (
        DEFAULT_KEEP_CONFIDENCE_GRID,
        DEFAULT_MIN_ERROR_PROB_GRID,
        evaluate,
        tune_inference_params,
    )
    from .predictor import Predictor

    if not args.m2.is_file():
        raise FileNotFoundError(f"M2 file not found: {args.m2}")

    predictor = Predictor.from_pretrained(
        args.checkpoint,
        batch_size=args.batch_size,
        n_iterations=args.n_iterations,
        keep_confidence=args.keep_confidence,
        min_error_prob=args.min_error_prob,
        device=torch.device(args.device) if args.device else None,
    )

    if not args.tune:
        result = evaluate(
            predictor,
            args.m2,
            metric=args.metric,
            beta=args.beta,
            limit=args.limit,
            predictions_out=args.output,
            reextract_gold=args.reextract_gold,
        )
        print(_format_score(result))
        return 0

    print(f"tuning keep_confidence / min_error_prob on {args.m2} ({args.metric})")
    best_so_far = -1.0

    def report(trial) -> None:
        nonlocal best_so_far
        if trial.result.f_beta <= best_so_far:
            return
        best_so_far = trial.result.f_beta
        print(
            f"  keep_confidence={trial.keep_confidence:g} "
            f"min_error_prob={trial.min_error_prob:g} -> "
            f"F{trial.result.beta:g} = {trial.result.f_beta * 100:.2f} "
            f"(P {trial.result.precision * 100:.2f} / "
            f"R {trial.result.recall * 100:.2f})"
        )

    tuned = tune_inference_params(
        predictor,
        args.m2,
        metric=args.metric,
        beta=args.beta,
        limit=args.limit,
        keep_confidence_grid=(
            args.keep_confidence_grid or DEFAULT_KEEP_CONFIDENCE_GRID
        ),
        min_error_prob_grid=args.min_error_prob_grid or DEFAULT_MIN_ERROR_PROB_GRID,
        predictions_out=args.output,
        on_trial=report,
        reextract_gold=args.reextract_gold,
    )
    print(
        f"\nbest: keep_confidence={tuned.keep_confidence:g} "
        f"min_error_prob={tuned.min_error_prob:g}"
    )
    print(_format_score(tuned.best))
    return 0


def _export(args: argparse.Namespace) -> int:
    from .export import export_to_onnx

    output = export_to_onnx(
        args.checkpoint,
        args.output_dir,
        quantize=args.quantize,
        opset_version=args.opset,
    )
    print(f"wrote {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 2

    try:
        return args.handler(args)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
