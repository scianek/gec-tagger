"""CLI: subcommand parsing, spec merging and dispatch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from gec_tagger import cli, pipeline
from gec_tagger import evaluation as evaluation_module
from gec_tagger import export as export_module
from gec_tagger import predictor as predictor_module
from gec_tagger.evaluation import EvaluationResult, TuningResult, TuningTrial


def _parse(argv):
    return cli._parser().parse_args(argv)


class StubResult(SimpleNamespace):
    pass


class StubPredictor:
    seen_kwargs: ClassVar[dict] = {}
    seen_calls: ClassVar[list] = []

    @classmethod
    def from_pretrained(cls, checkpoint, **kwargs):
        cls.seen_kwargs = {"checkpoint": checkpoint, **kwargs}
        return cls()

    def __call__(self, sentence, pretokenized=False):
        StubPredictor.seen_calls.append(
            {"sentence": sentence, "pretokenized": pretokenized}
        )
        return StubResult(
            original=sentence,
            corrected=sentence.replace("have", "has"),
            edits=[
                SimpleNamespace(
                    token_index=1,
                    source_token="have",
                    tag="$REPLACE_has",
                    iteration=0,
                )
            ],
            iterations=2,
        )


def test_parser_exposes_the_subcommands():
    parser = cli._parser()

    for name in ("train", "predict", "eval", "export"):
        assert name in parser._subparsers._group_actions[0].choices


def test_train_parses_the_spec_and_flags(tmp_path):
    args = _parse(
        [
            "train",
            str(tmp_path / "spec.yaml"),
            "--batch-size",
            "64",
            "--device",
            "cuda",
        ]
    )

    assert args.command == "train"
    assert args.config == tmp_path / "spec.yaml"
    assert args.batch_size == 64
    assert args.device == "cuda"


def test_flags_that_were_not_given_do_not_override_the_spec():
    args = _parse(["train", "spec.yaml"])

    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "resume")


def test_no_subcommand_prints_help(capsys):
    assert cli.main([]) == 2
    assert "train" in capsys.readouterr().out


def test_the_cli_starts_without_importing_torch():
    # torch and transformers take seconds to load, and --help should not pay
    # for them. A subprocess keeps the modules this test session already
    # imported out of the picture.
    code = (
        "import io, sys\n"
        "from contextlib import redirect_stdout\n"
        "from gec_tagger import cli\n"
        "buffer = io.StringIO()\n"
        "with redirect_stdout(buffer):\n"
        "    try:\n"
        "        cli.main(['--help'])\n"
        "    except SystemExit:\n"
        "        pass\n"
        "    assert cli.main([]) == 2\n"
        "assert 'train' in buffer.getvalue()\n"
        "print(','.join(\n"
        "    name\n"
        "    for name in ('torch', 'transformers', 'onnxruntime')\n"
        "    if name in sys.modules\n"
        "))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""


def test_every_exported_name_still_resolves():
    # The exports are deferred to first use, so __all__ is what keeps them
    # importable. A typo in the mapping would only show up here.
    import gec_tagger

    assert [
        name for name in gec_tagger.__all__ if getattr(gec_tagger, name) is None
    ] == []
    # hasattr is true only when __getattr__ raised AttributeError, as it must.
    assert not hasattr(gec_tagger, "nope")


def test_yaml_spec_maps_to_train_tagger_kwargs(tmp_path, monkeypatch, capsys):
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "data: pairs.tsv\noutput_dir: runs/x\nbatch_size: 8\nepochs: 3\n",
        encoding="utf-8",
    )

    calls = {}

    def fake_train_tagger(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(best=Path("runs/x/best"))

    monkeypatch.setattr(pipeline, "train_tagger", fake_train_tagger)

    assert cli.main(["train", str(spec), "--batch-size", "64"]) == 0
    assert calls == {
        "data": "pairs.tsv",
        "output_dir": "runs/x",
        "batch_size": 64,  # the flag wins
        "epochs": 3,
    }
    assert "runs/x/best" in capsys.readouterr().out


def test_toml_spec_is_read_too(tmp_path, monkeypatch):
    spec = tmp_path / "spec.toml"
    spec.write_text(
        'data = "pairs.tsv"\noutput_dir = "runs/toml"\nvalid_size = 10\n',
        encoding="utf-8",
    )
    calls = {}
    monkeypatch.setattr(
        pipeline,
        "train_tagger",
        lambda **kwargs: calls.update(kwargs) or SimpleNamespace(best="runs/toml"),
    )

    assert cli.main(["train", str(spec)]) == 0
    assert calls == {"data": "pairs.tsv", "output_dir": "runs/toml", "valid_size": 10}


def test_pairs_in_a_spec_arrive_as_tuples(tmp_path, monkeypatch):
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "output_dir: runs/x\n"
        "train:\n"
        "  - [He go ., He goes .]\n"
        "valid:\n"
        "  - [She is here ., She is here .]\n",
        encoding="utf-8",
    )
    calls = {}
    monkeypatch.setattr(
        pipeline,
        "train_tagger",
        lambda **kwargs: calls.update(kwargs) or SimpleNamespace(best="runs/x"),
    )

    assert cli.main(["train", str(spec)]) == 0
    assert calls["train"] == [("He go .", "He goes .")]
    assert calls["valid"] == [("She is here .", "She is here .")]


def test_yaml_spec_blends_multiple_datasets(tmp_path, monkeypatch):
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "output_dir: runs/blend\n"
        "train:\n"
        "  - path: data/clang8.tsv\n"
        "    keep_ratio: 0.1\n"
        "  - path: data/fce_train.m2\n"
        "    keep_ratio: 1.0\n"
        "  - data/bea_train.tsv\n"
        "valid: data/bea_dev.tsv\n",
        encoding="utf-8",
    )
    calls = {}
    monkeypatch.setattr(
        pipeline,
        "train_tagger",
        lambda **kwargs: calls.update(kwargs) or SimpleNamespace(best="runs/blend"),
    )

    assert cli.main(["train", str(spec)]) == 0
    assert calls["train"] == [
        {"path": "data/clang8.tsv", "keep_ratio": 0.1},
        {"path": "data/fce_train.m2", "keep_ratio": 1.0},
        "data/bea_train.tsv",
    ]
    assert calls["valid"] == "data/bea_dev.tsv"


def test_a_spec_can_blend_datasets_under_data(tmp_path, monkeypatch):
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "output_dir: runs/blend\n"
        "data:\n"
        "  - data/bea_train.tsv\n"
        "  - path: data/fce_train.m2\n"
        "    annotator: 1\n",
        encoding="utf-8",
    )
    calls = {}
    monkeypatch.setattr(
        pipeline,
        "train_tagger",
        lambda **kwargs: calls.update(kwargs) or SimpleNamespace(best="runs/blend"),
    )

    assert cli.main(["train", str(spec)]) == 0
    assert calls["data"] == [
        "data/bea_train.tsv",
        {"path": "data/fce_train.m2", "annotator": 1},
    ]


def test_bare_no_in_a_yaml_spec_stays_a_strategy_name(tmp_path, monkeypatch):
    # PyYAML reads a bare "no" as False, but the setting is the string "no".
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "data: pairs.tsv\noutput_dir: runs/x\nsave_strategy: no\neval_strategy: no\n",
        encoding="utf-8",
    )
    calls = {}
    monkeypatch.setattr(
        pipeline,
        "train_tagger",
        lambda **kwargs: calls.update(kwargs) or SimpleNamespace(best="runs/x"),
    )

    assert cli.main(["train", str(spec)]) == 0
    assert calls["save_strategy"] == "no"
    assert calls["eval_strategy"] == "no"


def test_resume_flag_maps_to_the_training_argument(tmp_path, monkeypatch):
    spec = tmp_path / "spec.yaml"
    spec.write_text("data: pairs.tsv\noutput_dir: runs/x\n", encoding="utf-8")
    calls = {}
    monkeypatch.setattr(
        pipeline,
        "train_tagger",
        lambda **kwargs: calls.update(kwargs) or SimpleNamespace(best="runs/x"),
    )

    assert cli.main(["train", str(spec), "--resume", "false"]) == 0
    assert calls["resume_from_checkpoint"] is False


def test_spec_without_output_dir_is_reported(tmp_path, capsys):
    spec = tmp_path / "spec.yaml"
    spec.write_text("data: pairs.tsv\n", encoding="utf-8")

    assert cli.main(["train", str(spec)]) == 1
    assert "output_dir" in capsys.readouterr().err


def test_unknown_spec_type_is_reported(tmp_path, capsys):
    spec = tmp_path / "spec.ini"
    spec.write_text("data = pairs.tsv\n", encoding="utf-8")

    assert cli.main(["train", str(spec)]) == 1
    assert "unsupported spec" in capsys.readouterr().err


def test_predict_with_text_prints_the_correction(monkeypatch, capsys):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)

    assert cli.main(["predict", "runs/exp1", "He", "have", "car", "."]) == 0

    out = capsys.readouterr().out
    assert "original : He have car ." in out
    assert "corrected: He has car ." in out
    assert "$REPLACE_has" in out
    assert StubPredictor.seen_kwargs["checkpoint"] == Path("runs/exp1")


def test_predict_uses_natural_text_by_default(monkeypatch, capsys):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)
    monkeypatch.setattr(StubPredictor, "seen_calls", [])

    assert cli.main(["predict", "runs/exp1", "He", "have", "car."]) == 0
    capsys.readouterr()

    assert StubPredictor.seen_calls == [
        {"sentence": "He have car.", "pretokenized": False}
    ]


def test_pretokenized_flag_is_passed_to_the_correction_call(monkeypatch, capsys):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)
    monkeypatch.setattr(StubPredictor, "seen_calls", [])

    assert (
        cli.main(["predict", "runs/exp1", "He", "have", "car", ".", "--pretokenized"])
        == 0
    )
    capsys.readouterr()

    assert StubPredictor.seen_calls == [
        {"sentence": "He have car .", "pretokenized": True}
    ]
    # The flag belongs to the correction call, not to the checkpoint loader.
    assert "pretokenized" not in StubPredictor.seen_kwargs


def test_predict_passes_its_flags_to_the_predictor(monkeypatch, capsys):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)

    assert (
        cli.main(
            [
                "predict",
                "runs/exp1",
                "He have car .",
                "--iterations",
                "2",
                "--keep-confidence",
                "0.25",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert StubPredictor.seen_kwargs["n_iterations"] == 2
    assert StubPredictor.seen_kwargs["keep_confidence"] == 0.25
    assert StubPredictor.seen_kwargs["device"].type == "cpu"


def test_predict_prints_when_nothing_changed(monkeypatch, capsys):
    class Unchanged(StubPredictor):
        def __call__(self, sentence, pretokenized=False):
            return StubResult(
                original=sentence, corrected=sentence, edits=[], iterations=0
            )

    monkeypatch.setattr(predictor_module, "Predictor", Unchanged)

    assert cli.main(["predict", "runs/exp1", "He have car ."]) == 0
    assert "edits    : none" in capsys.readouterr().out


def test_predict_without_text_prompts_until_exit(monkeypatch, capsys):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)
    answers = iter(["He have car .", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert cli.main(["predict", "runs/exp1"]) == 0

    out = capsys.readouterr().out
    assert out.count("corrected:") == 1  # the blank line was skipped
    assert "He has car ." in out


def test_predict_prompt_stops_on_ctrl_c(monkeypatch, capsys):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)

    def interrupt(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)

    assert cli.main(["predict", "runs/exp1"]) == 0
    assert "Ctrl+C" in capsys.readouterr().out


def test_export_dispatches_to_export_to_onnx(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_export(checkpoint, output_dir, quantize=None, opset_version=17):
        calls.update(
            checkpoint=checkpoint,
            output_dir=output_dir,
            quantize=quantize,
            opset_version=opset_version,
        )
        return Path(output_dir)

    monkeypatch.setattr(export_module, "export_to_onnx", fake_export)

    assert (
        cli.main(["export", "runs/exp1", str(tmp_path / "onnx"), "--quantize", "int8"])
        == 0
    )
    assert calls == {
        "checkpoint": Path("runs/exp1"),
        "output_dir": tmp_path / "onnx",
        "quantize": "int8",
        "opset_version": 17,
    }
    assert str(tmp_path / "onnx") in capsys.readouterr().out


def test_export_defaults_to_fp32(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        export_module,
        "export_to_onnx",
        lambda checkpoint, output_dir, quantize=None, opset_version=17: (
            seen.update(quantize=quantize) or output_dir
        ),
    )

    assert cli.main(["export", "runs/exp1", str(tmp_path / "onnx")]) == 0
    assert seen["quantize"] is None


def _eval_setup(monkeypatch, tmp_path):
    """A stub predictor and a gold file, for the eval command."""
    m2 = tmp_path / "dev.m2"
    m2.write_text(
        "S He have car .\nA 1 2|||Vt|||has|||REQUIRED|||-NONE-|||0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)
    return m2


def test_eval_prints_the_score(monkeypatch, capsys, tmp_path):
    m2 = _eval_setup(monkeypatch, tmp_path)
    seen = {}
    score = EvaluationResult(
        metric="errant",
        beta=0.5,
        tp=34,
        fp=12,
        fn=8,
        n_sentences=204,
        n_tokens=1_234,
        seconds=0.5,
    )
    monkeypatch.setattr(
        evaluation_module,
        "evaluate",
        lambda predictor, path, **kwargs: (
            seen.update({"path": path, **kwargs}) or score
        ),
    )

    assert (
        cli.main(
            [
                "eval",
                "runs/exp1",
                "--m2",
                str(m2),
                "--metric",
                "errant",
                "--limit",
                "200",
                "--output",
                str(tmp_path / "hyp.txt"),
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    # (1 + 0.25) * p * r / (0.25 * p + r) over the counts
    assert "ERRANT F0.5 = 75.22" in out
    assert "P = 73.91" in out
    assert "R = 80.95" in out
    assert "204 sentences | 1,234 tokens | 2,468 tok/s" in out
    assert seen["path"] == m2
    assert seen["metric"] == "errant"
    assert seen["limit"] == 200
    assert seen["predictions_out"] == tmp_path / "hyp.txt"
    assert StubPredictor.seen_kwargs["checkpoint"] == Path("runs/exp1")


def test_eval_tune_reports_improvements_and_the_best_pair(
    monkeypatch, capsys, tmp_path
):
    m2 = _eval_setup(monkeypatch, tmp_path)
    weak = TuningTrial(
        keep_confidence=0.0,
        min_error_prob=0.0,
        result=EvaluationResult(
            metric="m2", beta=0.5, tp=4, fp=4, fn=4, n_sentences=10
        ),
    )
    strong = TuningTrial(
        keep_confidence=0.25,
        min_error_prob=0.45,
        result=EvaluationResult(
            metric="m2", beta=0.5, tp=8, fp=1, fn=1, n_sentences=10
        ),
    )
    tuned = TuningResult(
        metric="m2",
        beta=0.5,
        keep_confidence=0.25,
        min_error_prob=0.45,
        best=strong.result,
        trials=(weak, strong),
    )
    calls = {}

    def fake_tune(predictor, path, **kwargs):
        calls.update(kwargs)
        for trial in tuned.trials:
            kwargs["on_trial"](trial)
        return tuned

    monkeypatch.setattr(evaluation_module, "tune_inference_params", fake_tune)

    assert (
        cli.main(
            [
                "eval",
                "runs/exp1",
                "--m2",
                str(m2),
                "--tune",
                "--keep-confidence-grid",
                "0",
                "0.25",
                "--min-error-prob-grid",
                "0",
                "0.45",
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    assert calls["keep_confidence_grid"] == [0.0, 0.25]
    assert calls["min_error_prob_grid"] == [0.0, 0.45]
    assert out.count("keep_confidence=") == 3  # both trials, then the best
    assert "best: keep_confidence=0.25 min_error_prob=0.45" in out


def test_eval_reports_a_missing_gold_file(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(predictor_module, "Predictor", StubPredictor)

    assert cli.main(["eval", "runs/exp1", "--m2", str(tmp_path / "nope.m2")]) == 1
    assert "M2 file not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [["predict"], ["export", "only-one"], ["train"], ["eval", "runs/exp1"]],
)
def test_missing_arguments_are_usage_errors(argv):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    assert excinfo.value.code == 2
