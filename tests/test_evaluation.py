"""Evaluation: M2/ERRANT scoring, pretokenized input, tuning."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gec_tagger import evaluation
from gec_tagger import predictor as predictor_module

# Two sentences, three gold edits: have->has, apple->apples, go->goes.
M2_TEXT = (
    "S He have two apple .\n"
    "A 1 2|||Vt|||has|||REQUIRED|||-NONE-|||0\n"
    "A 3 4|||Nn|||apples|||REQUIRED|||-NONE-|||0\n"
    "\n"
    "S She go to school .\n"
    "A 1 2|||Vt|||goes|||REQUIRED|||-NONE-|||0\n"
)
GOLD = {
    "He have two apple .": "He has two apples .",
    "She go to school .": "She goes to school .",
}


@pytest.fixture
def scored():
    """The real scorer, or a skip when gec-scorer is not installed."""
    return pytest.importorskip("gec_scorer")


class StubPredictor:
    """Stands in for Predictor, recording how it was called."""

    def __init__(self, corrections: dict[str, str] | None = None):
        self.corrections = corrections or {}
        self.keep_confidence = 0.0
        self.min_error_prob = 0.0
        self.calls: list[dict] = []

    def correct(self, sentences, pretokenized=False):
        self.calls.append({"sentences": list(sentences), "pretokenized": pretokenized})
        return [
            SimpleNamespace(original=s, corrected=self.corrections.get(s, s))
            for s in sentences
        ]


class ThresholdPredictor(StubPredictor):
    """Corrects only when both thresholds are at least the chosen values."""

    def correct(self, sentences, pretokenized=False):
        confident = self.keep_confidence >= 0.2 and self.min_error_prob >= 0.4
        self.corrections = GOLD if confident else {}
        return super().correct(sentences, pretokenized=pretokenized)


def _m2_file(tmp_path):
    path = tmp_path / "dev.m2"
    path.write_text(M2_TEXT, encoding="utf-8")
    return path


def test_a_missing_scorer_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "gec_scorer", None)

    with pytest.raises(ImportError, match=r"gec-tagger\[eval\]"):
        evaluation.evaluate(StubPredictor(), M2_TEXT)


def _run_with_c_locale(code):
    """Run code in a fresh process whose filesystem decoding is ASCII."""
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_errant_loads_under_a_c_locale(scored):
    # ERRANT reads its word lists with a bare open(), as ASCII under
    # LC_ALL=C, which used to abort eval with a UnicodeDecodeError. Importing
    # the classifier in a subprocess is what reads them.
    completed = _run_with_c_locale(
        "import gec_tagger.evaluation as e; e._import_scorer(); "
        "import errant.en.classifier"
    )

    assert completed.returncode == 0, completed.stderr


def test_errant_loads_without_a_utf8_locale_to_switch_to(scored):
    # An image can be ASCII-only with no UTF-8 locale installed, which leaves
    # nothing for the locale switch to select. The word lists still have to
    # decode, so their import must not depend on the locale at all.
    completed = _run_with_c_locale(
        "import locale\n"
        "def no_utf8(*args, **kwargs):\n"
        "    raise locale.Error('no UTF-8 locale installed')\n"
        "locale.setlocale = no_utf8\n"
        "import gec_tagger.evaluation as e\n"
        "e._import_scorer()\n"
        "import errant.en.classifier\n"
    )

    assert completed.returncode == 0, completed.stderr


def test_the_predictor_runs_pretokenized(scored, tmp_path):
    # M2 sources are already tokenized. Tokenizing them again is what makes
    # hypotheses and gold disagree on every punctuation mark.
    predictor = StubPredictor(GOLD)

    evaluation.evaluate(predictor, _m2_file(tmp_path))

    assert predictor.calls == [
        {
            "sentences": ["He have two apple .", "She go to school ."],
            "pretokenized": True,
        }
    ]


def test_perfect_corrections_score_one(scored):
    result = evaluation.evaluate(StubPredictor(GOLD), M2_TEXT)

    assert (result.tp, result.fp, result.fn) == (3, 0, 0)
    assert result.n_sentences == 2
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f_beta == 1.0


def test_unchanged_sentences_have_no_recall(scored):
    result = evaluation.evaluate(StubPredictor(), M2_TEXT)

    assert (result.tp, result.fp, result.fn) == (0, 0, 3)
    # The official scorer gives an editor that proposes nothing full precision.
    assert result.precision == 1.0
    assert result.recall == 0.0
    assert result.f_beta == 0.0


def test_limit_scores_only_the_first_sentences(scored):
    predictor = StubPredictor(GOLD)

    result = evaluation.evaluate(predictor, M2_TEXT, limit=1)

    assert result.n_sentences == 1
    assert result.f_beta == 1.0
    assert predictor.calls[0]["sentences"] == ["He have two apple ."]


def test_a_limit_below_one_is_rejected():
    with pytest.raises(ValueError, match="limit"):
        evaluation.evaluate(StubPredictor(GOLD), M2_TEXT, limit=0)


def test_an_unknown_metric_is_rejected():
    with pytest.raises(ValueError, match="choose from m2, errant"):
        evaluation.evaluate(StubPredictor(), M2_TEXT, metric="bleu")


def test_predictions_are_written_one_per_line(scored, tmp_path):
    output = tmp_path / "hypotheses.txt"

    evaluation.evaluate(StubPredictor(GOLD), M2_TEXT, predictions_out=output)

    assert output.read_text(encoding="utf-8").splitlines() == [
        "He has two apples .",
        "She goes to school .",
    ]


def test_a_written_predictions_file_scores_back(scored, tmp_path):
    output = tmp_path / "hypotheses.txt"
    evaluation.evaluate(StubPredictor(GOLD), M2_TEXT, predictions_out=output)

    hypotheses = pytest.importorskip("gec_scorer").load_hypotheses(output)

    assert evaluation.score_hypotheses(hypotheses, M2_TEXT).f_beta == 1.0


def test_score_hypotheses_needs_no_model(scored):
    result = evaluation.score_hypotheses(list(GOLD.values()), M2_TEXT)

    assert result.f_beta == 1.0
    assert result.n_sentences == 2
    assert result.tokens_per_second is None


def test_score_hypotheses_reports_a_length_mismatch(scored):
    with pytest.raises(ValueError, match="mismatch"):
        evaluation.score_hypotheses(["only one sentence ."], M2_TEXT)


def test_tuning_keeps_the_best_pair_and_leaves_it_set(scored):
    predictor = ThresholdPredictor()
    seen = []

    tuned = evaluation.tune_inference_params(
        predictor,
        M2_TEXT,
        keep_confidence_grid=(0.0, 0.2),
        min_error_prob_grid=(0.0, 0.4),
        on_trial=seen.append,
    )

    assert len(tuned.trials) == 4
    assert len(seen) == 4
    assert (tuned.keep_confidence, tuned.min_error_prob) == (0.2, 0.4)
    assert tuned.best.f_beta == 1.0
    # The predictor stays tuned, so its corrections can be inspected at once.
    assert (predictor.keep_confidence, predictor.min_error_prob) == (0.2, 0.4)


def test_tuning_writes_predictions_from_the_winner(scored, tmp_path):
    output = tmp_path / "hypotheses.txt"

    evaluation.tune_inference_params(
        ThresholdPredictor(),
        M2_TEXT,
        keep_confidence_grid=(0.0, 0.2),
        min_error_prob_grid=(0.0, 0.4),
        predictions_out=output,
    )

    assert output.read_text(encoding="utf-8").splitlines() == list(GOLD.values())


def test_tuning_scores_each_trial_exactly_once(scored, tmp_path):
    # Writing the winning predictions used to cost a second full pass over the
    # dev set, which on a real file is the slowest part of a sweep.
    predictor = ThresholdPredictor()
    output = tmp_path / "hypotheses.txt"

    tuned = evaluation.tune_inference_params(
        predictor,
        M2_TEXT,
        keep_confidence_grid=(0.0, 0.2),
        min_error_prob_grid=(0.0, 0.4),
        predictions_out=output,
    )

    assert len(predictor.calls) == len(tuned.trials) == 4


def test_tuning_reads_the_m2_file_once(scored, monkeypatch):
    reads = []
    original = evaluation._read_m2_text

    def counting_read(m2):
        reads.append(m2)
        return original(m2)

    monkeypatch.setattr(evaluation, "_read_m2_text", counting_read)

    evaluation.tune_inference_params(
        ThresholdPredictor(),
        M2_TEXT,
        keep_confidence_grid=(0.0, 0.2),
        min_error_prob_grid=(0.0, 0.4),
    )

    assert len(reads) == 1


def test_tuning_rejects_empty_grids():
    with pytest.raises(ValueError, match="grid"):
        evaluation.tune_inference_params(
            StubPredictor(), M2_TEXT, keep_confidence_grid=()
        )


def test_evaluate_checkpoint_loads_the_predictor(monkeypatch, scored):
    seen = {}

    class Stub:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            seen.update({"checkpoint": checkpoint, **kwargs})
            return StubPredictor(GOLD)

    monkeypatch.setattr(predictor_module, "Predictor", Stub)

    result = evaluation.evaluate_checkpoint(
        "runs/exp1", M2_TEXT, metric="errant", batch_size=8, n_iterations=2
    )

    assert seen["checkpoint"] == "runs/exp1"
    assert seen["batch_size"] == 8
    assert seen["n_iterations"] == 2
    assert result.metric == "errant"
    assert result.f_beta == 1.0
