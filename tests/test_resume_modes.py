"""Resume modes: "auto" (the default), strict True, explicit off and paths."""

from __future__ import annotations

import pytest

from gec_tagger.training import Trainer, TrainingArguments


def _trainer(output_dir, model, tokenizer) -> Trainer:
    return Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=None,
        args=TrainingArguments(output_dir=output_dir),
    )


def _checkpoint(output_dir, step: int):
    path = output_dir / f"checkpoint-{step}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_auto_is_the_default():
    assert TrainingArguments(output_dir="runs/x").resume_from_checkpoint == "auto"


def test_auto_starts_fresh_without_checkpoints(tmp_path, tiny_model, tokenizer):
    trainer = _trainer(tmp_path, tiny_model, tokenizer)

    assert trainer._resolve_resume(None) is None  # the TrainingArguments default
    assert trainer._resolve_resume("auto") is None


def test_auto_picks_the_highest_checkpoint(tmp_path, tiny_model, tokenizer):
    for step in (1500, 500, 2000):
        _checkpoint(tmp_path, step)

    trainer = _trainer(tmp_path, tiny_model, tokenizer)

    assert trainer._resolve_resume(None) == tmp_path / "checkpoint-2000"


def test_true_still_raises_without_checkpoints(tmp_path, tiny_model, tokenizer):
    trainer = _trainer(tmp_path, tiny_model, tokenizer)

    with pytest.raises(ValueError, match="no checkpoint"):
        trainer._resolve_resume(True)


def test_false_starts_fresh_even_with_checkpoints(tmp_path, tiny_model, tokenizer):
    _checkpoint(tmp_path, 10)
    trainer = _trainer(tmp_path, tiny_model, tokenizer)

    assert trainer._resolve_resume(False) is None
    # The same directory still resumes under the default.
    assert trainer._resolve_resume(None) == tmp_path / "checkpoint-10"


def test_auto_fresh_run_passes_the_existing_directory_guard(
    tmp_path, tiny_model, tokenizer
):
    trainer = _trainer(tmp_path, tiny_model, tokenizer)

    checkpoint = trainer._resolve_resume(None)
    trainer._prepare_output_dir(tmp_path, checkpoint is not None)  # no rerun error


def test_a_path_resumes_from_that_directory(tmp_path, tiny_model, tokenizer):
    trainer = _trainer(tmp_path, tiny_model, tokenizer)
    checkpoint = _checkpoint(tmp_path, 10)

    assert trainer._resolve_resume(checkpoint) == checkpoint
    assert trainer._resolve_resume(str(checkpoint)) == checkpoint


def test_a_missing_path_still_raises(tmp_path, tiny_model, tokenizer):
    trainer = _trainer(tmp_path, tiny_model, tokenizer)

    with pytest.raises(ValueError, match="checkpoint not found"):
        trainer._resolve_resume(tmp_path / "checkpoint-404")
