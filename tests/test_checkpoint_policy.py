"""Checkpoint policy: what save_strategy allows to be written."""

from __future__ import annotations

from gec_tagger.training import Trainer, TrainingArguments


def test_save_strategy_no_writes_no_checkpoint(
    tmp_path, tiny_model, tokenizer, monkeypatch
):
    args = TrainingArguments(
        output_dir=tmp_path,
        save_strategy="no",
        eval_strategy="epoch",
        load_best_model_at_end=False,
    )
    trainer = Trainer(
        model=tiny_model, tokenizer=tokenizer, train_dataset=None, args=args
    )
    saved = []
    monkeypatch.setattr(
        trainer, "_save_checkpoint", lambda **kwargs: saved.append(kwargs)
    )

    trainer._track(
        {"loss": 1.0, "accuracy": 0.5, "accuracy_d": 0.5},
        epoch=0,
        step=1,
        cold=False,
        optimizer=None,
        lr_scheduler=None,
        scaler=None,
    )

    assert saved == []
    assert trainer.best_score == 1.0
