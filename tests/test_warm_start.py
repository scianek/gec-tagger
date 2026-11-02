"""Stage 2: a new run starting from a saved tagger checkpoint."""

from __future__ import annotations

import json

import pytest
import torch

from gec_tagger import train_tagger
from gec_tagger.config import TaggerConfig
from gec_tagger.modeling import Tagger
from gec_tagger.pipeline import _tagger_checkpoint

# Reordered, with $REPLACE_cat added and $REPLACE_dog/$TRANSFORM_* dropped.
NEW_LABEL2ID = {
    "<OOV>": 0,
    "$KEEP": 1,
    "$APPEND_a": 2,
    "$REPLACE_cat": 3,
    "$DELETE": 4,
    "<PAD>": 5,
}


@pytest.fixture
def stage1(tmp_path, tokenizer, tiny_model):
    path = tmp_path / "stage1"
    tiny_model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def _same(left, right) -> bool:
    """Whether two tensors hold the same weights, wherever they live.

    The shared tiny_model fixture may have been moved to the GPU by another
    test, and a warm start builds on the CPU.
    """
    return torch.equal(left.detach().cpu(), right.detach().cpu())


def _config(tiny_model) -> TaggerConfig:
    return TaggerConfig(
        model_id=tiny_model.config.model_id,
        label2id=dict(NEW_LABEL2ID),
        encoder_vocab_size=tiny_model.config.encoder_vocab_size,
        max_length=32,
    )


def test_warm_start_copies_the_encoder(stage1, tiny_model):
    model = Tagger.from_tagger_checkpoint(stage1, _config(tiny_model))

    for (name, saved), (_, new) in zip(
        tiny_model.bert.state_dict().items(), model.bert.state_dict().items()
    ):
        assert _same(saved, new), name
    assert not any(parameter.requires_grad for parameter in model.bert.parameters())


def test_warm_start_carries_rows_over_by_label_name(stage1, tiny_model):
    model = Tagger.from_tagger_checkpoint(stage1, _config(tiny_model))

    for label in ("$KEEP", "$APPEND_a", "$DELETE"):
        old_id = tiny_model.config.label2id[label]
        new_id = model.config.label2id[label]
        # The ids moved, so copying position by position would be wrong.
        assert old_id != new_id
        assert _same(
            tiny_model.label_proj_layer.weight[old_id],
            model.label_proj_layer.weight[new_id],
        )
        assert _same(
            tiny_model.label_proj_layer.bias[old_id],
            model.label_proj_layer.bias[new_id],
        )
    assert _same(tiny_model.d_proj_layer.weight, model.d_proj_layer.weight)


def test_a_label_the_new_corpus_adds_starts_from_scratch(stage1, tiny_model):
    model = Tagger.from_tagger_checkpoint(stage1, _config(tiny_model))

    new_id = model.config.label2id["$REPLACE_cat"]
    dog = tiny_model.label_proj_layer.weight[tiny_model.config.label2id["$REPLACE_dog"]]
    assert not _same(model.label_proj_layer.weight[new_id], dog)
    assert model.config.n_labels == len(NEW_LABEL2ID)


def test_a_narrower_tokenizer_than_the_checkpoint_is_reported(stage1, tiny_model):
    config = _config(tiny_model)
    config.encoder_vocab_size -= 1

    with pytest.raises(ValueError, match="wider than the checkpoint"):
        Tagger.from_tagger_checkpoint(stage1, config)


def test_a_saved_tagger_is_recognised_as_a_checkpoint(stage1):
    assert _tagger_checkpoint(stage1) == stage1


def test_a_hub_id_is_not_a_checkpoint():
    assert _tagger_checkpoint("microsoft/deberta-v3-large") is None


def test_a_directory_with_another_model_type_is_not_a_checkpoint(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "bert").mkdir()
    (tmp_path / "bert" / "config.json").write_text(
        json.dumps({"model_type": "bert"}), encoding="utf-8"
    )

    assert _tagger_checkpoint(tmp_path / "empty") is None
    assert _tagger_checkpoint(tmp_path / "bert") is None


def test_train_tagger_runs_a_second_stage_from_a_checkpoint(
    tmp_path, tokenizer, tiny_model
):
    stage1 = tmp_path / "stage1"
    tiny_model.save_pretrained(stage1)
    tokenizer.save_pretrained(stage1)

    corpus = tmp_path / "pairs.tsv"
    corpus.write_text(
        "He have a car .\tHe has a car .\nShe go home .\tShe goes home .\n",
        encoding="utf-8",
    )

    result = train_tagger(
        data=corpus,
        output_dir=tmp_path / "stage2",
        base_model=str(stage1),
        valid_size=0,
        epochs=1,
        cold_epochs=0,
        lr=1e-4,
        batch_size=2,
        max_length=16,
        device="cpu",
        save_strategy="no",
        eval_strategy="no",
        load_best_model_at_end=False,
        verbose=False,
    )

    assert result.n_train == 2
    saved = json.loads((tmp_path / "stage2" / "config.json").read_text())
    # The encoder, not the stage-1 directory, is what a moved run still names.
    assert saved["model_id"] == tiny_model.config.model_id
    # The stage-1 tag space survives a corpus that produces few of its tags,
    # so the head keeps the rows the first stage trained instead of starting
    # over from the handful this corpus has.
    assert set(tiny_model.config.label2id) <= set(saved["label2id"])
    assert set(result.vocab.label2id) >= set(tiny_model.config.label2id)
