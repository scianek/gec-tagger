from __future__ import annotations

import json
import socket

import pytest
import torch
from transformers import AutoConfig, AutoModel

from gec_tagger.config import TaggerConfig
from gec_tagger.modeling import Tagger
from gec_tagger.predictor import Predictor
from gec_tagger.types import CorrectionResult


def _save(model: Tagger, tokenizer, directory) -> None:
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def test_config_embeds_the_encoder_config(tiny_model):
    encoder_config = tiny_model.config.encoder_config

    assert isinstance(encoder_config, dict)
    assert encoder_config["model_type"] == "bert"
    assert encoder_config["hidden_size"] == 32


def test_saved_config_carries_the_encoder_config(tiny_model, tokenizer, tmp_path):
    _save(tiny_model, tokenizer, tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))

    assert saved["model_type"] == "gec_tagger"
    assert saved["encoder_config"]["model_type"] == "bert"
    assert saved["encoder_vocab_size"] == len(tokenizer)


def test_loads_offline_without_network(tiny_model, tokenizer, tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    _save(tiny_model, tokenizer, checkpoint)

    # An empty cache plus the offline flags: any download would fail.
    empty_home = tmp_path / "hf-home"
    empty_home.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    model = Tagger.from_pretrained(checkpoint)
    assert isinstance(model, Tagger)
    assert model.config.model_id == "tiny-local-encoder"

    config = AutoConfig.from_pretrained(checkpoint)
    assert isinstance(config, TaggerConfig)

    auto_model = AutoModel.from_pretrained(checkpoint)
    assert isinstance(auto_model, Tagger)

    predictor = Predictor.from_pretrained(
        checkpoint, device=torch.device("cpu"), n_iterations=2
    )
    assert isinstance(predictor("He have car ."), CorrectionResult)


def test_missing_encoder_config_resolves_the_model_id(tokenizer, monkeypatch):
    """A config without encoder_config asks AutoConfig for the base encoder."""
    config = TaggerConfig(
        model_id="bert-base-cased",
        label2id={"$KEEP": 0, "<OOV>": 1, "<PAD>": 2},
        encoder_vocab_size=len(tokenizer),
    )
    resolved = {}

    def fake_from_pretrained(model_id, **kwargs):
        from transformers import BertConfig

        resolved["model_id"] = model_id
        return BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )

    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", fake_from_pretrained)

    model = Tagger(config)

    assert resolved["model_id"] == "bert-base-cased"
    assert model.config.encoder_config is not None
    assert model.config.encoder_config["hidden_size"] == 16


@pytest.mark.parametrize(
    "bad_label2id",
    [
        {"$KEEP": 0, "<PAD>": 0},
        {"$KEEP": 0, "<PAD>": 1, "$DELETE": 2},
    ],
)
def test_pad_must_be_the_last_label(bad_label2id):
    with pytest.raises(AssertionError):
        TaggerConfig(label2id=bad_label2id)
