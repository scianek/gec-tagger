"""ONNX export and the ONNX inference backend.

The tiny checkpoint from conftest is exported to a temporary directory, so the
tests exercise the real exporter and runtime without downloading anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from gec_tagger.export import export_to_onnx
from gec_tagger.predictor import Predictor, _OnnxTagger

SENTENCES = ["He have car .", "She go to school ."]

# The predictor feeds the model word tokens with a $START prefix.
WORD_SEQUENCES = [["$START", *sentence.split()] for sentence in SENTENCES]


@pytest.fixture(scope="module", autouse=True)
def require_onnx():
    pytest.importorskip("onnx", reason="onnx is an optional extra")
    pytest.importorskip("onnxruntime", reason="onnxruntime is an optional extra")


@pytest.fixture(scope="module")
def checkpoint_dir(tmp_path_factory, tokenizer, tiny_model) -> Path:
    path = tmp_path_factory.mktemp("checkpoint")
    tiny_model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def exported(checkpoint_dir) -> Path:
    return export_to_onnx(checkpoint_dir, checkpoint_dir.parent / "onnx-fp32")


@pytest.fixture(scope="module")
def int8_exported(checkpoint_dir) -> Path:
    return export_to_onnx(
        checkpoint_dir, checkpoint_dir.parent / "onnx-int8", quantize="int8"
    )


def _encode(tokenizer, config):
    return tokenizer(
        WORD_SEQUENCES,
        return_tensors="pt",
        max_length=config.max_length,
        padding="max_length",
        truncation=True,
        is_split_into_words=True,
        add_special_tokens=True,
    )


def test_export_writes_a_self_contained_directory(exported):
    import onnx

    assert exported.is_dir()
    assert (exported / "model.onnx").is_file()
    # The tokenizer and config travel with the graph, so loading needs no
    # hub id and no network.
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        assert (exported / name).is_file(), name

    graph = onnx.load(str(exported / "model.onnx")).graph
    assert [i.name for i in graph.input] == ["input_ids", "attention_mask"]
    assert [o.name for o in graph.output] == ["logits_labels", "logits_d"]

    for value in list(graph.input) + list(graph.output):
        dims = [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
        assert dims[:2] == ["batch_size", "seq_len"]


def test_exported_logits_match_pytorch(exported, tokenizer, tiny_model):
    import onnxruntime

    encoded = _encode(tokenizer, tiny_model.config)

    # The fixture is a randomly initialised model and starts in train mode,
    # where the encoder's own dropout is live. Export runs in eval mode.
    tiny_model.eval()
    with torch.no_grad():
        outputs = tiny_model(encoded["input_ids"], encoded["attention_mask"])

    session = onnxruntime.InferenceSession(
        str(exported / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    onnx_labels, onnx_d = session.run(
        ["logits_labels", "logits_d"],
        {
            "input_ids": encoded["input_ids"].numpy(),
            "attention_mask": encoded["attention_mask"].numpy(),
        },
    )

    assert onnx_labels.shape == outputs.logits_labels.shape
    assert onnx_d.shape == outputs.logits_d.shape
    torch.testing.assert_close(
        torch.from_numpy(onnx_labels), outputs.logits_labels, rtol=1e-3, atol=1e-5
    )
    torch.testing.assert_close(
        torch.from_numpy(onnx_d), outputs.logits_d, rtol=1e-3, atol=1e-5
    )


def test_predictor_uses_the_onnx_backend(exported, predictor):
    onnx_predictor = Predictor.from_pretrained(exported, batch_size=4, n_iterations=3)

    assert isinstance(onnx_predictor.model, _OnnxTagger)

    from_onnx = onnx_predictor.correct(SENTENCES)
    from_torch = predictor.correct(SENTENCES)

    assert [r.corrected for r in from_onnx] == [r.corrected for r in from_torch]
    assert [r.edits for r in from_onnx] == [r.edits for r in from_torch]
    assert [r.iterations for r in from_onnx] == [r.iterations for r in from_torch]


def test_int8_export_is_a_quantized_graph(int8_exported):
    import onnx

    assert (int8_exported / "model_int8.onnx").is_file()
    # One model file per directory keeps loading unambiguous.
    assert not (int8_exported / "model.onnx").exists()

    graph = onnx.load(str(int8_exported / "model_int8.onnx")).graph
    assert any(node.op_type == "MatMulInteger" for node in graph.node)

    # The projection heads stay in fp32 so the logits keep their calibration.
    head_nodes = [node.name for node in graph.node if "proj_layer" in node.name]
    assert head_nodes
    assert all(
        node.op_type != "MatMulInteger"
        for node in graph.node
        if "proj_layer" in node.name
    )

    head_weights = [t for t in graph.initializer if "proj_layer" in t.name]
    assert head_weights
    assert all(t.data_type == onnx.TensorProto.FLOAT for t in head_weights)


def test_int8_model_runs_through_predictor(int8_exported):
    onnx_predictor = Predictor.from_pretrained(
        int8_exported, batch_size=4, n_iterations=3
    )

    assert isinstance(onnx_predictor.model, _OnnxTagger)
    results = onnx_predictor.correct(SENTENCES)

    assert len(results) == len(SENTENCES)
    assert all(result.corrected for result in results)


def test_export_rejects_an_unknown_quantize_mode(checkpoint_dir, tmp_path):
    with pytest.raises(ValueError, match="Unsupported quantization"):
        export_to_onnx(checkpoint_dir, tmp_path / "out", quantize="int4")


def test_missing_onnx_dependency_points_at_the_extra(
    checkpoint_dir, tmp_path, monkeypatch
):
    # A None entry in sys.modules makes "import onnx" raise ImportError.
    monkeypatch.setitem(sys.modules, "onnx", None)

    with pytest.raises(ImportError, match=r"gec-tagger\[onnx\]"):
        export_to_onnx(checkpoint_dir, tmp_path / "out")
