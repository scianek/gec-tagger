"""Export a tagger checkpoint to ONNX for inference without PyTorch."""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer

from .modeling import Tagger

__all__ = ["export_to_onnx"]

#: The ONNX file written for every mode except "int8".
MODEL_FILE = "model.onnx"
INT8_MODEL_FILE = "model_int8.onnx"

QUANTIZE_MODES = (None, "int8", "fp16")

# The projection heads stay in floating point: they are the last step before
# the tag and detection distributions, and quantizing them shifts the logits
# enough to cost F0.5. Everything else in the encoder is quantized.
HEAD_MODULES = ("label_proj_layer", "d_proj_layer")

DYNAMIC_AXES = {
    "input_ids": {0: "batch_size", 1: "seq_len"},
    "attention_mask": {0: "batch_size", 1: "seq_len"},
    "logits_labels": {0: "batch_size", 1: "seq_len"},
    "logits_d": {0: "batch_size", 1: "seq_len"},
}

_MISSING_DEPENDENCY = (
    "ONNX export requires the 'onnx' and 'onnxruntime' packages. "
    "Install them with: pip install 'gec-tagger[onnx]' "
    "(or 'gec-tagger[onnx-gpu]' for the CUDA runtime)."
)


def _require_onnx():
    try:
        import onnx
        import onnxruntime  # noqa: F401 - the runtime is checked, not used here
    except ImportError as error:  # pragma: no cover - depends on the install
        raise ImportError(_MISSING_DEPENDENCY) from error
    return onnx


class _ExportWrapper(nn.Module):
    """Tagger forward reduced to a tuple of logits.

    Tracing a dataclass return value would try to export its fields.
    """

    def __init__(self, model: Tagger) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits_labels, outputs.logits_d


def _export_graph(
    wrapper: _ExportWrapper,
    output: Path,
    opset_version: int,
) -> None:
    seq_len = min(8, wrapper.model.config.max_length)
    input_ids = torch.ones(2, seq_len, dtype=torch.long)
    attention_mask = torch.ones(2, seq_len, dtype=torch.long)

    export_kwargs = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits_labels", "logits_d"],
        "dynamic_axes": DYNAMIC_AXES,
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    # torch>=2.9 defaults to the dynamo exporter, which rejects dynamic_axes.
    # The TorchScript exporter is the one that honours them.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            output,
            **export_kwargs,
        )


def _quantize_int8(onnx_module, source: Path, target: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # nodes_to_exclude matches whole node names. The exporter scopes them under
    # the wrapper's attribute ("/model/label_proj_layer/MatMul"), so the bare
    # module names alone would match nothing and the heads would be quantized.
    graph = onnx_module.load(str(source)).graph
    excluded = list(HEAD_MODULES)
    excluded += [
        node.name
        for node in graph.node
        if any(f"/{head}/" in node.name for head in HEAD_MODULES)
    ]

    quantize_dynamic(
        str(source),
        str(target),
        weight_type=QuantType.QInt8,
        nodes_to_exclude=excluded,
        # One scale per output channel rather than one per matrix: the
        # encoder's weights have enough outliers that a single scale per
        # matmul visibly moves the logits.
        per_channel=True,
    )


def export_to_onnx(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    quantize: str | None = None,
    opset_version: int = 17,
) -> Path:
    """Write a checkpoint out as a self-contained ONNX model directory.

    quantize is None for fp32, "fp16" for a half-precision graph, or "int8"
    for dynamic quantization to model_int8.onnx, with the projection heads
    kept in fp32. Returns output_dir, which Predictor.from_pretrained loads
    as an ONNX backend.
    """
    if quantize not in QUANTIZE_MODES:
        raise ValueError(
            f"Unsupported quantization {quantize!r}; expected None, 'int8' or 'fp16'."
        )

    onnx_module = _require_onnx()

    model = Tagger.from_pretrained(str(checkpoint_path))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wrapper = _ExportWrapper(model)
    if quantize == "fp16":
        wrapper = wrapper.half()

    if quantize == "int8":
        # The fp32 graph is only an intermediate. Keeping it in the temp
        # directory leaves just the int8 model in output_dir.
        with tempfile.TemporaryDirectory(prefix="gec-tagger-onnx-") as scratch:
            fp32_path = Path(scratch) / MODEL_FILE
            _export_graph(wrapper, fp32_path, opset_version=opset_version)
            _quantize_int8(onnx_module, fp32_path, output_dir / INT8_MODEL_FILE)
    else:
        _export_graph(wrapper, output_dir / MODEL_FILE, opset_version=opset_version)

    model.config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
