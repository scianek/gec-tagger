# gec-tagger

Grammatical error correction as sequence tagging: a pretrained encoder with two
light heads that predict, per token, an edit tag (`$KEEP`, `$DELETE`,
`$REPLACE_*`, `$APPEND_*`, `$TRANSFORM_*`) and a correct/incorrect signal. Tags
are applied repeatedly until the sentence stops changing.

## Install

Requires Python 3.10+.

Install with pip, or add it as a dependency:

```bash
pip install git+https://github.com/scianek/gec-tagger.git
uv add git+https://github.com/scianek/gec-tagger.git
```

The `onnx` and `onnx-gpu` extras install onnxruntime for CPU or CUDA.
`uv sync --extra dev` installs pytest and ruff.

## Inference

From Python, load a checkpoint and correct a list of sentences:

```python
from gec_tagger import Predictor

predictor = Predictor.from_pretrained("runs/exp1")
results = predictor.correct(["This are a wrong sentences."])
print(results[0].corrected)  # "This is a wrong sentence."

for state in predictor.correct_streaming(["She go to school."]):
    print(state.iteration, state.tags, state.is_final)
```

`correct_streaming` yields each correction pass instead of only the final
sentence.

`keep_confidence` biases predictions toward precision, and `min_error_prob`
skips sentences the detector is unsure about.

## Training

From Python:

```python
from gec_tagger import read_tsv, train_tagger

result = train_tagger(
    train=read_tsv("data/train.tsv"), output_dir="runs/exp1", epochs=3
)
predictor = result.predictor()
```

`train` and `valid` take any iterable of `(source, target)` pairs, so the corpus
can stay out of memory. `base_model` is an encoder-only Hub checkpoint (`bert`,
`roberta`, `deberta-v3`, `modernbert`, ...).

`gec_tagger.corpora` reads M2 (CoNLL-2014, BEA-2019), two-column TSV and
parallel text. `data=` splits the corpus itself: validation is the head of a
seeded shuffle (`valid_size` pairs, `seed`), and unchanged pairs are kept with
probability `keep_ratio`.

Pass a list to train on several corpora at once, with a `keep_ratio` or M2
`annotator` per entry.

Training freezes the encoder for `cold_epochs` and then unfreezes it. Pairs
whose tags cannot reproduce the target are dropped, unless `verify=False`.

Checkpoints follow the HuggingFace layout (`checkpoint-<step>`), saving the
model, tokenizer and trainer state. The best checkpoint is saved to `output_dir`
based on `metric_for_best_model` (`loss`, `accuracy`, `accuracy_d` or `f05`),
with early stopping controlled via `early_stopping_patience`.

Settings not listed here pass through to `TrainingArguments`, including
`save_total_limit`, gradient accumulation and gradient checkpointing.

`resume_from_checkpoint="auto"` continues from the newest checkpoint, restoring
model, optimizer and RNG state. A mid-epoch checkpoint resumes at the batch it
stopped on.

Training renders `rich` progress bars. `verbose=True` shows warnings that are
otherwise hidden.

## Export

`export_to_onnx` writes the graph, tokenizer and model config into one
directory. `Predictor.from_pretrained` loads the graph when one is present.
`quantize` accepts `fp16` or `int8`.

## Tests

```bash
uv run pytest
```

## License

Released under the MIT license. See [LICENSE](LICENSE).
