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

The `onnx` and `onnx-gpu` extras install onnxruntime for CPU or CUDA, and `eval`
adds M2 and ERRANT scoring. `uv sync --extra dev` installs pytest and ruff.

## Inference

Correct one sentence, or leave out the text to get a prompt:

```bash
gec-tagger predict runs/clang8 "He have been working here since five years."
```

Punctuation is split off during inference and restored afterward.

| Option | Description |
| --- | --- |
| `--iterations` | Cap the correction passes. |
| `--keep-confidence` | Trade recall for precision. |
| `--min-error-prob` | Leave sentences alone when the detector is unsure. |
| `--pretokenized` | Read and print whitespace-separated benchmark input. |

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

`gec-tagger predict` and `Predictor.correct()` accept the same inference
parameters (`keep_confidence`, `min_error_prob`, `pretokenized`).

## Training

Training reads a flat YAML or TOML spec of `train_tagger()` arguments. Flags
override individual values.

```yaml
data: clang8.tsv
output_dir: runs/clang8
base_model: answerdotai/ModernBERT-base
max_length: 80
keep_ratio: 0.1
epochs: 10
cold_epochs: 1
batch_size: 128
precision: bf16
```

Run it with the spec, or override settings on the command line:

```bash
gec-tagger train specs/clang8.yaml
gec-tagger train specs/clang8.yaml --batch-size 64 --device cuda
```

`--resume` defaults to `auto`, which picks up the newest checkpoint. `true`
refuses to start without one and `false` starts clean.

From Python, `train_tagger()` takes the same settings:

```python
from gec_tagger import read_tsv, train_tagger

result = train_tagger(
    train=read_tsv("data/train.tsv"), output_dir="runs/exp1", epochs=3
)
predictor = result.predictor()
```

`train` and `valid` take any iterable of `(source, target)` pairs, so the corpus
can stay out of memory. `base_model` is an encoder-only Hub checkpoint (`bert`,
`roberta`, `deberta-v3`, `modernbert`, ...). To reuse an encoder and its tag
heads, pass a saved tagger as `base_model` with `cold_epochs=0` and a lower
learning rate.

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

- `load_dataset` caches the subword alignment in `<name>.aligned.pt`
  (`cache=False` turns that off).
- `lazy=True` keeps the tokenized corpus out of memory.

Training renders `rich` progress bars. `verbose=True` shows warnings that are
otherwise hidden.

## Evaluation

Score a checkpoint against an M2 file:

```bash
gec-tagger eval runs/clang8 --m2 dev.m2 --metric errant
```

| Option | Description |
| --- | --- |
| `--limit` | Score only the first N sentences. |
| `--output` | Write the corrected sentences. |
| `--beta` | Set the F-beta recall weight. |
| `--iterations` | Cap the correction passes. |
| `--tune` | Search both thresholds for the best score. |
| `--keep-confidence-grid` | Grid for `--tune`. |
| `--min-error-prob-grid` | Grid for `--tune`. |

From Python:

```python
from gec_tagger import evaluate_checkpoint, score_hypotheses

result = evaluate_checkpoint("runs/clang8", "dev.m2", metric="errant", limit=200)
score_hypotheses(["He has two apples ."], "dev.m2")
```

`evaluate` scores a loaded `Predictor`, and `score_hypotheses` scores sentences
produced elsewhere.

`metric` is `"m2"` (MaxMatch) or `"errant"`. `predictions_out=` writes the
corrected sentences.

`tune_inference_params` finds the threshold pair with the best score and sets it
on the predictor.

ERRANT gold is re-extracted from the corrected sentences by default, and
`reextract_gold=False` scores the M2 annotations as written.

## Export

Export a checkpoint to a self-contained ONNX directory:

```bash
gec-tagger export runs/clang8 runs/clang8-onnx --quantize int8
```

`export_to_onnx` writes the graph, tokenizer and model config into one
directory. `Predictor.from_pretrained` loads the graph when one is present.
`quantize` accepts `fp16` or `int8`.

## Tests

```bash
uv run pytest
```

## License

Released under the MIT license. See [LICENSE](LICENSE).
