# gec-tagger

Grammatical error correction as sequence tagging: a pretrained encoder with two
light heads that predict, per token, an edit tag (`$KEEP`, `$DELETE`,
`$REPLACE_*`, `$APPEND_*`, `$TRANSFORM_*`) and a correct/incorrect signal. Tags
are applied repeatedly until the sentence stops changing.

## Install

Requires Python 3.12+.

Install with pip, or add it as a dependency:

```bash
pip install git+https://github.com/scianek/gec-tagger.git
uv add git+https://github.com/scianek/gec-tagger.git
```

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

## License

Released under the MIT license. See [LICENSE](LICENSE).
