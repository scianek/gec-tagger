from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import cast, overload

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .config import TaggerConfig
from .editing import apply_tags_to_sequence
from .export import INT8_MODEL_FILE, MODEL_FILE
from .modeling import (
    Tagger,
    TaggerPredictionOutput,
    _move_to_device,
    prediction_from_logits,
)
from .tokenize import detokenize_sentence, tokenize_sentence
from .types import CorrectionResult, EditSpan, IterationState

# Checked in this order, so a directory can only ever resolve to one of them.
ONNX_MODEL_FILES = (MODEL_FILE, INT8_MODEL_FILE)


def _build_word_masks(
    word_ids_fn,
    batch_size: int,
) -> torch.Tensor:
    """(batch_size, seq_len) tensor with 1 at each word's first subword."""
    masks = []
    for i in range(batch_size):
        mask = []
        prev = None
        for word_idx in word_ids_fn(i):
            if word_idx is None:
                mask.append(0)
            elif word_idx != prev:
                mask.append(1)
            else:
                mask.append(0)
            prev = word_idx
        masks.append(mask)
    return torch.tensor(masks, dtype=torch.long)


def _split(sentence: str, pretokenized: bool) -> list[str]:
    return sentence.split() if pretokenized else tokenize_sentence(sentence)


def _render(tokens: list[str], pretokenized: bool) -> str:
    if tokens and tokens[0] == "$START":
        tokens = tokens[1:]
    if pretokenized:
        return " ".join(tokens).strip()
    return detokenize_sentence(tokens)


def _find_onnx_model(path: Path) -> Path | None:
    for name in ONNX_MODEL_FILES:
        candidate = path / name
        if candidate.is_file():
            return candidate
    return None


def _onnx_providers(onnxruntime) -> list[str]:
    if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class _OnnxTagger:
    """An ONNX Runtime session behind the parts of Tagger inference uses.

    Exposes the same ``config`` and ``predict()`` contract as Tagger.
    """

    def __init__(
        self,
        model_path: str | Path,
        providers: list[str] | None = None,
    ) -> None:
        try:
            import onnxruntime
        except ImportError as error:  # pragma: no cover - depends on the install
            raise ImportError(
                "Loading an ONNX tagger requires 'onnxruntime'. "
                "Install it with: pip install 'gec-tagger[onnx]'"
            ) from error

        self.model_path = Path(model_path)
        self.config = cast(
            TaggerConfig, TaggerConfig.from_pretrained(str(self.model_path.parent))
        )
        self.session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=providers or _onnx_providers(onnxruntime),
        )

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_masks: torch.Tensor,
        keep_confidence: float = 0.0,
        min_error_prob: float = 0.0,
    ) -> TaggerPredictionOutput:
        """One inference pass, decoded like Tagger.predict()."""
        logits_labels, logits_d = self.session.run(
            ["logits_labels", "logits_d"],
            {
                "input_ids": input_ids.cpu().numpy(),
                "attention_mask": attention_mask.cpu().numpy(),
            },
        )
        return prediction_from_logits(
            self.config,
            torch.from_numpy(logits_labels),
            torch.from_numpy(logits_d),
            word_masks,
            keep_confidence=keep_confidence,
            min_error_prob=min_error_prob,
        )


class Predictor:
    """Model plus tokenizer, with the correction loop on top.

    keep_confidence shifts $KEEP up before argmax. The min_error_prob is the
    detection threshold below which a sentence is passed through unchanged.
    """

    def __init__(
        self,
        model: Tagger | _OnnxTagger,
        tokenizer: PreTrainedTokenizerBase,
        device: torch.device | None = None,
        batch_size: int = 128,
        n_iterations: int = 5,
        keep_confidence: float = 0.0,
        min_error_prob: float = 0.0,
    ):
        if isinstance(model, _OnnxTagger):
            # ONNX Runtime owns placement through its execution providers, so
            # tensors stay on the host and device is ignored.
            self.device = torch.device("cpu")
            self.model = model
        else:
            self.device = device or (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            self.model = model.eval()
            _move_to_device(self.model, self.device)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.n_iterations = n_iterations
        self.keep_confidence = keep_confidence
        self.min_error_prob = min_error_prob

    @classmethod
    def from_pretrained(cls, model_name_or_path: str | Path, **kwargs) -> Predictor:
        """Load a checkpoint by model id or path.

        A directory holding an exported model.onnx runs with ONNX Runtime.
        """
        path = Path(model_name_or_path)
        onnx_path = _find_onnx_model(path) if path.is_dir() else None
        if onnx_path is not None:
            tokenizer = AutoTokenizer.from_pretrained(str(model_name_or_path))
            return cls(model=_OnnxTagger(onnx_path), tokenizer=tokenizer, **kwargs)

        model = Tagger.from_pretrained(str(model_name_or_path))
        tokenizer = AutoTokenizer.from_pretrained(str(model_name_or_path))
        return cls(model=model, tokenizer=tokenizer, **kwargs)

    @overload
    def correct(
        self, sentences: str, pretokenized: bool = False
    ) -> CorrectionResult: ...

    @overload
    def correct(
        self, sentences: list[str], pretokenized: bool = False
    ) -> list[CorrectionResult]: ...

    def correct(
        self, sentences: str | list[str], pretokenized: bool = False
    ) -> CorrectionResult | list[CorrectionResult]:
        """Correct raw sentences, running the loop to completion.

        Punctuation is split into its own token before the model runs and
        glued back afterwards. pretokenized=True takes the benchmark form
        instead. Returns one CorrectionResult per input, in order.
        """
        single = isinstance(sentences, str)
        batch = [sentences] if single else sentences
        results = [CorrectionResult(original=s, corrected=s) for s in batch]
        for state in self._correction_loop(batch, pretokenized=pretokenized):
            result = results[state.sentence_index]
            if not state.is_final:
                result.iterations += 1
                for offset, (token, tag) in enumerate(
                    zip(state.source_tokens, state.tags)
                ):
                    if offset == 0:
                        # A leading insertion has no source token.
                        if tag.startswith("$APPEND_"):
                            result.edits.append(
                                EditSpan(
                                    token_index=0,
                                    source_token="",
                                    tag=tag,
                                    iteration=state.iteration,
                                )
                            )
                        continue
                    if tag not in (
                        TaggerConfig.KEEP_TAG,
                        TaggerConfig.PAD_TAG,
                        TaggerConfig.OOV_TAG,
                    ):
                        result.edits.append(
                            EditSpan(
                                token_index=offset - 1,
                                source_token=token,
                                tag=tag,
                                iteration=state.iteration,
                            )
                        )
            if state.is_final:
                result.corrected = _render(state.source_tokens, pretokenized)

        return results[0] if single else results

    @overload
    def __call__(
        self, sentences: str, pretokenized: bool = False
    ) -> CorrectionResult: ...

    @overload
    def __call__(
        self, sentences: list[str], pretokenized: bool = False
    ) -> list[CorrectionResult]: ...

    def __call__(
        self, sentences: str | list[str], pretokenized: bool = False
    ) -> CorrectionResult | list[CorrectionResult]:
        return self.correct(sentences, pretokenized=pretokenized)

    def correct_streaming(
        self,
        sentences: str | list[str],
        pretokenized: bool = False,
    ) -> Generator[IterationState, None, None]:
        """Yield one state per correction step, sentences interleaved."""
        batch = [sentences] if isinstance(sentences, str) else sentences
        yield from self._correction_loop(batch, pretokenized=pretokenized)

    def _correction_loop(
        self,
        sentences: list[str],
        pretokenized: bool = True,
    ) -> Generator[IterationState, None, None]:
        """Up to n_iterations passes. Sentences with no predicted change are
        finalized early and drop out."""
        active_tokens: list[list[str]] = [
            ["$START"] + _split(sentence, pretokenized) for sentence in sentences
        ]
        active_indices: list[int] = list(range(len(sentences)))

        for iteration in range(self.n_iterations):
            if not active_tokens:
                break

            pred_labels, no_corrections = self._run_inference(active_tokens)

            next_tokens: list[list[str]] = []
            next_indices: list[int] = []

            for i, (tokens, labels, converged) in enumerate(
                zip(active_tokens, pred_labels, no_corrections)
            ):
                sent_idx = active_indices[i]

                if converged:
                    yield IterationState(
                        sentence_index=sent_idx,
                        iteration=iteration,
                        source_tokens=tokens,
                        tags=labels,
                        is_final=True,
                    )
                else:
                    yield IterationState(
                        sentence_index=sent_idx,
                        iteration=iteration,
                        source_tokens=tokens,
                        tags=labels,
                        is_final=False,
                    )
                    edited = apply_tags_to_sequence(tokens, labels)
                    next_tokens.append(edited)
                    next_indices.append(sent_idx)

            active_tokens = next_tokens
            active_indices = next_indices

        # Any sentences still active after max iterations are finalized as-is.
        for tokens, sent_idx in zip(active_tokens, active_indices):
            yield IterationState(
                sentence_index=sent_idx,
                iteration=self.n_iterations - 1,
                source_tokens=tokens,
                tags=[TaggerConfig.KEEP_TAG] * len(tokens),
                is_final=True,
            )

    def _run_inference(
        self,
        token_sequences: list[list[str]],
    ):
        """Word-level labels plus a flag per sentence that is True when every
        tag is $KEEP, <OOV> or <PAD>."""
        no_correction_ids = {
            self.model.config.label2id[t]
            for t in (
                TaggerConfig.KEEP_TAG,
                TaggerConfig.OOV_TAG,
                TaggerConfig.PAD_TAG,
            )
        }

        all_labels: list[list[str]] = []
        all_no_corrections: list[bool] = []

        for batch_start in range(0, len(token_sequences), self.batch_size):
            batch = token_sequences[batch_start : batch_start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                max_length=self.model.config.max_length,
                padding="max_length",
                truncation=True,
                is_split_into_words=True,
                add_special_tokens=True,
            )

            # Grab word_ids before the tensors move to the device.
            word_ids_per_item = [encoded.word_ids(i) for i in range(len(batch))]
            word_masks = _build_word_masks(encoded.word_ids, batch_size=len(batch))

            encoded_on_device = {k: v.to(self.device) for k, v in encoded.items()}
            word_masks = word_masks.to(self.device)

            outputs = self.model.predict(
                input_ids=encoded_on_device["input_ids"],
                attention_mask=encoded_on_device["attention_mask"],
                word_masks=word_masks,
                keep_confidence=self.keep_confidence,
                min_error_prob=self.min_error_prob,
            )

            for i, word_ids in enumerate(word_ids_per_item):
                labels: list[str] = []
                no_correction = True
                prev_word_idx = None

                for j, word_idx in enumerate(word_ids):
                    if word_idx is None:
                        continue
                    if word_idx != prev_word_idx:
                        label_id = outputs.pred_label_ids[i][j].item()
                        labels.append(self.model.config.id2label[int(label_id)])
                        if label_id not in no_correction_ids:
                            no_correction = False
                    prev_word_idx = word_idx

                all_labels.append(labels)
                all_no_corrections.append(no_correction)

        return all_labels, all_no_corrections
