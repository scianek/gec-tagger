from __future__ import annotations

from typing import Any, ClassVar

from transformers import AutoConfig, PretrainedConfig


class TaggerConfig(PretrainedConfig):
    """Field names match other tagger implementations so their checkpoints load."""

    model_type = "gec_tagger"

    D_LABEL2ID: ClassVar[dict[str, int]] = {"$CORRECT": 0, "$INCORRECT": 1, "<PAD>": 2}

    KEEP_TAG = "$KEEP"
    DELETE_TAG = "$DELETE"
    INCORRECT_TAG = "$INCORRECT"
    PAD_TAG = "<PAD>"
    OOV_TAG = "<OOV>"

    def __init__(
        self,
        model_id: str = "bert-base-cased",
        label2id: dict[str, int] | None = None,
        max_length: int = 128,
        p_dropout: float = 0.0,
        label_smoothing: float = 0.0,
        # The tokenizer's width when the run started, including extra special
        # tokens such as $START. None falls back to the base vocabulary plus
        # one, as checkpoints written before this field assumed.
        encoder_vocab_size: int | None = None,
        # The base encoder's config as a dict, written into every checkpoint so
        # a saved model loads without any cache of model_id.
        encoder_config: dict[str, Any] | None = None,
        has_add_pooling_layer: bool = True,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        # from_pretrained forwards all of config.json here, including keys this
        # class doesn't use.
        kwargs.pop("id2label", None)
        incoming_label2id: dict[str, int] | None = kwargs.pop("label2id", None)
        kwargs.pop("d_label2id", None)
        kwargs.pop("d_id2label", None)
        kwargs.pop("n_labels", None)
        kwargs.pop("n_d_labels", None)
        kwargs.pop("label_pad_token", None)
        kwargs.pop("label_oov_token", None)
        kwargs.pop("d_pad_token", None)
        kwargs.pop("keep_label", None)
        kwargs.pop("correct_label", None)
        kwargs.pop("incorrect_label", None)

        raw = label2id or incoming_label2id or {}

        resolved_label2id: dict[str, int] = {k: int(v) for k, v in raw.items()}

        # The head predicts ids 0..n-2, so <PAD> has to be the last one.
        if resolved_label2id:
            pad_id = resolved_label2id.get("<PAD>")
            assert pad_id == len(resolved_label2id) - 1, (
                f"<PAD> must be the last label id, got {resolved_label2id}"
            )

        id2label: dict[int, str] = {v: k for k, v in resolved_label2id.items()}

        super().__init__(label2id=resolved_label2id, id2label=id2label, **kwargs)

        self.model_id = model_id
        self.max_length = max_length
        self.p_dropout = p_dropout
        self.label_smoothing = label_smoothing
        self.encoder_vocab_size = encoder_vocab_size
        self.encoder_config = encoder_config
        self.has_add_pooling_layer = has_add_pooling_layer
        self.initializer_range = initializer_range

    @property
    def n_labels(self) -> int:
        return len(self.label2id) if self.label2id else 0

    @property
    def d_num_labels(self) -> int:
        return len(self.D_LABEL2ID)


# Makes AutoConfig.from_pretrained() work on a saved tagger directory.
AutoConfig.register("gec_tagger", TaggerConfig)
