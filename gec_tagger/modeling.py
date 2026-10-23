from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import AutoConfig, AutoModel, PreTrainedModel

from .config import TaggerConfig


@dataclass
class TaggerOutput:
    loss: torch.Tensor | None = None  # detection + tagging, summed
    loss_d: torch.Tensor | None = None
    loss_labels: torch.Tensor | None = None
    logits_d: torch.Tensor | None = None  # (batch, seq_len, 2)
    logits_labels: torch.Tensor | None = None  # (batch, seq_len, n_labels - 1)
    accuracy: torch.Tensor | None = None  # tag accuracy over word positions
    accuracy_d: torch.Tensor | None = None


@dataclass
class TaggerPredictionOutput:
    probability_labels: torch.Tensor  # (batch, seq_len, n_labels - 1)
    probability_d: torch.Tensor  # (batch, seq_len, d_num_labels - 1)
    pred_label_ids: torch.Tensor  # (batch, seq_len)
    pred_labels: list[list[str]]  # decoded tags, one per word
    max_error_probability: torch.Tensor  # (batch,) max $INCORRECT prob


def _copy_shared_label_rows(saved: Tagger, model: Tagger) -> None:
    """Give the new tag head the saved row of every label both vocabularies
    have. Ids differ once a corpus adds or drops edit types, so the rows are
    matched by name. <PAD> has none."""
    old_label2id = saved.config.label2id or {}
    old_rows = saved.config.n_labels - 1
    new_rows = model.config.n_labels - 1

    with torch.no_grad():
        for label, new_id in (model.config.label2id or {}).items():
            old_id = old_label2id.get(label)
            if old_id is None or new_id >= new_rows or old_id >= old_rows:
                continue
            model.label_proj_layer.weight[new_id].copy_(
                saved.label_proj_layer.weight[old_id]
            )
            model.label_proj_layer.bias[new_id].copy_(
                saved.label_proj_layer.bias[old_id]
            )


def _move_to_device(model: nn.Module, device: torch.device) -> None:
    """Move a model in place.

    torch types Module.to through a descriptor that only binds on a
    Module-typed reference, so the call is made through this parameter.
    """
    model.to(device)


def _build_encoder(base_config, add_pooling_layer: bool):
    if add_pooling_layer:
        try:
            return AutoModel.from_config(base_config, add_pooling_layer=False)
        except TypeError:
            # DeBERTa builds its pooler regardless and rejects the kwarg.
            return AutoModel.from_config(base_config)
    return AutoModel.from_config(base_config)


def _load_encoder(model_id: str, add_pooling_layer: bool):
    if add_pooling_layer:
        try:
            return AutoModel.from_pretrained(model_id, add_pooling_layer=False)
        except TypeError:
            return AutoModel.from_pretrained(model_id)
    return AutoModel.from_pretrained(model_id)


class Tagger(PreTrainedModel):
    """Encoder with an edit-tag head and an auxiliary correct/incorrect head.

    Attribute names match published tagger checkpoints, so their weights load.
    """

    config_class = TaggerConfig

    def __init__(self, config: TaggerConfig):
        super().__init__(config)

        # Only the architecture comes from the encoder config, so loading a
        # saved tagger does not download base weights that the checkpoint
        # would overwrite. The config in the checkpoint carries that
        # architecture, and model_id only has to resolve while a run starts.
        if config.encoder_config is not None:
            base_config = AutoConfig.for_model(**config.encoder_config)
        else:
            base_config = AutoConfig.from_pretrained(config.model_id)
            config.encoder_config = base_config.to_dict()
        self.bert = _build_encoder(base_config, config.has_add_pooling_layer)

        # $START adds a row to the tokenizer's vocabulary, and the checkpoint
        # records that width. mean_resizing=False because the encoder may
        # still be on the meta device, where statistics can't be computed.
        self.bert.resize_token_embeddings(
            config.encoder_vocab_size or (base_config.vocab_size + 1),
            mean_resizing=False,
        )

        hidden_size = self.bert.config.hidden_size

        # -1: <PAD> is never a prediction target.
        self.label_proj_layer = nn.Linear(hidden_size, config.n_labels - 1)
        self.d_proj_layer = nn.Linear(hidden_size, config.d_num_labels - 1)
        self.dropout = nn.Dropout(config.p_dropout)
        self.loss_fn = CrossEntropyLoss(label_smoothing=config.label_smoothing)

        self.post_init()
        self.freeze_encoder()

    @classmethod
    def from_base_encoder(cls, model_id: str, config: TaggerConfig) -> Tagger:
        """A fresh Tagger whose encoder starts from the pretrained weights."""
        if model_id != config.model_id:
            raise ValueError(
                "model_id must match config.model_id: the saved config is what "
                f"later loads the encoder, got {model_id!r} and "
                f"{config.model_id!r}"
            )
        model = cls(config)
        model.bert = _load_encoder(model_id, config.has_add_pooling_layer)
        target_vocab_size = config.encoder_vocab_size or (
            model.bert.config.vocab_size + 1
        )
        model.bert.resize_token_embeddings(target_vocab_size, mean_resizing=False)
        # cls(config) already initialised the heads. post_init() here would
        # reinitialise the loaded encoder.
        model.freeze_encoder()
        return model

    @classmethod
    def from_tagger_checkpoint(
        cls, checkpoint: str | Path, config: TaggerConfig
    ) -> Tagger:
        """A fresh Tagger for a new corpus, warm-started from a saved one.

        Keeps every tag-head row whose label the new corpus still produces.
        Labels it adds start from their initial weights.
        """
        saved = cls.from_pretrained(str(checkpoint))
        # Rebuild the encoder from the weights in hand. model_id names a
        # checkpoint directory here, which no AutoModel call could resolve.
        config.encoder_config = saved.bert.config.to_dict()
        if config.encoder_vocab_size is None:
            config.encoder_vocab_size = saved.config.encoder_vocab_size
        elif config.encoder_vocab_size != saved.config.encoder_vocab_size:
            raise ValueError(
                "the tokenizer is wider than the checkpoint's encoder: "
                f"{config.encoder_vocab_size} vs {saved.config.encoder_vocab_size}; "
                "load the tokenizer from the checkpoint you warm-start from"
            )

        model = cls(config)
        model.bert.load_state_dict(saved.bert.state_dict())
        model.d_proj_layer.load_state_dict(saved.d_proj_layer.state_dict())
        _copy_shared_label_rows(saved, model)
        model.freeze_encoder()
        return model

    def _init_weights(self, module: nn.Module) -> None:
        # post_init() applies this to every module. Skip the encoder, whose
        # Linear layers hold pretrained attention and MLP weights.
        if hasattr(self, "bert") and any(module is m for m in self.bert.modules()):
            return
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()

    def freeze_encoder(self) -> None:
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        for param in self.bert.parameters():
            param.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_masks: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        d_labels: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> TaggerOutput:
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        ).last_hidden_state  # (batch, seq_len, hidden_size)

        logits_d = self.d_proj_layer(hidden)
        logits_labels = self.label_proj_layer(self.dropout(hidden))

        loss, loss_d, loss_labels = None, None, None
        accuracy, accuracy_d = None, None

        if labels is not None and d_labels is not None:
            assert word_masks is not None, (
                "word_masks required when labels are provided"
            )

            pad_id = self.config.label2id[TaggerConfig.PAD_TAG]
            d_pad_id = self.config.D_LABEL2ID[TaggerConfig.PAD_TAG]

            # Don't mutate the caller's tensors.
            labels = labels.clone()
            d_labels = d_labels.clone()

            # Each head has its own pad id, so mask both explicitly instead of
            # assuming the detection labels follow the tag labels.
            labels[labels == pad_id] = -100
            d_labels[d_labels == d_pad_id] = -100

            loss_d = self.loss_fn(
                logits_d.view(-1, self.config.d_num_labels - 1),
                d_labels.view(-1),
            )
            loss_labels = self.loss_fn(
                logits_labels.view(-1, self.config.n_labels - 1),
                labels.view(-1),
            )
            loss = loss_d + loss_labels

            # An all-truncated batch has no active words, and 0 / 0 gives NaN.
            total_words = torch.clamp(torch.sum(word_masks), min=1)
            pred_labels = torch.argmax(logits_labels, dim=-1)
            accuracy = torch.sum((labels == pred_labels) * word_masks) / total_words
            pred_d = torch.argmax(logits_d, dim=-1)
            accuracy_d = torch.sum((d_labels == pred_d) * word_masks) / total_words

        return TaggerOutput(
            loss=loss,
            loss_d=loss_d,
            loss_labels=loss_labels,
            logits_d=logits_d,
            logits_labels=logits_labels,
            accuracy=accuracy,
            accuracy_d=accuracy_d,
        )

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_masks: torch.Tensor,
        keep_confidence: float = 0.0,
        min_error_prob: float = 0.0,
    ) -> TaggerPredictionOutput:
        """One inference pass. See prediction_from_logits()."""
        outputs = self.forward(input_ids, attention_mask)
        logits_labels = outputs.logits_labels
        logits_d = outputs.logits_d
        assert logits_labels is not None and logits_d is not None
        return prediction_from_logits(
            cast(TaggerConfig, self.config),
            logits_labels,
            logits_d,
            word_masks,
            keep_confidence=keep_confidence,
            min_error_prob=min_error_prob,
        )


def decode_label_ids(
    config: TaggerConfig, pred_label_ids: torch.Tensor
) -> list[list[str]]:
    id2label = config.id2label
    return [[id2label[i] for i in row.tolist()] for row in pred_label_ids]


def prediction_from_logits(
    config: TaggerConfig,
    logits_labels: torch.Tensor,
    logits_d: torch.Tensor,
    word_masks: torch.Tensor,
    keep_confidence: float = 0.0,
    min_error_prob: float = 0.0,
) -> TaggerPredictionOutput:
    """Turn raw logits into predicted tags.

    Shared by the PyTorch forward pass and the ONNX backend, so both apply the
    same $KEEP shift and detection threshold.
    """
    prob_labels = F.softmax(logits_labels, dim=-1)
    prob_d = F.softmax(logits_d, dim=-1)

    keep_id = config.label2id[TaggerConfig.KEEP_TAG]
    prob_labels[:, :, keep_id] += keep_confidence

    pred_label_ids = torch.argmax(prob_labels, dim=-1)

    incor_id = config.D_LABEL2ID[TaggerConfig.INCORRECT_TAG]
    prob_d_incor = prob_d[:, :, incor_id]
    max_error_prob = torch.max(prob_d_incor * word_masks, dim=-1).values
    pred_label_ids[max_error_prob < min_error_prob] = keep_id

    return TaggerPredictionOutput(
        probability_labels=prob_labels,
        probability_d=prob_d,
        pred_label_ids=pred_label_ids,
        pred_labels=decode_label_ids(config, pred_label_ids),
        max_error_probability=max_error_prob,
    )


AutoModel.register(TaggerConfig, Tagger)
