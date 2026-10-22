"""Fixtures for a tiny tagger built from scratch, with no download.

The vocabulary and encoder are small on purpose: the suite runs in a few
seconds and works with the network unavailable.
"""

from __future__ import annotations

import pytest
import torch
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers import BertConfig, PreTrainedTokenizerFast

from gec_tagger.config import TaggerConfig
from gec_tagger.modeling import Tagger
from gec_tagger.predictor import Predictor

WORDS = [
    "a",
    "cat",
    "car",
    "dog",
    "go",
    "goes",
    "has",
    "have",
    "he",
    "is",
    "late",
    "said",
    "school",
    "she",
    "stopped",
    "they",
    "to",
    "went",
]

# <PAD> has to be last: the tag head predicts ids 0..n-2.
LABEL2ID = {
    "$KEEP": 0,
    "$DELETE": 1,
    "$REPLACE_dog": 2,
    "$APPEND_a": 3,
    "$TRANSFORM_CASE_CAPITAL": 4,
    "$TRANSFORM_VERB_VB_VBD": 5,
    "<OOV>": 6,
    "<PAD>": 7,
}


def _build_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4}
    for word in WORDS:
        vocab[word] = len(vocab)

    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.normalizer = normalizers.BertNormalizer(lowercase=True)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.decoder = decoders.WordPiece()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    return tokenizer


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = _build_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": ["$START"]})
    return tokenizer


@pytest.fixture(scope="session")
def tiny_model(tokenizer) -> Tagger:
    torch.manual_seed(0)
    encoder_config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    config = TaggerConfig(
        model_id="tiny-local-encoder",
        label2id=dict(LABEL2ID),
        max_length=32,
        encoder_vocab_size=len(tokenizer),
        encoder_config=encoder_config.to_dict(),
    )
    return Tagger(config)


@pytest.fixture(scope="session")
def predictor(tokenizer, tiny_model) -> Predictor:
    return Predictor(
        model=tiny_model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        batch_size=4,
        n_iterations=3,
    )
