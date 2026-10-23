"""Split natural English into tokens and glue the tokens back together.

The tagger works on whitespace-tokenized sentences, so punctuation has to be a
token of its own: otherwise ``school,`` and ``school`` are unrelated words to
the encoder, and a predicted comma has nowhere to go. These helpers add that
step for callers holding ordinary text, and undo it for the output.
"""

from __future__ import annotations

import re

#: A word -- letters, digits and the apostrophes or hyphens inside
#: contractions and compounds -- or else any single non-space character, which
#: makes punctuation and quotes tokens of their own.
_TOKEN_PATTERN = re.compile(r"\w+(?:['’\-]\w+)*|[^\s]")

#: Closing punctuation, which hugs the token before it.
_NO_SPACE_BEFORE = frozenset(".,!?:;)]}")

#: Opening punctuation, which hugs the token after it.
_NO_SPACE_AFTER = frozenset("([{$")

#: A quote is opening the first time it is seen and closing the second, which
#: is enough to keep both ends attached to the word they quote.
_QUOTES = frozenset("\"'")


def tokenize_sentence(text: str) -> list[str]:
    """Tokens of a natural sentence, ready for the tagger.

    Words stay whole, contractions (``don't``, ``we're``) and hyphenated
    compounds (``well-known``) included, and punctuation becomes a token of
    its own:

    >>> tokenize_sentence("He went to school, right?")
    ['He', 'went', 'to', 'school', ',', 'right', '?']
    """
    return _TOKEN_PATTERN.findall(text)


def detokenize_sentence(tokens: list[str]) -> str:
    """The natural sentence a token list spells, without orphan spaces.

    Closing punctuation attaches to the token before it, opening punctuation
    to the one after it, and a quoted word keeps its quotes tight:

    >>> detokenize_sentence(["He", "went", "to", "school", ",", "right", "?"])
    'He went to school, right?'
    """
    out = ""
    attach = False  # the next token continues the current one
    open_quotes: set[str] = set()

    for i, token in enumerate(tokens):
        token = token.strip()
        if not token:
            continue

        if token in _QUOTES:
            if token in open_quotes:
                open_quotes.discard(token)
                out += token
                attach = False
            else:
                open_quotes.add(token)
                out += ("" if attach or not out else " ") + token
                attach = True
            continue

        if token in _NO_SPACE_BEFORE:
            # A dot between two numbers is a decimal point, not a full stop.
            attach = (
                token == "."
                and out[-1:].isdigit()
                and i + 1 < len(tokens)
                and tokens[i + 1][:1].isdigit()
            )
            out += token
        else:
            out += ("" if attach or not out else " ") + token
            attach = token in _NO_SPACE_AFTER

    return out
