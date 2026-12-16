"""Tokenizer for BM25: split, split camelCase, lowercase, drop stopwords. No stemming."""

from __future__ import annotations

import re

# Split on anything that isn't a letter or digit (Unicode-aware), including "_".
_SEPARATORS = re.compile(r"[\W_]+")
# camelCase and acronym boundaries: "createIssue" -> create/Issue, "HTTPRequest" -> HTTP/Request.
# An acronym plural stays whole: "URLs" -> urls, not "UR" + "Ls".
# A digit before a lone capital stays joined: "3D" -> 3d, while "v2Request" -> v2/Request.
_CAMEL_BOUNDARY = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[0-9])(?=[A-Z][a-z])|(?<=[A-Z])(?=[A-Z][a-z])(?![A-Z]s\b)"
)

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "for", "from",
        "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "please", "so", "that",
        "the", "this", "to", "was", "we", "what", "with", "would", "you", "your",
        # Follow-up filler ("do it for the other one too, now"): says nothing about the task.
        "also", "her", "him", "now", "one", "other", "s", "them", "then", "they", "too",
    }
)  # fmt: skip


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for chunk in _SEPARATORS.split(text):
        # Every boundary needs a capital after it: most chunks skip the second regex.
        parts = _CAMEL_BOUNDARY.split(chunk) if chunk.lower() != chunk else (chunk,)
        for part in parts:
            word = part.lower()
            if word and word not in STOPWORDS:
                tokens.append(word)
    return tokens
