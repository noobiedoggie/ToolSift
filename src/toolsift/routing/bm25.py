"""A BM25 index that returns zeros instead of raising on empty input."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import bm25s  # pyright: ignore[reportMissingTypeStubs]


class Bm25:
    def __init__(self, corpus: Sequence[Sequence[str]]) -> None:
        self._size = len(corpus)
        self._model: Any = None
        if any(corpus):  # bm25s raises on a corpus with no tokens at all
            model: Any = bm25s.BM25()
            model.index([list(doc) for doc in corpus], show_progress=False)
            self._model = model

    def scores(self, query: Sequence[str]) -> list[float]:
        """One score per document, in document order."""
        if self._model is None or not query:
            return [0.0] * self._size
        return [float(s) for s in self._model.get_scores(list(query))]
