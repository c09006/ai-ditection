from __future__ import annotations

import re
from dataclasses import dataclass

from backend.services.query_dictionary import QUERY_DICTIONARY


@dataclass(frozen=True)
class NormalizedQuery:
    original: str
    normalized: str
    language: str


def _clean_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip()).lower()


def _guess_language(query: str) -> str:
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", query):
        return "ja"
    return "en"


def normalize_query(query: str) -> NormalizedQuery:
    cleaned = _clean_query(query)
    if not cleaned:
        raise ValueError("Query is empty.")

    normalized = QUERY_DICTIONARY.get(cleaned, cleaned)
    language = _guess_language(cleaned)
    return NormalizedQuery(original=query.strip(), normalized=normalized, language=language)
