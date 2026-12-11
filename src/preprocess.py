"""Text preprocessing utilities for fake news classification."""

import re
import string
from typing import Iterable

from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords


DEFAULT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with",
}


def get_stopword_set(extra_words: Iterable[str] | None = None) -> set[str]:
    """Return English stopwords with punctuation, downloading NLTK data if needed."""
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
        except Exception:
            words = set(DEFAULT_STOPWORDS)

    words.update(string.punctuation)
    if extra_words:
        words.update(w.lower() for w in extra_words)
    return words


def clean_text(text: str, stop_words: set[str] | None = None) -> str:
    """Strip HTML tags, URLs, stopwords, and punctuation from raw article text."""
    if not isinstance(text, str) or not text.strip():
        return "placeholder"

    parsed = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    without_urls = re.sub(r"http\S+|www\.\S+", "", parsed)
    tokens_to_skip = stop_words if stop_words is not None else get_stopword_set()

    kept = [
        token.strip()
        for token in without_urls.split()
        if token.strip() and token.strip().lower() not in tokens_to_skip
    ]
    cleaned = " ".join(kept)
    return cleaned if cleaned else "placeholder"
