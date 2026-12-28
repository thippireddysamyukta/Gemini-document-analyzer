"""Data science NLP analytics using Pandas, NumPy, and Scikit-learn."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty cleaned sentences."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text into lowercase alphanumeric word tokens."""
    tokens = [w.lower() for w in _WORD_RE.findall(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return tokens


def _estimate_syllables(word: str) -> int:
    """Heuristic syllable counter for readability estimation."""
    word = word.lower()
    if len(word) <= 3:
        return 1
    groups = _VOWEL_GROUP_RE.findall(word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def compute_text_stats(text: str) -> dict[str, float | int]:
    """Compute core quantitative NLP and readability statistics."""
    sentences = split_sentences(text)
    words = tokenize(text, remove_stopwords=False)
    content_words = tokenize(text, remove_stopwords=True)

    word_count = len(words)
    sentence_count = max(len(sentences), 1) if word_count > 0 else 0
    unique_words = len(set(words))
    char_count = len(text)
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
    avg_sentence_len = (word_count / sentence_count) if sentence_count else 0.0
    lexical_diversity = (unique_words / word_count) if word_count else 0.0
    reading_time_min = round(word_count / 200.0, 2) if word_count else 0.0

    # Flesch Reading Ease approximation
    if word_count and sentence_count:
        syllables = sum(_estimate_syllables(w) for w in words)
        flesch = 206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (syllables / word_count)
        flesch = round(float(np.clip(flesch, 0.0, 100.0)), 1)
    else:
        flesch = 0.0

    return {
        "characters": char_count,
        "words": word_count,
        "unique_words": unique_words,
        "content_words": len(content_words),
        "sentences": sentence_count,
        "avg_word_length": round(avg_word_len, 2),
        "avg_sentence_length": round(avg_sentence_len, 2),
        "lexical_diversity": round(lexical_diversity, 3),
        "reading_time_min": reading_time_min,
        "flesch_reading_ease": flesch,
    }


def extract_word_frequencies(text: str, top_n: int = 15) -> pd.DataFrame:
    """Return top content word frequencies (stopwords removed) as a DataFrame."""
    tokens = tokenize(text, remove_stopwords=True)
    if not tokens:
        return pd.DataFrame(columns=["term", "count", "share_pct"])
    total = len(tokens)
    counts = Counter(tokens).most_common(top_n)
    return pd.DataFrame(
        [
            {"term": term, "count": cnt, "share_pct": round((cnt / total) * 100, 2)}
            for term, cnt in counts
        ]
    )


def extract_tfidf_keywords(
    text: str,
    top_n: int = 15,
    ngram_range: tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """Rank keywords and keyphrases using TF-IDF across document sentences."""
    sentences = split_sentences(text)
    if not sentences:
        return pd.DataFrame(columns=["keyword", "tfidf_score"])

    corpus = sentences if len(sentences) >= 2 else [text]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        max_features=2000,
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9'-]+\b",
    )
    try:
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return pd.DataFrame(columns=["keyword", "tfidf_score"])

    scores = np.asarray(matrix.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    top_idx = np.argsort(scores)[::-1][:top_n]

    return pd.DataFrame(
        [
            {"keyword": str(terms[i]), "tfidf_score": round(float(scores[i]), 4)}
            for i in top_idx
            if scores[i] > 0
        ]
    )


def sentence_length_series(text: str) -> pd.DataFrame:
    """Return word count per sentence for distribution plotting."""
    sentences = split_sentences(text)
    if not sentences:
        return pd.DataFrame(columns=["sentence_index", "word_count"])
    rows = [
        {"sentence_index": idx + 1, "word_count": len(tokenize(s))}
        for idx, s in enumerate(sentences)
    ]
    return pd.DataFrame(rows)


def extractive_summary(text: str, num_sentences: int = 3) -> list[str]:
    """Select the highest-scoring representative sentences via TF-IDF weighting."""
    sentences = split_sentences(text)
    if len(sentences) <= num_sentences:
        return sentences

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf = vectorizer.fit_transform(sentences)
    except ValueError:
        return sentences[:num_sentences]

    sentence_scores = np.asarray(tfidf.sum(axis=1)).ravel()
    top_indices = np.argsort(sentence_scores)[::-1][:num_sentences]
    ordered = sorted(int(i) for i in top_indices)
    return [sentences[i] for i in ordered]
