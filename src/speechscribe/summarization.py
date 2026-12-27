"""Deterministic extractive summaries: select original sentences, never invent text."""

import math
import re
from collections import Counter

STOP_WORDS = set(
    "a an and are as at be been but by for from had has have he her his i in is it its of on or our she that the their them they this to was we were will with you your".split()
)


def summarize(texts, max_sentences=5):
    if not 1 <= max_sentences <= 50:
        raise ValueError("Summary length must be between 1 and 50 sentences")
    sentences = list(
        dict.fromkeys(
            sentence.strip()
            for text in texts
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
            if sentence.strip()
        )
    )
    words = [
        [
            word
            for word in re.findall(r"\b\w+\b", text.lower())
            if word not in STOP_WORDS
        ]
        for text in sentences
    ]
    frequency = Counter(word for sentence in words for word in set(sentence))
    scores = [
        sum(math.log1p(frequency[word]) for word in sentence) / max(1, len(sentence))
        for sentence in words
    ]
    chosen = sorted(
        sorted(range(len(sentences)), key=lambda i: (-scores[i], i))[:max_sentences]
    )
    return "\n".join(sentences[index] for index in chosen)
