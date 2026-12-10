"""Find the policy sections most relevant to a question.

Two searches are combined:
  1. keyword search (BM25): which sections share words with the question
  2. meaning search (embeddings): which sections mean something similar
"""
import logging
import math
import re
from collections import Counter

import numpy as np

from app.ingest import Chunk, load_chunks

log = logging.getLogger(__name__)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # small model that runs on your own computer
TOP_K = 10             # how many sections we hand to the AI (we test this in step 6)
RRF_CONSTANT = 60     # standard value used when merging two rankings


def tokenize(text: str) -> list[str]:
    """Turn text into lowercase words, removing a final 's' (hotels -> hotel)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


def best_first(scores) -> list[int]:
    """Positions of the sections, highest score first."""
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


class BM25:
    """Keyword scoring: rare shared words count more; long sections are not favoured."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1  # how much repeating a word helps
        self.b = b    # how much we adjust for section length
        self.counts = [Counter(words) for words in documents]
        self.lengths = [len(words) for words in documents]
        self.average_length = sum(self.lengths) / len(self.lengths)
        containing = Counter(word for words in documents for word in set(words))
        total = len(documents)
        # idf = "how rare is this word": rare words get a bigger number.
        self.idf = {
            word: math.log((total - n + 0.5) / (n + 0.5) + 1)
            for word, n in containing.items()
        }

    def scores(self, query: list[str]) -> list[float]:
        result = []
        for counts, length in zip(self.counts, self.lengths):
            penalty = self.k1 * (1 - self.b + self.b * length / self.average_length)
            result.append(sum(
                self.idf.get(word, 0.0) * counts[word] * (self.k1 + 1) / (counts[word] + penalty)
                for word in query
            ))
        return result


class Retriever:
    """Holds the search index in memory."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.search_text) for c in chunks])
        self.model = None
        self.vectors = None
        try:
            from fastembed import TextEmbedding

            self.model = TextEmbedding(model_name=EMBEDDING_MODEL)
            # An embedding is a list of numbers that represents the meaning of a text.
            vectors = np.array(list(self.model.embed([c.search_text for c in chunks])))
            # Make every vector length 1, so a dot product equals cosine similarity.
            self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        except Exception as error:
            log.warning("Embedding model unavailable, using keyword search only: %s", error)

    @property
    def mode(self) -> str:
        return "hybrid" if self.vectors is not None else "keyword only"

    def search(self, question: str, k: int = TOP_K) -> list[Chunk]:
        """Return the k best sections for the question."""
        keyword_scores = self.bm25.scores(tokenize(question))
        # Sections sharing no words at all get no keyword rank.
        rankings = [[i for i in best_first(keyword_scores) if keyword_scores[i] > 0]]

        if self.vectors is not None:
            query = np.array(list(self.model.query_embed(question)))[0]
            similarity = self.vectors @ (query / np.linalg.norm(query))
            rankings.append(best_first(similarity))

        # Reciprocal Rank Fusion: a high place in either ranking earns more points.
        points = Counter()
        for ranking in rankings:
            for place, index in enumerate(ranking, start=1):
                points[index] += 1 / (RRF_CONSTANT + place)
        return [self.chunks[i] for i, _ in points.most_common(k)]


if __name__ == "__main__":
    # This part runs only when we test this file directly.
    retriever = Retriever(load_chunks())
    print("Mode:", retriever.mode)
    test_question = (
        "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
        "Is that within the limit, and who needs to approve my claim?"
    )
    for chunk in retriever.search(test_question):
        print(chunk.chunk_id)