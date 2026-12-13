import math
import re
from collections import Counter


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


def tokenize(text):
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]


class BM25Index:
    def __init__(self, metadata, k1=1.5, b=0.75):
        self.metadata = metadata
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(record["text"]) for record in metadata]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_length = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths else 1.0
        )
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        document_frequency = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        self.document_frequency = document_frequency
        self.document_count = len(metadata)

    def search(self, query, top_k):
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores = []
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            length = self.doc_lengths[index]
            for term in set(query_terms):
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                document_frequency = self.document_frequency[term]
                idf = math.log(
                    1.0 + (
                        (self.document_count - document_frequency + 0.5)
                        / (document_frequency + 0.5)
                    )
                )
                denominator = frequency + self.k1 * (
                    1.0 - self.b
                    + self.b * length / self.avg_length
                )
                score += idf * frequency * (self.k1 + 1.0) / denominator
            if score > 0:
                scores.append((index, score))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


def reciprocal_rank_fusion(dense_indices, lexical_indices, top_k, rrf_k=60):
    fused_scores = {}
    dense_ranks = {}
    lexical_ranks = {}

    for rank, index in enumerate(dense_indices, start=1):
        index = int(index)
        dense_ranks[index] = rank
        fused_scores[index] = fused_scores.get(index, 0.0) + 1.0 / (rrf_k + rank)

    for rank, index in enumerate(lexical_indices, start=1):
        index = int(index)
        lexical_ranks[index] = rank
        fused_scores[index] = fused_scores.get(index, 0.0) + 1.0 / (rrf_k + rank)

    ranked = sorted(
        fused_scores,
        key=lambda index: (-fused_scores[index], dense_ranks.get(index, 10**9),
                           lexical_ranks.get(index, 10**9), index)
    )
    return ranked[:top_k], fused_scores
