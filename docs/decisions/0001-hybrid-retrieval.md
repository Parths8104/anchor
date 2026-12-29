# Fuse ranks rather than raw scores

Dense vectors and exact words retrieve different kinds of evidence. The corpus contains code identifiers, so removing lexical matching would discard useful information. Sum a reciprocal contribution for each ranked appearance of a chunk. A score offset of 60 keeps the first result from dominating. The two rankers have equal influence.

BM25+ uses positive inverse document frequencies. Setting delta to zero avoids crediting absent terms. The one-document regression test was the reason to revisit the scoring variant. A learned reranker would need an evaluation set and a latency budget before adoption.
