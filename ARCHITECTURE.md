# Index and answer consistency

The FastAPI lifespan creates one ingestion pipeline, one retriever sharing its stores, one generator and one process-local cache. Synchronous routes run on worker threads. A shared lock covers ingestion and the query path so an old answer cannot be written back after an update.

## Replacement

Document IDs and zero-based positions form chunk keys. The ingestion path computes embeddings, upserts current keys, removes obsolete keys, replaces the entire document in BM25+, then atomically replaces a JSON snapshot. This ordering preserves the previous index if embedding fails. A crash between the two stores can still leave them out of sync. For multiple writers, build and publish a versioned index pair, then include the published generation in cache keys.

## Ranking

A passage ranked third in both lists scores 2/63, about 0.03175. A passage ranked first in just one scores 1/61, about 0.01639. Agreement can win even if both rankers made the same mistake. The local demo uses hashed tokens and shares much of its signal with BM25+. A useful experiment needs labeled passages, paraphrases, unfamiliar identifiers and no-answer questions.

## Cache

A linear scan costs O(Nd) for N cached vectors of dimension d. LRU reordering is constant time. Store the citations alongside the answer and scope comparisons by requested passage count. A high similarity score does not prove equivalent intent. Test negations, dates, quantities and entity changes before enabling semantic reuse on sensitive content. Never mix tenants in a shared cache.

## Evaluation

The coverage measure counts long sentence fragments with a bracketed reference. It can miss short claims. A refusal only passes if the reference also expects one. The judge sees the cited passages and answer, so it cannot determine whether a better unseen passage existed. Measure retrieval independently from generation.
