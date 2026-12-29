"""Reproducible local retrieval check. No provider key or generation required."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from anchor.ingestion.chunker import TokenChunker
from anchor.ingestion.pipeline import IngestionPipeline
from anchor.retrieval.bm25 import BM25Index, tokenize
from anchor.retrieval.hybrid import HybridRetriever
from anchor.retrieval.vector_store import VectorStore


class LocalVectors:
    """Feature hashing serves as a lexical control for integration tests."""

    def embed(self, texts):
        result = []
        for text in texts:
            counts = [0.0] * 512
            for word in tokenize(text):
                pos = int.from_bytes(
                    hashlib.blake2s(word.encode(), digest_size=4).digest(), "big"
                ) % len(counts)
                counts[pos] += 1
            norm = math.sqrt(sum(v * v for v in counts)) or 1
            result.append([v / norm for v in counts])
        return result


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    with TemporaryDirectory() as td:
        vectors = LocalVectors()
        db = VectorStore(str(Path(td) / "index"))
        bm25 = BM25Index(Path(td) / "sparse.json")
        pipeline = IngestionPipeline(TokenChunker(160, 24), vectors, db, bm25)
        for path in sorted((root / "data").glob("*.md")):
            pipeline.ingest_text(path.stem, path.read_text(encoding="utf-8"), path.name)
        retriever = HybridRetriever(db, bm25, vectors)
        for case in sorted((root / "evals/cases").glob("*.json")):
            test = json.loads(case.read_text())
            if case.name.startswith("refusal"):
                continue
            expected = "fastapi_intro" if case.name.startswith("fastapi") else "python_basics"
            query = test["question"]
            vector = vectors.embed([query])[0]
            ranks = {
                "hash": db.query(vector, 10),
                "bm25": bm25.query(query, 10),
                "fusion": retriever.retrieve(query, top_k=4, query_embedding=vector).chunks,
            }
            first = {
                name: next((i for i, r in enumerate(items[:4], 1) if r.doc_id == expected), None)
                for name, items in ranks.items()
            }
            rows.append(
                {
                    "id": test["id"],
                    "expected": expected,
                    "first_correct_doc_at_4": first,
                    "first_chunk": ranks["fusion"][0].chunk_id,
                }
            )
        print(
            json.dumps(
                {"experiment": "document-rank-smoke-test", "chunks": db.count(), "cases": rows},
                indent=2,
            )
        )
        if len(rows) != 3 or not all(row["first_correct_doc_at_4"]["fusion"] for row in rows):
            raise SystemExit("Check the bundled document ranks")


if __name__ == "__main__":
    main()
