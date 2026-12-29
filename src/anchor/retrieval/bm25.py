"""Small-corpus lexical index with a replaceable JSON snapshot."""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Plus

from anchor.config import get_settings
from anchor.ingestion.chunker import Chunk
from anchor.retrieval.vector_store import RetrievedChunk

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Rebuild on writes. Keep only the source rows on disk."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self.persist_path = persist_path or get_settings().bm25_index_path
        self.rows: dict[str, dict[str, str | int]] = {}
        if self.persist_path.is_file():
            self.rows = json.loads(self.persist_path.read_text(encoding="utf-8"))
        self._fit()

    def _fit(self) -> None:
        corpus = [tokenize(str(row["text"])) for row in self.rows.values()]
        # Positive IDF keeps single-document matches. Zero delta keeps
        # documents without any matching token at a zero score.
        self._bm25 = BM25Plus(corpus, delta=0.0) if any(corpus) else None

    def replace_document(self, doc_id: str, chunks: list[Chunk], source_path: str) -> None:
        if any(c.doc_id != doc_id for c in chunks):
            raise ValueError("Mismatched document IDs")
        self.rows = {k: v for k, v in self.rows.items() if v["doc_id"] != doc_id}
        self.add(chunks, source_path)

    def add(self, chunks: list[Chunk], source_path: str = "") -> None:
        for c in chunks:
            self.rows[c.chunk_id] = dict(
                doc_id=c.doc_id, chunk_index=c.chunk_index, text=c.text, source_path=source_path
            )
        self._fit()

    def query(self, text: str, top_k: int = 10) -> list[RetrievedChunk]:
        if self._bm25 is None or top_k <= 0:
            return []
        scores = self._bm25.get_scores(tokenize(text))
        pairs = sorted(zip(self.rows, scores, strict=True), key=lambda pair: -pair[1])
        out = []
        for key, score in pairs[:top_k]:
            if score <= 0:
                break
            row = self.rows[key]
            out.append(
                RetrievedChunk(
                    chunk_id=key,
                    doc_id=str(row["doc_id"]),
                    chunk_index=int(row["chunk_index"]),
                    text=str(row["text"]),
                    score=float(score / pairs[0][1]),
                    source_path=str(row["source_path"]),
                )
            )
        return out

    def save(self) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.persist_path.with_name(self.persist_path.name + ".tmp")
        tmp.write_text(json.dumps(self.rows, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.persist_path)
