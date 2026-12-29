# Anchor

Ask questions about a small collection of Markdown documents and inspect the passages behind each answer. Anchor combines vector search with keyword search. The API returns the answer, numbered citations, and retrieval diagnostics.

## Try it without a model key

Use Python 3.12 and run these commands in the project root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/local_demo.py
python -m pytest -q
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The tokenizer downloads its encoding on first use. The demo indexes two documents in a temporary directory and prints the rank of the first matching document for each of three questions. It uses word hashing in place of hosted embeddings. It tests retrieval plumbing and produces no generated answers.

## Run the full pipeline

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Verify the embedding, generation and judge model IDs for your account. These operations send document text or questions to the configured provider and may incur charges. Use public sample documents first.

```bash
python scripts/ingest.py data/
python scripts/query.py "How does FastAPI resolve dependencies?"
python evals/run.py
uvicorn anchor.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Run the CLI before starting the server. For a running server, use its ingestion endpoint so both indexes and the cache update together. In a second terminal, try the following requests.

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ingest/text -H "Content-Type: application/json" -d '{"doc_id":"support","text":"Support opens at 9 AM Central.","source_path":"support.md"}'
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d '{"question":"When does support open?","top_k":4}'
curl http://127.0.0.1:8000/diagnostics/cache
```

Repeat the same question. A cached response should retain its source text and passage ID. Replace `support` with updated hours, then ask again. The next answer should reflect the new document.

## How the answer is assembled

1. `ingestion/pipeline.py` splits text into 512-token windows with 64 tokens of overlap by default. New vectors are computed before replacing the old content.
2. `retrieval/hybrid.py` queries Chroma and BM25+. Each ranked list contributes `1 / (60 + rank)` per chunk. The combined list defaults to four passages.
3. `generation/generator.py` maps bracketed numbers to those passages. A nonexistent number, truncated response or uncited substantive answer raises an error. A valid reference can still support the wrong claim.
4. `cache.py` compares question vectors at a default 0.95 cosine threshold, within the same effective `top_k`. A hit saves retrieval and generation. It still costs one question embedding. Evictions count removals at capacity, separate from explicit clears.

## Evaluation and limits

The four JSON cases in `evals/cases` include one expected refusal. `evals/run.py` writes a report with reference similarity, a model judgment, citation coverage and latency. A failed case or empty suite gives a nonzero exit. Inspect the report before changing thresholds. The judge and citation heuristics can both be wrong.

Run `ruff check src tests scripts evals` and `mypy src` for static checks. The service test exercises real storage with stubbed provider responses. The local demo found the correct document at rank one for all three questions with each method. The corpus is too small to show a hybrid advantage.

Use one process with trusted data. There is no user isolation. API reads and writes share a lock, so slow model calls can delay other queries. The vector store and BM25 snapshot have separate commits. After an interrupted write, rebuild both from the same source set. Re-ingest into new storage when upgrading from a pickle index or changing embedding models.

[Architecture and operating notes](ARCHITECTURE.md) · [MIT license](LICENSE)
