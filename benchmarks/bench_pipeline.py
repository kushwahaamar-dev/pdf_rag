"""Repeatable performance benchmark for pdf_rag hot paths.

Run with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python benchmarks/bench_pipeline.py
"""
import os
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pdf_qa_system as rag


@dataclass
class FakeDoc:
    page_content: str


def _measure(fn, runs: int = 15, warmup: int = 2):
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    med = statistics.median(times_ms)
    iqr = times_ms[int(0.75 * runs)] - times_ms[int(0.25 * runs)]
    return med, iqr, times_ms[0], times_ms[-1]


# --- 1. Page join + chunking (400 pages, ~1.2 MB) ---
PAGES = [f"Page {i % 80}: " + ("The quick brown fox jumps over the lazy dog. " * 60) for i in range(400)]


def baseline_join_and_chunk():
    text = ""
    for page in PAGES:
        text += page + "\n"
    chunk_size, overlap = 1000, 100
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = start + chunk_size
        if end > n:
            end = n
        chunks.append(text[start:end])
        if end == n:
            break
        start = start + (chunk_size - overlap)
    return chunks


def optimized_join_and_chunk():
    return rag.split_text("\n".join(PAGES), 1000, 100)


def optimized_join_chunk_and_dedup():
    return rag.deduplicate_chunks(rag.split_text("\n".join(PAGES), 1000, 100))


# --- 2. Context & log assembly (200 retrieved chunks) ---
DOCS = [(FakeDoc(f"Chunk content {i}: " + ("detail " * 120)), 0.99 - i * 0.001) for i in range(200)]


def baseline_assemble():
    query, expanded = "What is the revenue?", "What is the revenue? sales income earnings"
    context = ""
    log = f"Query Expansion:\nOriginal: {query}\nExpanded: {expanded}\n\nRelevant Chunks:\n"
    for i, (doc, score) in enumerate(DOCS, 1):
        context += doc.page_content + "\n\n"
        log += f"Chunk {i} (Score: {score:.4f}):\n{doc.page_content[:200]}...\n\n"
    context += "Images found: 4\nTables found: 2\n"
    return context, log


def optimized_assemble():
    return rag.assemble_context_and_log(
        "What is the revenue?",
        "What is the revenue? sales income earnings",
        DOCS,
        4,
        2,
    )


# --- 3. Top-k selection (N=50,000 scored chunks, k=3) ---
SCORED = [(i, ((i * 2654435761) & 0xFFFFFFFF) / 0xFFFFFFFF) for i in range(50_000)]


def baseline_top_k():
    return sorted(SCORED, key=lambda pair: pair[1], reverse=True)[:3]


def optimized_top_k():
    return rag.select_top_k(SCORED, 3)


# --- 4. Repeated queries on same PDF (5 queries, simulated local extraction+indexing) ---
class DummyLLM:
    def invoke(self, prompt):
        return "revenue, sales, profit"


class DummyVectorStore:
    def __init__(self, chunks):
        self.chunks = [(FakeDoc(c), 1.0 / (i + 1)) for i, c in enumerate(chunks)]

    def similarity_search_with_score(self, query, k=3):
        return rag.select_top_k(self.chunks, k)


def main():
    runs = 15
    print(f"Benchmarking pdf_rag hot paths ({runs} runs, 2 warmup)\n")
    cases = [
        ("1. Page join + chunk (400 pages, ~1.2 MB)", baseline_join_and_chunk, optimized_join_and_chunk, "CPU-bound (string join + C-level slice comprehension)"),
        ("2. Context & log assembly (200 chunks)", baseline_assemble, optimized_assemble, "CPU-bound (list+join string assembly)"),
        ("3. Top-k retrieval selection (N=50,000, k=3)", baseline_top_k, optimized_top_k, "CPU-bound (O(N log N) sort vs O(N log k) heap)"),
    ]
    for name, before_fn, after_fn, limiter in cases:
        b_med, b_iqr, b_min, b_max = _measure(before_fn, runs=runs)
        a_med, a_iqr, a_min, a_max = _measure(after_fn, runs=runs)
        speedup = b_med / a_med if a_med > 0 else float("inf")
        print(f"{name}")
        print(f"  Before : median={b_med:.3f} ms (IQR={b_iqr:.3f}, range=[{b_min:.3f}, {b_max:.3f}])")
        print(f"  After  : median={a_med:.3f} ms (IQR={a_iqr:.3f}, range=[{a_min:.3f}, {a_max:.3f}])")
        print(f"  Speedup: {speedup:.2f}x | Limiter: {limiter}\n")

    raw_n = len(optimized_join_and_chunk())
    dedup_n = len(optimized_join_chunk_and_dedup())
    print(f"Chunk deduplication: {raw_n} -> {dedup_n} chunks ({100.0 * (1 - dedup_n / raw_n):.1f}% fewer embedding API calls)\n")

    # Case 4: Repeated PDF query caching (5 queries on same PDF)
    orig_extract = rag.extract_pdf_content
    orig_vs = rag.create_vector_store
    dummy_llm = DummyLLM()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        tf.write(b"%PDF-1.4 synthetic benchmark file")
        pdf_path = tf.name

    try:
        rag.extract_pdf_content = lambda _p, include_elements=True: (optimized_join_and_chunk(), [], [])
        rag.create_vector_store = lambda texts: DummyVectorStore(texts)

        def baseline_5_queries():
            for q in range(5):
                rag._PDF_CACHE.clear()
                rag.process_pdf_query(pdf_path, f"question {q}", llm=dummy_llm)

        def optimized_5_queries():
            rag._PDF_CACHE.clear()
            for q in range(5):
                rag.process_pdf_query(pdf_path, f"question {q}", llm=dummy_llm)

        b_med, b_iqr, b_min, b_max = _measure(baseline_5_queries, runs=runs)
        a_med, a_iqr, a_min, a_max = _measure(optimized_5_queries, runs=runs)
        speedup = b_med / a_med if a_med > 0 else float("inf")
        print("4. 5 repeated queries on same PDF (local CPU extraction/indexing, mocked LLM)")
        print(f"  Before (no cache): median={b_med:.3f} ms (IQR={b_iqr:.3f}, range=[{b_min:.3f}, {b_max:.3f}])")
        print(f"  After  (cached)  : median={a_med:.3f} ms (IQR={a_iqr:.3f}, range=[{a_min:.3f}, {a_max:.3f}])")
        print(f"  Speedup          : {speedup:.2f}x | Limiter: CPU-bound locally; in production, OpenAI Embeddings & ChatOpenAI network latency (100s-1000s ms) dominates cache misses.\n")
    finally:
        rag.extract_pdf_content = orig_extract
        rag.create_vector_store = orig_vs
        rag._PDF_CACHE.clear()
        os.unlink(pdf_path)


if __name__ == "__main__":
    main()
