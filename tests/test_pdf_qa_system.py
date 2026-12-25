"""Unit and Hypothesis property-based tests for pdf_qa_system.

Tests cover chunking bounds/overlap/coverage, deduplication, top-k bounds,
prompt/context assembly, RAG pipeline context propagation, caching, and edge cases.
"""
import os
import sys
import tempfile
from dataclasses import dataclass

import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pdf_qa_system as rag


@dataclass
class DummyDoc:
    page_content: str


class DummyLLM:
    def __init__(self, reply="alpha, beta, gamma"):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.reply


class DummyVectorStore:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def similarity_search_with_score(self, query, k=3):
        self.queries.append((query, k))
        return rag.select_top_k(self.docs, k)



@settings(max_examples=200)
@given(
    text=st.text(min_size=1, max_size=500),
    chunk_size=st.integers(min_value=1, max_value=100),
    overlap_ratio=st.floats(min_value=0.0, max_value=0.999999),
)
def test_split_text_bounds_overlap_and_lossless_coverage(text, chunk_size, overlap_ratio):
    chunk_overlap = int(chunk_size * overlap_ratio)
    if chunk_overlap >= chunk_size:
        chunk_overlap = chunk_size - 1

    chunks = rag.split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    assert len(chunks) >= 1
    for c in chunks:
        assert 1 <= len(c) <= chunk_size

    # Exact overlap between consecutive chunks
    if chunk_overlap > 0:
        for prev, nxt in zip(chunks, chunks[1:]):
            assert prev[-chunk_overlap:] == nxt[:chunk_overlap]

    # Exact lossless reconstruction of original text (proves full coverage & order)
    reconstructed = chunks[0] + "".join(c[chunk_overlap:] for c in chunks[1:])
    assert reconstructed == text


@given(
    text=st.text(min_size=0, max_size=50),
    chunk_size=st.integers(min_value=-20, max_value=0),
    chunk_overlap=st.integers(min_value=-10, max_value=20),
)
def test_split_text_rejects_non_positive_chunk_size(text, chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        rag.split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@given(
    text=st.text(min_size=1, max_size=50),
    chunk_size=st.integers(min_value=1, max_value=50),
    extra=st.integers(min_value=0, max_value=50),
)
def test_split_text_rejects_overlap_ge_chunk_size(text, chunk_size, extra):
    # Guards against infinite loop when chunk_overlap >= chunk_size
    with pytest.raises(ValueError):
        rag.split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_size + extra)


@given(
    text=st.text(min_size=1, max_size=50),
    chunk_size=st.integers(min_value=1, max_value=50),
    neg_overlap=st.integers(min_value=-50, max_value=-1),
)
def test_split_text_rejects_negative_overlap(text, chunk_size, neg_overlap):
    with pytest.raises(ValueError):
        rag.split_text(text, chunk_size=chunk_size, chunk_overlap=neg_overlap)


def test_split_text_empty_input():
    assert rag.split_text("", chunk_size=10, chunk_overlap=2) == []



@given(chunks=st.lists(st.text(max_size=30), max_size=100))
def test_deduplicate_chunks_properties(chunks):
    dedup = rag.deduplicate_chunks(chunks)
    assert len(dedup) <= len(chunks)
    assert len(dedup) == len(set(dedup))
    assert all(c != "" for c in dedup)
    expected = []
    for c in chunks:
        if c and c not in expected:
            expected.append(c)
    assert dedup == expected
    assert rag.deduplicate_chunks(dedup) == dedup



@given(
    items=st.lists(
        st.tuples(st.integers(), st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6)),
        max_size=100,
    ),
    k=st.integers(min_value=0, max_value=120),
)
def test_select_top_k_bounds_and_ordering(items, k):
    top = rag.select_top_k(items, k)
    assert len(top) == min(k, len(items))
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)
    expected_scores = sorted((s for _, s in items), reverse=True)[:k]
    assert scores == expected_scores


@given(k=st.integers(min_value=-100, max_value=-1))
def test_select_top_k_rejects_negative_k(k):
    with pytest.raises(ValueError):
        rag.select_top_k([("a", 1.0)], k)



@given(
    query=st.text(min_size=1, max_size=80),
    expanded=st.text(min_size=1, max_size=120),
    docs=st.lists(
        st.tuples(st.text(min_size=1, max_size=300), st.floats(min_value=0.0, max_value=10.0, allow_nan=False)),
        max_size=10,
    ),
    num_images=st.integers(min_value=0, max_value=50),
    num_tables=st.integers(min_value=0, max_value=50),
)
def test_assemble_context_and_log_preserves_content(query, expanded, docs, num_images, num_tables):
    doc_pairs = [(DummyDoc(text), score) for text, score in docs]
    context, log = rag.assemble_context_and_log(query, expanded, doc_pairs, num_images, num_tables)
    for text, _ in docs:
        assert text in context
    assert f"Images found: {num_images}" in context
    assert f"Tables found: {num_tables}" in context
    assert f"Original: {query}" in log
    assert f"Expanded: {expanded}" in log
    prompt = rag.QA_PROMPT_TEMPLATE.format(context=context, question=query)
    assert context in prompt
    assert query in prompt


@given(
    query=st.text(min_size=1, max_size=50),
    raw_terms=st.lists(st.text(alphabet=st.characters(blacklist_characters=","), max_size=20), max_size=8),
)
def test_expand_user_query_clean_formatting(query, raw_terms):
    llm = DummyLLM(reply=", ".join(raw_terms))
    expanded = rag.expand_user_query(query, llm=llm)
    assert expanded.startswith(query)
    non_empty = [t.strip() for t in raw_terms if t.strip()]
    if not non_empty:
        assert expanded == query
    else:
        for term in non_empty:
            assert term in expanded



def test_run_rag_pipeline_passes_assembled_context_to_llm():
    llm = DummyLLM(reply="term1, term2")
    vs = DummyVectorStore([(DummyDoc("Revenue grew 42% in Q4."), 0.95)])
    result, log = rag.run_rag_pipeline("What was Q4 growth?", vs, ["img1"], ["tbl1"], llm=llm, k=3)
    assert result == "term1, term2"
    # Second LLM call is the QA prompt; it MUST include the retrieved context and media counts
    assert len(llm.prompts) == 2
    qa_prompt = llm.prompts[1]
    assert "Revenue grew 42% in Q4." in qa_prompt
    assert "Images found: 1" in qa_prompt
    assert "Tables found: 1" in qa_prompt
    assert "What was Q4 growth?" in qa_prompt
    assert "Revenue grew 42% in Q4." in log


def test_empty_pdf_and_vectorstore_edge_cases():
    assert rag.create_vector_store([]) is None
    llm = DummyLLM(reply="fallback answer")
    result, log = rag.run_rag_pipeline("Anything?", None, [], [], llm=llm, k=3)
    assert result == "fallback answer"
    assert "Images found: 0" in llm.prompts[1]
    with pytest.raises(ValueError):
        rag.run_rag_pipeline("Anything?", None, [], [], llm=llm, k=-1)


def test_process_pdf_query_caches_until_file_changes(monkeypatch):
    extract_calls = []
    vs_calls = []

    def fake_extract(path, include_elements=True):
        extract_calls.append(path)
        return (["chunk A"], [], [])

    def fake_vs(texts):
        vs_calls.append(texts)
        return DummyVectorStore([(DummyDoc(t), 1.0) for t in texts])

    monkeypatch.setattr(rag, "extract_pdf_content", fake_extract)
    monkeypatch.setattr(rag, "create_vector_store", fake_vs)
    rag._PDF_CACHE.clear()

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        tf.write(b"%PDF-1.4 v1")
        path = tf.name

    try:
        llm = DummyLLM(reply="ok")
        rag.process_pdf_query(path, "q1", llm=llm)
        rag.process_pdf_query(path, "q2", llm=llm)
        assert len(extract_calls) == 1
        assert len(vs_calls) == 1

        # Modify file -> cache invalidates
        with open(path, "ab") as f:
            f.write(b"\n%updated")
        rag.process_pdf_query(path, "q3", llm=llm)
        assert len(extract_calls) == 2
        assert len(vs_calls) == 2
    finally:
        rag._PDF_CACHE.clear()
        os.unlink(path)


def test_pdf_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(rag, "extract_pdf_content", lambda path, include_elements=True: (["chunk A"], [], []))
    monkeypatch.setattr(rag, "create_vector_store", lambda texts: DummyVectorStore([(DummyDoc(t), 1.0) for t in texts]))
    rag._PDF_CACHE.clear()
    paths = []
    try:
        llm = DummyLLM(reply="ok")
        for _ in range(rag._PDF_CACHE_MAX + 3):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                tf.write(b"%PDF-1.4")
                paths.append(tf.name)
            rag.process_pdf_query(paths[-1], "q", llm=llm)
        assert len(rag._PDF_CACHE) == rag._PDF_CACHE_MAX
    finally:
        rag._PDF_CACHE.clear()
        for p in paths:
            os.unlink(p)


def test_tables_are_counted_only_for_questions_about_them(monkeypatch):
    table_scans = []
    monkeypatch.setattr(rag, "extract_pdf_content", lambda path, include_elements=True: (["chunk A"], ["Page 1, Image 1"], None))
    monkeypatch.setattr(rag, "count_pdf_tables", lambda path: table_scans.append(path) or ["Page 1, Table 1", "Page 2, Table 1"])
    monkeypatch.setattr(rag, "create_vector_store", lambda texts: DummyVectorStore([(DummyDoc(t), 1.0) for t in texts]))
    rag._PDF_CACHE.clear()

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        tf.write(b"%PDF-1.4")
        path = tf.name

    try:
        llm = DummyLLM(reply="ok")
        _, _, n_images, n_tables, _ = rag.process_pdf_query(path, "Who wrote this?", llm=llm)
        assert (n_images, n_tables) == (1, None)
        assert table_scans == []
        assert "Images found: 1" in llm.prompts[1]
        assert "Tables found" not in llm.prompts[1]

        _, _, _, n_tables, _ = rag.process_pdf_query(path, "How many Tables are there?", llm=llm)
        assert n_tables == 2
        assert "Tables found: 2" in llm.prompts[3]

        # the count is kept, so later questions still see it without another scan
        _, _, _, n_tables, _ = rag.process_pdf_query(path, "Who wrote this?", llm=llm)
        assert n_tables == 2
        assert len(table_scans) == 1
    finally:
        rag._PDF_CACHE.clear()
        os.unlink(path)


@pytest.mark.parametrize("query,expected", [
    ("What does the table on page 3 say?", True),
    ("Describe the IMAGES", True),
    ("Summarize figure 2", True),
    ("What is the main argument?", False),
    ("Is the author tabletop gaming?", False),
])
def test_asks_about_elements(query, expected):
    assert rag.asks_about_elements(query) is expected


def test_gradio_status_says_when_tables_were_not_counted(monkeypatch):
    monkeypatch.setattr(rag, "process_pdf_query", lambda path, query: ("a", 3, 1, None, "log"))
    _, status = rag.gradio_interface("file.pdf", "q")
    assert "Tables extracted: not counted" in status
    monkeypatch.setattr(rag, "process_pdf_query", lambda path, query: ("a", 3, 1, 0, "log"))
    _, status = rag.gradio_interface("file.pdf", "q")
    assert "Tables extracted: 0\n" in status


def test_gradio_interface_missing_inputs():
    assert rag.gradio_interface(None, "q") == ("Please upload a PDF and enter a question.", "")
    assert rag.gradio_interface("file.pdf", "") == ("Please upload a PDF and enter a question.", "")
