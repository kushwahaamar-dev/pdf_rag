import heapq
import os
import re

CONFIG = {
    'CHUNK_SIZE': 1000, 'CHUNK_OVERLAP': 100, 'MAX_TOKENS': 4096,
    'MODEL_NAME': "gpt-4o-mini", 'TEMPERATURE': 0.4, 'TOP_K': 3,
}

QA_PROMPT_TEMPLATE = (
    "Context: {context}\n\nQuestion: {question}\n\n"
    "Answer the question concisely based on the given context. "
    "If the context doesn't contain relevant information, say "
    "\"I don't have enough information to answer that question.\"\n\n"
    "If the question is about images or tables, refer to them specifically in your answer."
)

# find_tables() runs a layout model on every page, which is by far the slowest step
# of loading a PDF. Tables are only counted for questions that look like they need it.
_ELEMENT_QUESTION = re.compile(r"\b(tables?|tabular|images?|pictures?|figures?|photos?|charts?|graphs?|diagrams?)\b", re.IGNORECASE)

_LLM = None
_PDF_CACHE = {}


def initialize_llm():
    """Initialize and cache the OpenAI language model with environment API key."""
    global _LLM
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI
    load_dotenv()
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("Please set OPENAI_API_KEY in your .env file")
    _LLM = ChatOpenAI(
        api_key=api_key, model_name=CONFIG['MODEL_NAME'],
        temperature=CONFIG['TEMPERATURE'], max_tokens=CONFIG['MAX_TOKENS'],
    )
    return _LLM


def split_text(text: str, chunk_size: int = CONFIG['CHUNK_SIZE'], chunk_overlap: int = CONFIG['CHUNK_OVERLAP']) -> list[str]:
    """Split text into overlapping chunks with guaranteed termination and length bounds."""
    if chunk_size <= 0 or not (0 <= chunk_overlap < chunk_size):
        raise ValueError(f"Expected chunk_size > 0 and 0 <= chunk_overlap < chunk_size, got ({chunk_size}, {chunk_overlap})")
    if not text:
        return []
    step = chunk_size - chunk_overlap
    return [text[i:i + chunk_size] for i in range(0, max(1, len(text) - chunk_overlap), step)]


def deduplicate_chunks(chunks: list[str]) -> list[str]:
    """Remove empty and duplicate chunks while preserving first-occurrence order."""
    return list(dict.fromkeys(c for c in chunks if c))


def select_top_k(scored_items, k: int):
    """Return up to k highest-scoring (item, score) pairs in O(N log k) time."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    return heapq.nlargest(min(k, len(scored_items)), scored_items, key=lambda pair: pair[1]) if k and scored_items else []


def assemble_context_and_log(query: str, expanded_query: str, relevant_docs, num_images: int, num_tables: int | None) -> tuple[str, str]:
    """Build LLM context and processing log in linear time."""
    context_parts = []
    log_parts = [f"Query Expansion:\nOriginal: {query}\nExpanded: {expanded_query}\n\nRelevant Chunks:\n"]
    for i, (doc, score) in enumerate(relevant_docs, 1):
        content = doc.page_content if hasattr(doc, "page_content") else str(doc)
        context_parts.append(f"{content}\n\n")
        log_parts.append(f"Chunk {i} (Score: {score:.4f}):\n{content[:200]}...\n\n")
    context_parts.append(f"Images found: {num_images}\n")
    if num_tables is not None:
        context_parts.append(f"Tables found: {num_tables}\n")
    return "".join(context_parts), "".join(log_parts)


def _table_labels(page_num: int, page) -> list[str]:
    return [f"Page {page_num}, Table {n}" for n in range(1, len(page.find_tables().tables) + 1)]


def asks_about_elements(query: str) -> bool:
    """True when the question mentions tables, images or similar, so the table count is worth computing."""
    return bool(_ELEMENT_QUESTION.search(query))


def extract_pdf_content(pdf_file, include_elements: bool = True, include_tables: bool = False):
    """Extract deduplicated text chunks, plus labels for unique images and (if asked) tables, in one PyMuPDF pass.

    Images are only listed, never decoded. The returned tables are None unless include_tables is set.
    """
    import pymupdf as fitz
    pages_text, images, seen_xrefs = [], [], set()
    tables = [] if include_tables else None
    with fitz.open(pdf_file) as doc:
        for page_num, page in enumerate(doc, 1):
            if extracted := page.get_text():
                pages_text.append(extracted)
            if not include_elements:
                continue
            for img_idx, img in enumerate(page.get_images(full=True), 1):
                if (xref := img[0]) not in seen_xrefs:
                    seen_xrefs.add(xref)
                    images.append(f"Page {page_num}, Image {img_idx}")
            if include_tables:
                tables.extend(_table_labels(page_num, page))
    return deduplicate_chunks(split_text("\n".join(pages_text))), images, tables


def count_pdf_tables(pdf_file) -> list[str]:
    """List a label for every table PyMuPDF finds in the PDF (slow: runs table detection on every page)."""
    import pymupdf as fitz
    labels = []
    with fitz.open(pdf_file) as doc:
        for page_num, page in enumerate(doc, 1):
            labels.extend(_table_labels(page_num, page))
    return labels


def extract_pdf_text(pdf_file) -> list[str]:
    """Extract text from PDF and split into deduplicated chunks."""
    return extract_pdf_content(pdf_file, include_elements=False)[0]


def extract_pdf_elements(pdf_file):
    """List the images and tables in a PDF."""
    return extract_pdf_content(pdf_file, include_elements=True, include_tables=True)[1:]


def create_vector_store(texts: list[str]):
    """Create a FAISS vector store from non-empty text chunks."""
    if not texts:
        return None
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings
    return FAISS.from_texts(texts, OpenAIEmbeddings())


def expand_user_query(query: str, llm=None) -> str:
    """Generate related terms to expand the original query."""
    model = llm or _LLM or initialize_llm()
    prompt = f"Given the query, generate 3-5 related terms or phrases.\nSeparate terms with commas.\n\nQuery: {query}\n\nRelated terms:"
    resp = model.invoke(prompt)
    raw = getattr(resp, "content", resp)
    return f"{query} {' '.join(terms)}" if (terms := [t.strip() for t in str(raw).split(',') if t.strip()]) else query


def run_rag_pipeline(query: str, qa_chain, vectorstore, images, tables, llm=None, k: int = CONFIG['TOP_K']):
    """Execute the RAG pipeline using the expanded query and assembled context."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    expanded_query = expand_user_query(query, llm=llm)
    relevant_docs = vectorstore.similarity_search_with_score(expanded_query, k=k) if (vectorstore is not None and k > 0) else []
    context, log = assemble_context_and_log(query, expanded_query, relevant_docs, len(images), None if tables is None else len(tables))
    if qa_chain is not None:
        resp = qa_chain.invoke({"query": query, "context": context})
        return (resp['result'] if isinstance(resp, dict) else getattr(resp, "content", str(resp))), log
    resp = (llm or _LLM or initialize_llm()).invoke(QA_PROMPT_TEMPLATE.format(context=context, question=query))
    return getattr(resp, "content", str(resp)), log


def process_pdf_query(pdf_file: str, query: str, llm=None):
    """Process PDF (with stat-keyed caching) and answer user query."""
    st = os.stat(pdf_file)
    key = (os.path.abspath(pdf_file), st.st_mtime_ns, st.st_size)
    if key not in _PDF_CACHE:
        texts, images, tables = extract_pdf_content(pdf_file)
        _PDF_CACHE[key] = (texts, images, tables, create_vector_store(texts))
    texts, images, tables, vectorstore = _PDF_CACHE[key]
    if tables is None and asks_about_elements(query):
        tables = count_pdf_tables(pdf_file)
        _PDF_CACHE[key] = (texts, images, tables, vectorstore)
    result, log = run_rag_pipeline(query, None, vectorstore, images, tables, llm=llm)
    return result, len(texts), len(images), None if tables is None else len(tables), log


def gradio_interface(pdf_file, query):
    """Gradio interface for PDF question answering."""
    if not pdf_file or not query:
        return "Please upload a PDF and enter a question.", ""
    result, n_chunks, n_images, n_tables, chunks_log = process_pdf_query(getattr(pdf_file, "name", pdf_file), query)
    tables_line = "not counted (ask about tables or images to count them)" if n_tables is None else n_tables
    return result, f"PDF processed successfully.\nText chunks: {n_chunks}\nImages extracted: {n_images}\nTables extracted: {tables_line}\n\n{chunks_log}"


def main():
    """Launch the Gradio interface for PDF question answering."""
    import gradio as gr
    gr.Interface(
        fn=gradio_interface,
        inputs=[gr.File(label="Upload PDF", type="filepath"), gr.Textbox(label="Enter your question about the PDF", placeholder="Ask something...")],
        outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Processing Log")],
        title="PDF Question Answering System",
        description="Upload a PDF and ask questions about its content, including text, images, and tables.",
    ).launch()


if __name__ == "__main__":
    main()
