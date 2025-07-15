import os
from dotenv import load_dotenv
import gradio as gr
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
import pymupdf as fitz
import pytesseract
from PIL import Image
import io
import pandas as pd

# Load environment variables from .env file
load_dotenv()

# Configuration constants
CONFIG = {
    'CHUNK_SIZE': 1000,
    'CHUNK_OVERLAP': 100,
    'MAX_TOKENS': 4096,
    'MODEL_NAME': "gpt-4o-mini",
    'TEMPERATURE': 0.4
}

def initialize_llm():
    """Initialize the OpenAI language model with environment API key."""
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("Please set OPENAI_API_KEY in your .env file")
    
    return ChatOpenAI(
        api_key=api_key,
        model_name=CONFIG['MODEL_NAME'],
        temperature=CONFIG['TEMPERATURE'],
        max_tokens=CONFIG['MAX_TOKENS']
    )

# Initialize the language model
llm = initialize_llm()

# Define the prompt template for question answering
QA_PROMPT = PromptTemplate(
    template="""Context: {context}

Question: {question}

Answer the question concisely based on the given context. If the context doesn't contain relevant information, say "I don't have enough information to answer that question."

If the question is about images or tables, refer to them specifically in your answer.""",
    input_variables=["context", "question"]
)

def extract_pdf_text(pdf_file):
    """Extract text from PDF and split into manageable chunks."""
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    
    text_splitter = CharacterTextSplitter(
        chunk_size=CONFIG['CHUNK_SIZE'],
        chunk_overlap=CONFIG['CHUNK_OVERLAP']
    )
    return text_splitter.split_text(text)

def extract_pdf_elements(pdf_file):
    """Extract images and tables from PDF."""
    doc = fitz.open(pdf_file)
    images, tables = [], []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # Extract images
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image = Image.open(io.BytesIO(base_image["image"]))
            images.append((f"Page {page_num + 1}, Image {img_index + 1}", image))
        
        # Extract tables
        for table_index, table in enumerate(page.find_tables()):
            df = pd.DataFrame(table.extract())
            tables.append((f"Page {page_num + 1}, Table {table_index + 1}", df))
    
    return images, tables

def create_vector_store(texts):
    """Create a vector store from text chunks using embeddings."""
    embeddings = OpenAIEmbeddings()
    return FAISS.from_texts(texts, embeddings)

def expand_user_query(query: str) -> str:
    """Generate related terms to expand the original query."""
    prompt = PromptTemplate(
        input_variables=["query"],
        template="""Given the query, generate 3-5 related terms or phrases.
        Separate terms with commas.
        
        Query: {query}
        
        Related terms:"""
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    response = chain.run(query)
    expanded_terms = [term.strip() for term in response.split(',')]
    return f"{query} {' '.join(expanded_terms)}"

def run_rag_pipeline(query, qa_chain, vectorstore, images, tables):
    """Execute the Retrieval-Augmented Generation pipeline."""
    expanded_query = expand_user_query(query)
    relevant_docs = vectorstore.similarity_search_with_score(expanded_query, k=3)
    
    context = ""
    log = f"Query Expansion:\nOriginal: {query}\nExpanded: {expanded_query}\n\nRelevant Chunks:\n"
    for i, (doc, score) in enumerate(relevant_docs, 1):
        context += doc.page_content + "\n\n"
        log += f"Chunk {i} (Score: {score:.4f}):\n{doc.page_content[:200]}...\n\n"
    
    context += f"Images found: {len(images)}\nTables found: {len(tables)}\n"
    
    response = qa_chain.invoke({"query": query})
    return response['result'], log

def process_pdf_query(pdf_file, query):
    """Process PDF and answer user query."""
    texts = extract_pdf_text(pdf_file)
    images, tables = extract_pdf_elements(pdf_file)
    vectorstore = create_vector_store(texts)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    
    result, log = run_rag_pipeline(query, qa_chain, vectorstore, images, tables)
    
    return result, len(texts), len(images), len(tables), log

def gradio_interface(pdf_file, query):
    """Gradio interface for PDF question answering."""
    if not pdf_file or not query:
        return "Please upload a PDF and enter a question.", ""
    
    result, num_chunks, num_images, num_tables, chunks_log = process_pdf_query(pdf_file.name, query)
    
    log = f"PDF processed successfully.\n"
    log += f"Text chunks: {num_chunks}\n"
    log += f"Images extracted: {num_images}\n"
    log += f"Tables extracted: {num_tables}\n\n"
    log += chunks_log
    
    return result, log

def main():
    """Launch the Gradio interface for PDF question answering."""
    interface = gr.Interface(
        fn=gradio_interface,
        inputs=[
            gr.File(label="Upload PDF", type="file"),
            gr.Textbox(label="Enter your question about the PDF", placeholder="Ask something...")
        ],
        outputs=[
            gr.Textbox(label="Answer"),
            gr.Textbox(label="Processing Log")
        ],
        title="PDF Question Answering System",
        description="Upload a PDF and ask questions about its content, including text, images, and tables."
    )
    
    interface.launch()

if __name__ == "__main__":
    main()