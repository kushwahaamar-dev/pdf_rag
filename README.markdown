# PDF Question Answering System

A Python application that allows users to upload PDF documents and ask questions about their content, including text, images, and tables, using Retrieval-Augmented Generation (RAG) with OpenAI's language model.

## Features
- Extract text, images, and tables from PDFs
- Generate embeddings for text chunks using OpenAI embeddings
- Query expansion for improved retrieval
- Interactive Gradio interface for easy use
- Detailed processing logs

## Requirements
- Python 3.8+
- Dependencies listed in `requirements.txt`

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/username/pdf-question-answering.git
   cd pdf-question-answering
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up your OpenAI API key:
   - Create a `.env` file in the project root
   - Add: `OPENAI_API_KEY=your-api-key-here`

## Usage
1. Run the application:
   ```bash
   python pdf_qa_system.py
   ```
2. Open the provided Gradio URL in your browser
3. Upload a PDF and ask questions about its content

## Dependencies
- `python-dotenv`: For environment variable management
- `gradio`: For the web interface
- `PyPDF2`: For PDF text extraction
- `langchain`: For text splitting and RAG pipeline
- `langchain-openai`: For OpenAI embeddings and LLM
- `langchain-community`: For FAISS vector store
- `pymupdf`: For advanced PDF processing
- `pytesseract`: For OCR (image text extraction)
- `Pillow`: For image processing
- `pandas`: For table handling

## Configuration
Modify the `CONFIG` dictionary in `pdf_qa_system.py` to adjust:
- `CHUNK_SIZE`: Size of text chunks for processing
- `CHUNK_OVERLAP`: Overlap between text chunks
- `MAX_TOKENS`: Maximum tokens for LLM responses
- `MODEL_NAME`: OpenAI model to use
- `TEMPERATURE`: LLM response creativity

## Contributing
Pull requests are welcome! Please open an issue first to discuss proposed changes.

## Running the checks

```bash
pip install -r requirements-dev.txt
PYTHONPATH=. python -m pytest tests
python verify/invariants.py
```

`verify/invariants.py` uses the Z3 solver to check the core logic.

## License
MIT License