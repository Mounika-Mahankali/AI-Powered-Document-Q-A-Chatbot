# AI-Powered Document Q&A Chatbot

## Setup Instructions

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
```bash
venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Add your API keys in a `.env` file:
```env
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_key
```

## Architecture Overview

This project follows a simple RAG pipeline:

1. The user uploads a PDF or TXT document.
2. The document is loaded and cleaned.
3. The text is split into smaller chunks.
4. Embeddings are created for each chunk.
5. The chunks are stored in a FAISS vector store.
6. When the user asks a question, the app retrieves the most relevant chunks.
7. The retrieved context is sent to the LLM to generate the final answer.

## Tech Choices

- Python
- Streamlit for the user interface
- LangChain for document and RAG workflow
- Hugging Face API for embeddings
- FAISS for vector storage and retrieval
- Groq LLM for answer generation

## How to Run the App Locally

Run the Streamlit app:

```bash
streamlit run app.py
```

Then:
- Upload a PDF or TXT file
- Ask questions based on the document content
