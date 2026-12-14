# AI-Powered Document Chatbot

A Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents and ask natural-language questions about their contents. The application retrieves relevant document chunks from ChromaDB and uses Google Gemini to generate grounded answers with source-page references.

## Features

- Upload and index text-based PDF documents
- Extract PDF text with `pypdf`
- Split documents into overlapping chunks with LangChain
- Generate vector embeddings with Gemini Embedding 2
- Store and search embeddings locally using ChromaDB
- Retrieve diverse, relevant chunks using MMR search
- Generate grounded answers with Gemini 3.8 Flash
- Display source PDF filenames and page numbers
- Provide both a command-line chatbot and a Streamlit web interface
- Protect API keys and local document data with `.gitignore`

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- Gemini Embedding 2
- Gemini 3.8 Flash
- ChromaDB
- pypdf
- python-dotenv

## Setup

1. Install Python 3.14.
2. Create and activate a virtual environment.
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Create a `.env` file containing `GOOGLE_API_KEY=your_key_here`.
5. Add PDFs to `data/` and run `python ingest.py --reset`.
6. Start the app: `python -m streamlit run app.py`