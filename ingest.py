import argparse

from dotenv import load_dotenv
import pypdf
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
)


def load_pdf_documents() -> list[Document]:
    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DATA_DIR}. Add at least one PDF to the data folder."
        )

    documents = []

    for pdf_path in pdf_files:
        reader = pypdf.PdfReader(str(pdf_path))

        for page_number, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""

            if page_text.strip():
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source_file": pdf_path.name,
                            "page": page_number,
                        },
                    )
                )

    return documents


def split_documents(documents: list) -> list:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


def create_vector_store(chunks: list) -> Chroma:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="document_chatbot",
        persist_directory=str(CHROMA_DIR),
    )

    return vector_store


def reset_vector_store() -> None:
    if not CHROMA_DIR.exists():
        return

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )

    vector_store = Chroma(
        collection_name="document_chatbot",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    vector_store.delete_collection()

    print("Existing ChromaDB collection deleted.")


def ingest_documents(reset: bool = False) -> tuple[int, int]:
    load_dotenv()

    if reset:
        reset_vector_store()

    documents = load_pdf_documents()

    chunks = split_documents(documents)

    create_vector_store(chunks)

    return len(documents), len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load PDFs, create embeddings, and store them in ChromaDB."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing ChromaDB collection before indexing PDFs.",
    )

    args = parser.parse_args()

    page_count, chunk_count = ingest_documents(reset=args.reset)

    print(f"Loaded {page_count} PDF pages.")
    print(f"Created and stored {chunk_count} text chunks in ChromaDB.")

if __name__ == "__main__":
    main()