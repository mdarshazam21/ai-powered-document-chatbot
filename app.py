import shutil
import streamlit as st

from dotenv import load_dotenv

from chatbot import answer_question, get_retriever
from config import DATA_DIR
from ingest import ingest_documents

st.set_page_config(
    page_title="AI Document Chatbot",
    page_icon="📄",
    layout="wide",
)

load_dotenv()


@st.cache_resource
def load_retriever():
    return get_retriever()


def initialize_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def save_uploaded_files(uploaded_files) -> list[str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    saved_filenames = []

    for uploaded_file in uploaded_files:
        destination = DATA_DIR / uploaded_file.name

        with destination.open("wb") as output_file:
            shutil.copyfileobj(uploaded_file, output_file)

        saved_filenames.append(uploaded_file.name)

    return saved_filenames


def main() -> None:
    initialize_session_state()

    st.title("AI-Powered Document Chatbot")
    st.caption(
        "Ask questions about your indexed PDF documents using RAG, "
        "ChromaDB, and Gemini."
    )

    with st.sidebar:
        st.header("About")

        st.write(
            "This chatbot retrieves relevant PDF sections from ChromaDB "
            "before Gemini generates an answer."
        )

        st.divider()
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type="pdf",
            accept_multiple_files=True,
            help="Upload one or more text-based PDFs, then click Index documents.",
        )

        if st.button("Index documents", use_container_width=True):
            if not uploaded_files:
                st.warning("Please select at least one PDF file first.")
            else:
                with st.spinner("Saving files and indexing documents..."):
                    saved_filenames = save_uploaded_files(uploaded_files)

                    page_count, chunk_count = ingest_documents(reset=True)

                    load_retriever.clear()

                    st.session_state.messages = []

                st.success(
                    f"Indexed {len(saved_filenames)} file(s), "
                    f"{page_count} pages, and {chunk_count} chunks."
                )

                st.rerun()

        st.divider()

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    retriever = load_retriever()

    # Display previous chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Get new question
    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and generating an answer..."):
                try:
                    answer, sources = answer_question(
                        question,
                        retriever,
                    )

                    st.markdown(answer)

                    if sources:
                        unique_sources = set()

                        with st.expander("View retrieved sources"):
                            for source in sources:
                                source_file = source.metadata.get(
                                    "source_file",
                                    "Unknown file",
                                )

                                page_number = source.metadata.get("page", 0) + 1

                                source_label = f"{source_file} — page {page_number}"

                                if source_label not in unique_sources:
                                    st.markdown(f"- {source_label}")
                                    unique_sources.add(source_label)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )

                except Exception as error:
                    if "RESOURCE_EXHAUSTED" in str(error):
                        error_message = (
                            "Gemini API quota has been reached. Please wait for the quota to reset"
                            "or enable billing in Google AI Studio, then try again."
                        )
                    else:
                        error_message = f"An error occurred: {error}"

                    st.error(error_message)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                        }
                    )


if __name__ == "__main__":
    main()