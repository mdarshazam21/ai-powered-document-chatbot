from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_core.messages import HumanMessage, SystemMessage

from config import (
    CHAT_MODEL,
    CHROMA_DIR,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    RETRIEVAL_K,
)


def get_retriever():
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )

    vector_store = Chroma(
        collection_name="document_chatbot",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVAL_K,
            "fetch_k": 12,
            "lambda_mult": 0.7,
        },
    )

    return retriever


def format_context(documents: list) -> str:
    context_parts = []

    for index, document in enumerate(documents, start=1):
        source_file = document.metadata.get("source_file", "Unknown file")
        page_number = document.metadata.get("page", 0) + 1

        context_parts.append(
            f"[Source {index}: {source_file}, page {page_number}]\n"
            f"{document.page_content}"
        )

    return "\n\n---\n\n".join(context_parts)


def answer_question(question: str, retriever) -> tuple[str, list]:
    retrieved_documents = retriever.invoke(question)

    if not retrieved_documents:
        return (
            "I could not find relevant information in the uploaded documents.",
            [],
        )

    context = format_context(retrieved_documents)

    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=1.0,
    )

    system_message = SystemMessage(
        content=(
            "You are a document question-answering assistant. "
            "Answer using only the provided document context. "
            "If the context does not contain the answer, say: "
            "'I could not find that information in the uploaded documents.' "
            "Do not use outside knowledge or make up facts. "
            "Include source labels such as [Source 1] when supporting your answer."
        )
    )

    user_message = HumanMessage(
        content=f"Document context:\n\n{context}\n\nQuestion: {question}"
    )

    response = llm.invoke([system_message, user_message])

    return response.text, retrieved_documents


def main() -> None:
    load_dotenv()

    retriever = get_retriever()

    print("Document Chatbot is ready.")
    print("Type 'exit' to close the chatbot.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            answer, sources = answer_question(question, retriever)

            print(f"\nAssistant: {answer}")
            print("\nRetrieved sources:")

            displayed_sources = set()

            for source in sources:
                source_file = source.metadata.get("source_file", "Unknown file")
                page_number = source.metadata.get("page", 0) + 1
                source_label = f"{source_file} — page {page_number}"

                if source_label not in displayed_sources:
                    print(f"- {source_label}")
                    displayed_sources.add(source_label)

        except Exception as error:
            print(f"\nAn error occurred: {error}")


if __name__ == "__main__":
    main()
