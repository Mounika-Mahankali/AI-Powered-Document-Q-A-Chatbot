from pathlib import Path

import streamlit as st

from src.chatbot import generate_answer
from src.chunker import split_documents
from src.embeddings import load_embedding_model
from src.loader import load_document
from src.retriever import retrieve_documents
from src.vector_store import create_vector_store, load_vector_store, save_vector_store


UPLOAD_DIR = Path("data") / "uploads"


def save_uploaded_files(uploaded_files):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for uploaded_file in uploaded_files:
        file_path = UPLOAD_DIR / uploaded_file.name
        file_path.write_bytes(uploaded_file.getvalue())
        saved_paths.append(str(file_path))

    return saved_paths


def build_vector_store(file_paths, embeddings):
    all_documents = []

    for file_path in file_paths:
        all_documents.extend(load_document(file_path))

    chunks = split_documents(all_documents)
    vector_store = create_vector_store(chunks, embeddings)
    save_vector_store(vector_store)
    return vector_store


st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon=":page_facing_up:",
    layout="wide"
)


st.title("AI-Powered Document Q&A Chatbot")
st.write("Upload one or more PDF or TXT files and ask questions based on their content.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "embeddings" not in st.session_state:
    st.session_state.embeddings = load_embedding_model()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = load_vector_store(st.session_state.embeddings)

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

current_file_names = sorted(file.name for file in uploaded_files) if uploaded_files else []

if uploaded_files and current_file_names != st.session_state.processed_files:
    saved_file_paths = save_uploaded_files(uploaded_files)

    with st.spinner("Processing documents and creating vector store..."):
        st.session_state.vector_store = build_vector_store(
            saved_file_paths,
            st.session_state.embeddings
        )

    st.session_state.processed_files = current_file_names
    st.session_state.chat_history = []
    st.success("Documents processed and saved in the data folder.")

if st.session_state.vector_store is not None:
    user_question = st.text_input("Ask a question about the uploaded documents")

    if user_question:
        with st.spinner("Retrieving relevant context..."):
            retrieved_docs = retrieve_documents(
                st.session_state.vector_store,
                user_question
            )

        with st.spinner("Generating answer..."):
            answer = generate_answer(retrieved_docs, user_question)

        st.session_state.chat_history.append(
            {
                "question": user_question,
                "answer": answer
            }
        )

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Context")

        for index, document in enumerate(retrieved_docs, start=1):
            st.markdown(f"### Chunk {index}")
            st.write(document.page_content[:700] + "...")

            source_file = document.metadata.get("file_name", "Unknown Source")
            page_number = document.metadata.get("page_number", "N/A")

            st.markdown(f"**Source:** {source_file} | **Page:** {page_number}")
            st.divider()

if st.session_state.chat_history:
    st.subheader("Chat History")

    for chat in reversed(st.session_state.chat_history):
        st.markdown("### Question")
        st.write(chat["question"])

        st.markdown("### Answer")
        st.write(chat["answer"])
        st.divider()
