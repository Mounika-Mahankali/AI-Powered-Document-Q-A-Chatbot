from pathlib import Path

from langchain_community.vectorstores import FAISS


VECTOR_STORE_DIR = Path("data") / "vector_store"


def create_vector_store(chunks, embeddings):
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    return vector_store


def save_vector_store(vector_store):
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(VECTOR_STORE_DIR))


def load_vector_store(embeddings):
    if not (VECTOR_STORE_DIR / "index.faiss").exists():
        return None

    return FAISS.load_local(
        str(VECTOR_STORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )
