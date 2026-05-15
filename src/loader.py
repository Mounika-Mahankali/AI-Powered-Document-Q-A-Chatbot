from pathlib import Path
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import TextLoader


def clean_text(text):
    cleaned_text = text.replace("\x00", " ")
    cleaned_text = cleaned_text.replace("\r", "\n")
    cleaned_text = cleaned_text.replace("•", "\n• ")
    cleaned_text = cleaned_text.replace("●", "\n● ")
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
    cleaned_text = re.sub(r" ?\n ?", "\n", cleaned_text)
    return cleaned_text.strip()


def load_document(file_path):
    file_extension = Path(file_path).suffix.lower()

    if file_extension == ".pdf":
        loader = PyMuPDFLoader(file_path)
    elif file_extension == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError("Unsupported file format. Please upload a PDF or TXT file.")

    documents = loader.load()
    file_name = Path(file_path).name

    for page_number, document in enumerate(documents, start=1):
        document.page_content = clean_text(document.page_content)
        document.metadata["file_name"] = file_name
        document.metadata["page_number"] = document.metadata.get("page", page_number - 1) + 1

    return documents
