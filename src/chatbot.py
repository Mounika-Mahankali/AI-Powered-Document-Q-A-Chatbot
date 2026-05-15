import os
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")


llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="meta-llama/llama-4-scout-17b-16e-instruct",
    temperature=0
)


def format_context(retrieved_docs):
    context_blocks = []

    for document in retrieved_docs:
        file_name = document.metadata.get("file_name", "uploaded document")
        page_number = document.metadata.get("page_number", "N/A")
        chunk_id = document.metadata.get("chunk_id", "N/A")

        context_blocks.append(
            f"[Source: {file_name} | Page: {page_number} | Chunk: {chunk_id}]\n{document.page_content}"
        )

    return "\n\n".join(context_blocks)


def generate_answer(retrieved_docs, user_question):
    if not retrieved_docs:
        return "I could not find the exact answer in the document."

    cleaned_question = user_question.strip()
    cleaned_question = re.sub(r"[^\w\s]+$", "", cleaned_question)
    cleaned_question = re.sub(r"\s+", " ", cleaned_question)

    context = format_context(retrieved_docs)

    prompt = f"""
You are a careful document question-answering assistant.

Answer only from the provided context.

Write a complete answer when the context contains the answer.

If the answer is spread across multiple context blocks, combine them clearly.

Do not add facts that are not supported by the context.

If the answer is already written clearly in the context, use the same wording instead of rewriting it too much.

Use the page number only from the source metadata provided in each context block.

Do not treat numbers inside the document text as page numbers. They may be section numbers, serial numbers, or table-of-contents entries.

Always end with a short source line such as:
Source: file_name, page X

If multiple pages are used, mention all of them in one source line.

Context:
{context}

Question:
{cleaned_question}

If the answer is not available in the context, say exactly:
I could not find the exact answer in the document.
"""

    response = llm.invoke(prompt)

    return response.content
