import re


def normalize_question(user_question):
    cleaned_question = user_question.strip().lower()
    cleaned_question = re.sub(r"[^\w\s]+$", "", cleaned_question)
    cleaned_question = re.sub(r"\s+", " ", cleaned_question)
    return cleaned_question or user_question.lower()


def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def keyword_overlap_score(question, document_text):
    question_tokens = tokenize(question)
    document_tokens = tokenize(document_text)

    if not question_tokens:
        return 0

    return len(question_tokens & document_tokens)


def retrieve_documents(vector_store, user_question):
    cleaned_question = normalize_question(user_question)

    candidate_docs = vector_store.similarity_search(
        cleaned_question,
        k=8
    )

    ranked_docs = sorted(
        candidate_docs,
        key=lambda document: keyword_overlap_score(cleaned_question, document.page_content),
        reverse=True
    )

    return ranked_docs[:4]
