import os
import pickle

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

import google.generativeai as genai

# Load Environment

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

# Embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# FAISS

db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

# Chunks

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# BM25

tokenized_chunks = [
    chunk.page_content.split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)


# Cross Encoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Hybrid Search

def retrieve(query, k=5):

    vector_results = db.similarity_search(
        query,
        k=10
    )

    bm25_results = bm25.get_top_n(
        query.split(),
        chunks,
        n=10
    )

    seen = set()
    combined = []

    for doc in vector_results + bm25_results:

        text = doc.page_content

        if text not in seen:
            seen.add(text)
            combined.append(doc)

    pairs = [
        [query, doc.page_content]
        for doc in combined
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(combined, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        doc
        for doc, score in ranked[:k]
    ]

# Answer Generation

def ask_docs(question):

    docs = retrieve(question)

    context = ""

    for i, doc in enumerate(docs, start=1):

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        context += f"""

SOURCE: {source}
PAGE: {page}

{doc.page_content}

"""

    prompt = f"""
You are a document assistant.

Answer ONLY from the supplied context.

If answer is unavailable,
say:
"I could not find the answer in the documents."

Include citations using:

[Source, Page]

CONTEXT:

{context}

QUESTION:

{question}
"""

    response = model.generate_content(
        prompt
    )

    return response.text


# Chat Loop
if __name__ == "__main__":

    while True:

        question = input("\nAsk Question: ")

        if question.lower() == "exit":
            break

        answer = ask_docs(question)

        print("\nAnswer:\n")
        print(answer)