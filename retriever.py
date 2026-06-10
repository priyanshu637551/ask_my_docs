from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

print("Loading Cross Encoder...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Cross Encoder Ready")

import pickle

# Load Embedding Model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load FAISS

db = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

# Load Chunks

with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunks")


# Create BM25 Index


tokenized_chunks = [
    chunk.page_content.split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

print("BM25 Ready")

# Hybrid Search Function
def hybrid_search(query, k=5):

    # Vector Search
    vector_results = db.similarity_search(
        query,
        k=10
    )

    # BM25 Search
    bm25_results = bm25.get_top_n(
        query.split(),
        chunks,
        n=10
    )

    # Merge
    seen = set()
    combined = []

    for doc in vector_results + bm25_results:

        text = doc.page_content

        if text not in seen:
            seen.add(text)
            combined.append(doc)

    # Cross Encoder Reranking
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

    top_docs = [
        doc
        for doc, score in ranked[:k]
    ]

    return top_docs

# Interactive Loop

while True:

    query = input("\nAsk Question: ")

    if query.lower() == "exit":
        break

    results = hybrid_search(query)

    print("\nTop Results\n")

    for i, doc in enumerate(results, start=1):

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        print("=" * 60)

        print(f"Result {i}")
        print(f"Source : {source}")
        print(f"Page   : {page}")

        print("-" * 60)

        print(doc.page_content[:700])

        print("\n")