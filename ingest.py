from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import os
import pickle

DATA_FOLDER = "data"
VECTOR_DB_PATH = "vectorstore"

all_docs = []

# Load PDFs
for file in os.listdir(DATA_FOLDER):

    if file.endswith(".pdf"):

        pdf_path = os.path.join(DATA_FOLDER, file)

        print(f"Loading {file}")

        loader = PyPDFLoader(pdf_path)

        docs = loader.load()

        # Add source metadata
        for doc in docs:
            doc.metadata["source"] = file

        all_docs.extend(docs)

print(f"Loaded {len(all_docs)} pages")

# Chunk documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(all_docs)

print(f"Created {len(chunks)} chunks")

# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS index
db = FAISS.from_documents(
    chunks,
    embeddings
)

# Save FAISS
db.save_local(VECTOR_DB_PATH)

print("FAISS database saved successfully")

# Save chunks for BM25
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Chunks saved successfully")