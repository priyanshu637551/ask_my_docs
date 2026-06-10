# Ask My Docs: Production RAG Application

## Overview

**Ask My Docs** is a Production-Grade Retrieval Augmented Generation (RAG) application that enables users to ask natural language questions about a collection of PDF documents and receive accurate, citation-backed answers.

Unlike basic chatbot implementations, this project uses:

* Hybrid Retrieval (FAISS + BM25)
* Cross-Encoder Reranking
* Google Gemini LLM
* Citation Enforcement
* Interactive Streamlit Interface

The system retrieves relevant information from enterprise documents and grounds responses in actual document content, reducing hallucinations and improving answer reliability.

---

## Why This Project?

Modern enterprises possess thousands of internal documents such as:

* Employee Handbooks
* HR Policies
* Technical Documentation
* Compliance Guidelines
* Standard Operating Procedures

Finding information manually is time-consuming.

This project solves that problem by creating an AI-powered document assistant that:

* Understands user questions
* Retrieves relevant document sections
* Generates contextual answers
* Provides source citations

This architecture closely resembles real-world enterprise AI systems used by organizations today.

---

## Architecture

```text
PDF Documents
      │
      ▼
Document Loader
      │
      ▼
Text Chunking
      │
      ▼
Embeddings Generation
      │
      ▼
FAISS Vector Store
      │
      │
      ├─────────────┐
      │             │
      ▼             ▼
Vector Search    BM25 Search
      │             │
      └──────┬──────┘
             ▼
     Hybrid Retrieval
             ▼
 Cross Encoder Reranking
             ▼
    Top Relevant Chunks
             ▼
       Gemini LLM
             ▼
 Answer with Citations
             ▼
      Streamlit UI
```

---

# Technologies Used

## AI & Machine Learning

* Google Gemini 2.5 Flash
* Sentence Transformers
* Cross Encoder Reranker

## RAG Components

* LangChain
* FAISS
* BM25 (rank-bm25)

## Frontend

* Streamlit

## Data Processing

* PyPDF
* Recursive Character Text Splitter

## Programming Language

* Python 3.11

---

# Project Structure

```text
rag_project/
│
├── data/
│   ├── handbook.pdf
│   └── policy.pdf
│
├── vectorstore/
│   ├── index.faiss
│   └── index.pkl
│
├── chunks.pkl
│
├── ingest.py
├── retriever.py
├── generator.py
├── evaluation.py
├── app.py
│
├── .env
├── requirements.txt
└── README.md
```

---

# File Descriptions

## 1. ingest.py

### Purpose

Responsible for document ingestion and indexing.

### Tasks Performed

* Loads PDF files
* Extracts document content
* Splits documents into chunks
* Generates embeddings
* Creates FAISS vector database
* Stores chunk metadata
* Saves chunks for BM25 retrieval

### Output

```text
vectorstore/
chunks.pkl
```

---

## 2. retriever.py

### Purpose

Handles information retrieval.

### Tasks Performed

#### Vector Retrieval

Uses:

```text
FAISS
```

to perform semantic search.

#### Keyword Retrieval

Uses:

```text
BM25
```

to perform lexical search.

#### Hybrid Retrieval

Combines:

```text
Vector Search
+
Keyword Search
```

for improved retrieval quality.

#### Cross Encoder Reranking

Uses:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

to rerank retrieved chunks and improve relevance.

### Output

Returns the most relevant document chunks.

---

## 3. generator.py

### Purpose

Generates grounded answers using Gemini.

### Tasks Performed

* Receives user query
* Calls retriever
* Builds context from retrieved chunks
* Sends context to Gemini
* Enforces citation-based responses
* Prevents answering outside supplied context

### Output

```text
Answer + Citations
```

Example:

```text
Employees may work from home one day per week with prior approval from their manager. [handbook.pdf, Page 22]
```

---

## 4. evaluation.py

### Purpose

Evaluates RAG system performance.

### Tasks Performed

* Loads evaluation dataset
* Sends benchmark questions
* Compares generated responses
* Measures answer quality
* Calculates overall accuracy

### Future Improvements

* RAGAS Integration
* Faithfulness Score
* Context Precision
* Context Recall
* Answer Relevancy

### Output

```text
Accuracy: 92%
```

---

## 5. app.py

### Purpose

Provides a user-friendly web interface.

### Tasks Performed

* Accepts user questions
* Sends queries to generator
* Displays generated answers
* Shows citations
* Provides interactive experience

### Framework

```text
Streamlit
```

### Output

Browser-based AI Document Assistant.

---

# Retrieval Strategy

This project uses a Hybrid Retrieval Architecture.

## Vector Search

Captures semantic meaning.

Example:

```text
Question:
Remote work rules

Document:
Work From Home Policy
```

The meaning matches even if words differ.

---

## BM25 Search

Captures exact keyword matches.

Example:

```text
Question:
Bereavement Leave

Document:
Bereavement Leave Policy
```

Exact terms are matched efficiently.

---

## Cross Encoder Reranking

Final retrieved documents are reranked using a transformer model.

Benefits:

* Improved retrieval accuracy
* Better answer quality
* Reduced irrelevant context

---

# Key Features

### PDF Question Answering

Ask questions about uploaded documents.

### Hybrid Retrieval

Combines semantic and keyword search.

### Cross Encoder Reranking

Improves retrieval precision.

### Citation Enforcement

Answers include document references.

### Enterprise RAG Architecture

Follows industry-standard design patterns.

### Streamlit Interface

Easy-to-use web application.

---

# Sample Questions

```text
What are the working hours?

What is the work from home policy?

How many holidays are provided?

What is the bereavement leave policy?

What benefits are offered to employees?
```

---

# Future Enhancements

* Multi-PDF Upload via UI
* Conversation Memory
* RAGAS Evaluation Metrics
* CI/CD Pipeline
* Docker Deployment
* PostgreSQL Integration
* ChromaDB Support
* User Authentication
* Multi-User Support

---

# Learning Outcomes

Through this project, the following concepts were implemented:

* Retrieval Augmented Generation (RAG)
* Embeddings
* Vector Databases
* Semantic Search
* Hybrid Search
* Cross Encoder Reranking
* Prompt Engineering
* Citation Grounding
* Streamlit Deployment
* LLM Application Development

---

# Author

**Priyanshu Sharma**




> Built a production-grade Retrieval Augmented Generation (RAG) system using FAISS, BM25 hybrid retrieval, Cross-Encoder reranking, Google Gemini, and Streamlit. Implemented citation-aware document question answering over PDF knowledge bases, improving retrieval relevance and answer grounding for enterprise document search.
