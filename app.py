# ==============================
# Production Ready RAG Pipeline
# ==============================

# Requirements:
# pip install langchain faiss-cpu sentence-transformers streamlit pypdf scikit-learn transformers

import os
import faiss
import pickle
import streamlit as st
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from transformers import pipeline

# ==============================
# CONFIG
# ==============================
PDF_PATH = "data/sample.pdf"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"

# ==============================
# LOAD PDF
# ==============================
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    docs = loader.load()
    return docs

# ==============================
# SPLIT TEXT
# ==============================
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)

# ==============================
# BUILD FAISS INDEX
# ==============================
def build_faiss(chunks):
    texts = [c.page_content for c in chunks]
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectors = embeddings.embed_documents(texts)

    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    return index, texts, embeddings

# ==============================
# TF-IDF RETRIEVAL
# ==============================
def tfidf_retrieve(query, texts, top_k=3):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    query_vec = vectorizer.transform([query])

    scores = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_indices = scores.argsort()[-top_k:][::-1]

    return [texts[i] for i in top_indices]

# ==============================
# FAISS RETRIEVAL
# ==============================
def faiss_retrieve(query, index, texts, embeddings, top_k=3):
    q_vec = embeddings.embed_query(query)
    D, I = index.search([q_vec], top_k)
    return [texts[i] for i in I[0]]

# ==============================
# LLM
# ==============================
@st.cache_resource
def load_llm():
    return pipeline("text2text-generation", model=LLM_MODEL)

# ==============================
# PROMPT
# ==============================
def build_prompt(context, question):
    return f"""
You are a helpful assistant. Answer only from the context.

Context:
{context}

Question:
{question}

Answer:
"""

# ==============================
# APP
# ==============================
def main():
    st.title("📄 RAG PDF QA System")

    query = st.text_input("Ask a question:")

    if st.button("Process"):
        docs = load_pdf(PDF_PATH)
        chunks = split_docs(docs)

        index, texts, embeddings = build_faiss(chunks)

        tfidf_results = tfidf_retrieve(query, texts)
        faiss_results = faiss_retrieve(query, index, texts, embeddings)

        context = "\n".join(tfidf_results + faiss_results)

        prompt = build_prompt(context, query)

        llm = load_llm()
        response = llm(prompt, max_length=300)[0]['generated_text']

        st.subheader("Answer")
        st.write(response)

        st.subheader("Retrieved Context")
        st.write(context)

if __name__ == "__main__":
    main()


# ==============================
# README.md
# ==============================

"""
# RAG Pipeline using LangChain + FAISS + TF-IDF + Streamlit

## Features
- PDF ingestion
- Chunking (200–500 tokens)
- Dual retrieval:
  - TF-IDF + Cosine Similarity
  - FAISS vector search
- Open-source LLM (FLAN-T5)
- Streamlit UI

## Project Structure

```
project/
│── app.py
│── data/
│   └── sample.pdf
│── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Tech Stack
- LangChain
- FAISS
- HuggingFace Transformers
- Scikit-learn
- Streamlit

## Improvements (Production)
- Add caching for embeddings
- Store FAISS index to disk
- Add logging & monitoring
- Use better LLM (Mistral / Llama)

## Notes
- Keep chunk size between 200–500 tokens
- Works offline with open-source models

"""
