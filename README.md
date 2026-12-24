# 📄 RAG-Based PDF Question Answering System

## Overview
An AI-powered document question-answering system using Retrieval-Augmented Generation (RAG). It combines FAISS vector search and TF-IDF retrieval to extract relevant information from PDF documents and generate context-based answers using FLAN-T5.

## Features
- PDF text extraction and chunking.
- Hybrid retrieval using FAISS and TF-IDF.
- Semantic search using vector embeddings.
- Context-based answer generation.
- Interactive Streamlit interface.

## Tech Stack
- Python
- LangChain
- FAISS
- Hugging Face Transformers
- Sentence Transformers
- Scikit-learn
- Streamlit

## Workflow
PDF → Text Extraction → Chunking → Hybrid Retrieval → Context Generation → LLM → Answer

## Run the Application

Place your PDF at `data/sample.pdf`, install the required dependencies, and run:

```bash
streamlit run app.py
```

## Future Enhancements
- Multiple PDF support.
- Gemini API integration.
- Conversational memory.
- Cloud deployment.

## Author
**Harshada Khavare**

[LinkedIn](https://www.linkedin.com/in/harshada-khavare/)
