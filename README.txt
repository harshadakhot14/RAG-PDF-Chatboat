RAG Chatbot with FAISS and LLaMA

This project is a Retrieval-Augmented Generation (RAG) Chatbot built with Streamlit.
It allows users to upload PDF documents and ask questions about their content. The app uses FAISS for embedding-based vector search and LLaMA (via Ollama) for answering questions.

Features

Upload PDFs and extract text automatically.

Split text into manageable chunks for efficient search.

Create a FAISS vector store for fast semantic search.

Build a retrieval-based QA system using LLaMA model.

Interactive web interface with Streamlit for asking questions.

Supports multi-page PDFs.

Technologies Used

Python 3.x

Streamlit for web interface

PyPDF2 for PDF text extraction

HuggingFace Embeddings for generating embeddings

FAISS for vector search database

Ollama LLaMA for question answering

LangChain for QA and chain management

Usage

Run the Streamlit app:
streamlit run app.py

Upload a PDF using the file uploader in the interface.

Ask questions about the PDF content and get answers instantly.

Folder Structure

uploaded - Uploaded PDFs are saved here
app.py - Main Streamlit app
faiss_index - FAISS vector store


LangChain for QA and chain management
