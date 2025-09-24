# Importing required libraries
import streamlit as st          # Streamlit for building the web app
import os                       # OS module for file handling
from PyPDF2 import PdfReader    # To read and extract text from PDF files
from langchain.embeddings import HuggingFaceEmbeddings   # To generate embeddings using a pre-trained model
from langchain.vectorstores import FAISS                # FAISS vector database for storing embeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter  # To split text into smaller chunks
from langchain.chains import RetrievalQA                # To create a retrieval-based QA chain
from langchain.llms import Ollama                       # To use Ollama LLM for answering questions
from langchain.chains.question_answering import load_qa_chain  # To load a question-answering chain


# === Function to extract text from PDF ===
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)     # Open and read the PDF file
    text = ""                        # Initialize an empty string for storing text
    for page in reader.pages:        # Loop through each page of the PDF
        text += page.extract_text()  # Extract text and append it to 'text'
    return text                      # Return the full extracted text


# === Function to create FAISS vector store ===
def create_faiss_vector_store(text, path="faiss_index"):
    # Split text into chunks of 1000 characters with 200-character overlap
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    # Create embeddings using HuggingFace model
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create a FAISS vector store from the chunks
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    
    # Save the vector store locally
    vector_store.save_local(path)


# === Function to load FAISS vector store ===
def load_faiss_vector_store(path="faiss_index"):
    # Load embeddings (same model must be used for consistency)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Load FAISS vector store from saved location
    vector_store = FAISS.load_local(path, embeddings,  
                 allow_dangerous_deserialization=True)  # Allow safe loading
    return vector_store


# === Function to build the QA chain ===
def build_qa_chain(vector_store_path="faiss_index"):
    # Load the FAISS vector store
    vector_store = load_faiss_vector_store(vector_store_path)
    
    # Convert it into a retriever (so it can search chunks)
    retriever = vector_store.as_retriever()
    
    # Load QA chain that combines documents and generates answers
    llm = Ollama(model="llama3.2")    # Initialize LLaMA model using Ollama
    qa_chain = load_qa_chain(llm, chain_type="stuff")  # "stuff" means directly combine docs
    
    # Create RetrievalQA: connects retriever with QA chain
    qa_chain = RetrievalQA(retriever=retriever, combine_documents_chain=qa_chain)
    return qa_chain


# === Streamlit Web App ===
st.title("RAG Chatbot with FAISS and LLaMA")   # App title
st.write("Upload a PDF and ask questions based on its content.")  # Description


# File uploader for PDF
uploaded_file = st.file_uploader("Upload your PDF file", type="pdf")


# If user uploads a file
if uploaded_file is not None:
    pdf_path = f"uploaded/{uploaded_file.name}"   # Path to save uploaded file
    os.makedirs("uploaded", exist_ok=True)        # Create 'uploaded' folder if not exists

    # Save the uploaded file locally
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Extract text from the uploaded PDF
    text = extract_text_from_pdf(pdf_path)

    # Create FAISS index for searching
    st.info("Creating FAISS vector store...")
    create_faiss_vector_store(text)

    # Build QA chain (chatbot logic)
    st.info("Initializing chatbot...")
    qa_chain = build_qa_chain()
    st.success("Chatbot is ready!")


# === Question Answering Interface ===
if 'qa_chain' in locals():   # Check if chatbot is initialized
    question = st.text_input("Ask a question about the uploaded PDF:")  # Input box for user
    if question:  # If user asks a question
        st.info("Querying the document...")
        answer = qa_chain.run(question)   # Get answer from QA chain
        st.success(f"Answer: {answer}")   # Show answer
