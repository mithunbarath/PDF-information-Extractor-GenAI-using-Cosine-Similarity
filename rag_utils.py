import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def load_pdf(file_path):
    """Loads a PDF file and returns a list of documents."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

def split_text(documents, chunk_size=1000, chunk_overlap=200):
    """Splits documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    texts = text_splitter.split_documents(documents)
    return texts

def create_vector_store(texts):
    """Creates a Chroma vector store from text chunks using local embeddings."""
    # using all-MiniLM-L6-v2 which is small and fast
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(texts, embeddings)
    return vector_store

def get_relevant_docs(vector_store, query, k=5):
    """Retrieves relevant documents using cosine similarity."""
    # similarity_search returns the documents most similar to the query
    docs = vector_store.similarity_search(query, k=k)
    return docs
