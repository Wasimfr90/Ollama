# vectorstore.py
import os
import logging
import ollama
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

logging.basicConfig(level=logging.INFO)

DOC_PATH = r"D:\files\GenAI\BOI-doc.pdf"
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_NAME = "simple-rag"
PERSIST_DIRECTORY = "./chroma_db"

def ingest_pdf(doc_path):
    """Load PDF documents."""
    if not os.path.exists(doc_path):
        logging.error(f"PDF file not found: {doc_path}")
        return None
    loader = UnstructuredPDFLoader(file_path=doc_path)
    data = loader.load()
    logging.info(f"PDF loaded successfully with {len(data)} documents.")
    return data

def split_documents(documents):
    """Split documents into smaller chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
    chunks = splitter.split_documents(documents)
    logging.info(f"Split into {len(chunks)} chunks.")
    return chunks

def create_vector_db(doc_path=DOC_PATH):
    """Create and persist a Chroma vector DB from the PDF."""
    ollama.pull(EMBEDDING_MODEL)
    embedding = OllamaEmbeddings(model=EMBEDDING_MODEL)

    documents = ingest_pdf(doc_path)
    if not documents:
        return

    chunks = split_documents(documents)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        collection_name=VECTOR_STORE_NAME,
        persist_directory=PERSIST_DIRECTORY
    )
    # vector_db.persist()
    logging.info("Vector database created and persisted successfully.")
    return vector_db

if __name__ == "__main__":
    create_vector_db()
