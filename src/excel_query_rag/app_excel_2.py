# app_excel.py
import streamlit as st
import pandas as pd
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
import tempfile
import os
import hashlib

st.set_page_config(page_title="Excel File Q&A", layout="wide")

# Sidebar - Upload Excel File
st.sidebar.header("📂 Upload Excel File")
uploaded_file = st.sidebar.file_uploader("Choose an Excel file", type=["xlsx", "xls"])

def file_hash(file_path):
    """Generate a hash of the file so we know if it changed."""
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

@st.cache_resource
def build_vector_db_from_excel(file_path, file_id):
    df = pd.read_excel(file_path)

    # Convert rows to text
    text_data = [
        " | ".join([f"{col}: {val}" for col, val in row.items()])
        for _, row in df.iterrows()
    ]

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents(text_data)

    # Create embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    persist_dir = f"./excel_chroma_db/{file_id}"
    os.makedirs(persist_dir, exist_ok=True)
    vector_db = Chroma.from_documents(docs, embeddings, persist_directory=persist_dir)
    vector_db.persist()
    return vector_db

if uploaded_file:
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    file_id = file_hash(tmp_path)

    # Load vector DB (rebuild only if new file)
    vector_db = build_vector_db_from_excel(tmp_path, file_id)

    retriever = vector_db.as_retriever(search_kwargs={"k": 6})
    llm = ChatOllama(
        model="llama3.1:8b",
        temperature=0,  # more focused
        num_predict=300
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={
            "verbose": False,
            "prompt": """
            You are an Excel data expert.
            Answer the user’s query ONLY using the provided Excel data.
            If the answer is not found in the data, say "No relevant data found."
            Always be precise and concise.
            """
        }
    )

    st.subheader("🔍 Ask a question about your Excel data")
    query = st.text_input("Enter your query")

    if query:
        with st.spinner("Thinking..."):
            response = qa_chain.run(query)
        st.write("**Answer:**", response)
else:
    st.warning("Please upload an Excel file to start.")
