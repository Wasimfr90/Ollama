# app_excel.py
import streamlit as st
import pandas as pd
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

import os
import tempfile

st.set_page_config(page_title="Excel File Q&A", layout="wide")

# Sidebar - Upload Excel File
st.sidebar.header("📂 Upload Excel File")
uploaded_file = st.sidebar.file_uploader("Choose an Excel file", type=["xlsx", "xls"])

@st.cache_resource
def build_vector_db_from_excel(file_path):
    # Load Excel into DataFrame
    df = pd.read_excel(file_path)

    # Convert rows to text
    text_data = []
    for idx, row in df.iterrows():
        row_text = " | ".join([f"{col}: {val}" for col, val in row.items()])
        text_data.append(row_text)

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents(text_data)

    # Create embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_db = Chroma.from_documents(docs, embeddings, persist_directory="./excel_chroma_db")
    vector_db.persist()
    return vector_db

if uploaded_file:
    # Save to temp file for Pandas
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.success("✅ Excel file loaded successfully!")

    with st.spinner("Building vector database... (first run only)"):
        vector_db = build_vector_db_from_excel(tmp_path)

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    llm = ChatOllama(model="llama3.2", temperature=0, num_predict=256)

    qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever)

    # Query input
    st.subheader("🔍 Ask a question about your Excel data")
    query = st.text_input("Enter your query")

    if query:
        with st.spinner("Thinking..."):
            response = qa_chain.run(query)
        st.write("**Answer:**", response)
else:
    st.warning("Please upload an Excel file to start.")
