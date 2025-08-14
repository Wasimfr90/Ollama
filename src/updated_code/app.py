# app.py
import os
import logging
import streamlit as st
import time
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma

from vectorstore import create_vector_db, DOC_PATH, PERSIST_DIRECTORY, VECTOR_STORE_NAME

logging.basicConfig(level=logging.INFO)

MODEL_NAME = "llama3.2"
EMBEDDING_MODEL = "nomic-embed-text"
LAST_MOD_FILE = "last_pdf_mod.txt"  # stores last modified time of PDF

def get_last_modified(path):
    """Return last modified timestamp of a file."""
    return os.path.getmtime(path) if os.path.exists(path) else None

def pdf_changed():
    """Check if PDF file has changed since last run."""
    current_mod_time = get_last_modified(DOC_PATH)
    if not current_mod_time:
        return False

    if os.path.exists(LAST_MOD_FILE):
        with open(LAST_MOD_FILE, "r") as f:
            last_time = float(f.read().strip())
        if last_time == current_mod_time:
            return False

    # Update stored timestamp
    with open(LAST_MOD_FILE, "w") as f:
        f.write(str(current_mod_time))
    return True

@st.cache_resource
def load_vector_db():
    """Load or rebuild vector DB if needed."""
    if pdf_changed() or not os.path.exists(PERSIST_DIRECTORY):
        logging.info("PDF changed or vector DB missing. Rebuilding...")
        create_vector_db()

    embedding = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_db = Chroma(
        embedding_function=embedding,
        collection_name=VECTOR_STORE_NAME,
        persist_directory=PERSIST_DIRECTORY
    )
    return vector_db

def create_retriever(vector_db, llm):
    QUERY_PROMPT = PromptTemplate(
        input_variables=["question"],
        template="""Generate 5 alternative phrasings for the question:
        {question}
        """
    )
    return MultiQueryRetriever.from_llm(vector_db.as_retriever(), llm, prompt=QUERY_PROMPT)

def create_chain(retriever, llm):
    template = """Answer the question based ONLY on the following context:
    {context}
    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

def main():
    st.title("📄 Document Assistant")
    user_input = st.text_input("Enter your question:")

    if user_input:
        with st.spinner("Fetching answer..."):
            llm = ChatOllama(model=MODEL_NAME)
            vector_db = load_vector_db()

            retriever = create_retriever(vector_db, llm)
            chain = create_chain(retriever, llm)
            response = chain.invoke(input=user_input)

            st.markdown("**Assistant:**")
            st.write(response)
    else:
        st.info("Please enter a question to get started.")

if __name__ == "__main__":
    main()
