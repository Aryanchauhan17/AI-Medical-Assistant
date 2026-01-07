import os 
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
st.set_page_config(
    page_title="Medical AI Assistant",
    page_icon="🩺",
    layout="wide"
)

DB_FAISS_PATH = "vectorstore/db_faiss"

with st.sidebar:
    st.title("🩺 Medical AI Assistant")
    st.markdown(
        """
        This chatbot answers questions **only from uploaded medical documents**
        using Retrieval-Augmented Generation(RAG).

        This tool is for **educational purpose only**.
        It does **not** provide medical advice.
        """
    )

    if st.button(" 🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

@st.cache_resource
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )        
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db


st.header("💬 Ask a medical Question")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])    

user_prompt = st.chat_input("Type your medical question here.....")

if user_prompt:
    st.chat_message("user").markdown(user_prompt)
    st.session_state.messages.append(
        {"role": "user", "content": user_prompt}
    )

    with st.spinner("Thinking....."):
        try:
            vectorstore = get_vectorstore()
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

            llm = ChatGroq(
                model="llama-3.1-8b-instant",
                temperature=0.5,
                max_tokens=512,
                api_key=os.environ["GROQ_API_KEY"],
            )

            prompt = PromptTemplate.from_template(
                """
Use the context below to answer the question. If the answer is not in the context, say you don't know.

Context:
{context}

Question:
{question}

Answer:
"""
            )

            rag_chain = (
                {"context": retriever, "question":
                     RunnablePassthrough()}
                 | prompt
                 | llm
            )
            result = rag_chain.invoke(user_prompt)
            answer = result.content

            st.chat_message("assistant").markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as e:
            st.error(f"Error: {str(e)}")    