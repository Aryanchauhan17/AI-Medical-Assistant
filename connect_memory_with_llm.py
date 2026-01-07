import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

#groq llm
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5,
    max_tokens=512,
    api_key=GROQ_API_KEY
)

#PROMPT
prompt = PromptTemplate.from_template(
    """
Use the following context to answer the question.
If the answer is not present in the context, say you don't know.

Context:
{context}

Question:
{question}

Answer:
"""
)

#load vector db
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "vectorstore/db_faiss",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 3})

#creating rag chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

#user query 
while True:
    query = input("\nAsk a medical question (or type exit): ")
    if query.lower() == "exit":
        break


    result = rag_chain.invoke(query)
    print("\nANSWER:\n", result.content)