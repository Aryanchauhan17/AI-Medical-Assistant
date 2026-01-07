#AI Medical Assistant (RAG-based)

An AI-powered medical question-answering system built using **Retrieval-Augmented Generation (RAG)**.  
The system answers medical queries by retrieving relevant information from medical PDFs and generating grounded responses using a Large Language Model (LLM).

This project is for educational purposes only and is not a substitute for professional medical advice.

---

##About the RAG Approach

Retrieval-Augmented Generation (RAG) combines document retrieval with language generation to produce accurate and context-aware answers.

Instead of relying only on the LLM’s internal knowledge, this system:
1. Retrieves relevant document chunks using semantic search
2. Injects the retrieved context into a prompt
3. Generates a grounded response using an LLM

This approach significantly reduces hallucinations and improves factual reliability.

## Tech Stack

- Python 3.10
- LangChain
- FAISS
- HuggingFace Embeddings
- Groq LLM (LLaMA 3)
- Streamlit
- Pipenv
## Adding Medical PDF Documents

This repository does not include large medical PDF files to keep the codebase lightweight and repository-friendly.

### Why PDFs are excluded
- Medical PDFs can be very large (hundreds of pages)
- They are regenerable data, not source code
- Best practice is to exclude such data from version control

---

## How to Add PDFs Locally

1. Create a `data` folder in the project root:
   data/
2. Place medical PDF files inside the folder:
   data/
└── medical_book.pdf
3. 3. Build the vector database:
```bash
pipenv run python create_memory_for_llm.py

If PDFs are added, updated, or removed, rebuild the vector database by running:

pipenv run python create_memory_for_llm.py

Local Setup
git clone https://github.com/<your-username>/AI-Medical-Assistant.git
cd AI-Medical-Assistant
pipenv install

Create a .env file:
GROQ_API_KEY=your_groq_api_key_here

pipenv run streamlit run app.py


