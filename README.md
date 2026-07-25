# 🤖 Agentic AI RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built to answer questions strictly based on the "Agentic AI" eBook. This project was developed as a complete Python-native RAG pipeline using LangGraph, Pinecone, and open-source embedding models.

The app features a clean Streamlit UI that provides not just the answer, but also the retrieved context chunks and a confidence score for maximum transparency.

## ⚡ Features
* **Strict Grounding:** The LLM is constrained to answer using only the provided PDF knowledge base.
* **Vector Retrieval:** Utilizes Pinecone for fast and accurate similarity search.
* **Transparent Output:** The UI displays the final answer, the exact context chunks retrieved, and a confidence score.
* **No-Code Free:** Built entirely with Python frameworks—no low-code/vibe-coding platforms used.

## 🏗️ Architecture Flow
The pipeline follows a standard RAG architecture, orchestrated by **LangGraph**:

1. **Ingestion & Chunking:** The PDF is processed and split into manageable text chunks.
2. **Embedding:** `sentence-transformers/all-MiniLM-L6-v2` (via Hugging Face) generates vector embeddings for each chunk.
3. **Storage:** Embeddings are upserted into a **Pinecone** vector index.
4. **Retrieval:** When a user asks a question, the query is embedded, and the top most relevant chunks are fetched from Pinecone.
5. **Generation:** A Groq-hosted LLM (`llama-3.1-8b-instant`) processes the user query along with the retrieved context chunks to generate a grounded answer and a confidence score.

## 🛠️ Tech Stack
* **Language:** Python
* **Orchestration:**  LangGraph
* **Vector Database:** Pinecone
* **Embeddings:** Hugging Face (`all-MiniLM-L6-v2`)
* **LLM:** Groq API (`llama-3.1-8b-instant`)
* **UI:** Streamlit

## 🚀 Setup Instructions

Follow these steps to run the project locally.

### Clone the repository
```bash
git clone [https://github.com/up65akhil/agentic-ai-rag.git](https://github.com/up65akhil/agentic-ai-rag.git)
cd agentic-ai-rag
```

### Set up a virtual environment
```bash
python -m venv venv
source venv/bin/activate  On Windows use: venv\Scripts\activat
```

### Install dependencies
```bash
pip install -r requirements.txt
```
### Configure Environment Variables
Create a .env file in the root directory and add your API keys:
```bash
Code snippet
GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=your_index_name_here
```
### Run the Application
```bash
streamlit run app.py
```

## 🧪 Sample Queries
* Try asking the chatbot these questions to test its grounding and retrieval capabilities:

```bash

What is the core definition of Agentic AI according to the document?
```
```bash
How does Agentic AI differ from traditional generative AI models?
```
```bash
Can you list the main components required to build an autonomous AI agent?
```
```bash

What are the key challenges or risks mentioned regarding the deployment of Agentic AI?
```
```bash

How does the eBook describe the future impact of Agentic AI on enterprise workflows?
```
```bash

Give me an example of a use case for Agentic AI mentioned in the text.
```
