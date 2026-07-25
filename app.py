import os
import json
import streamlit as st
from dotenv import load_dotenv
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.messages import HumanMessage

load_dotenv()

class RAGState(TypedDict):
    question: str
    context: List[str]
    answer: str
    confidence_score: int

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

vectorstore = PineconeVectorStore(
    index_name=st.secrets["PINECONE_INDEX_NAME"],
    embedding=embeddings,
    pinecone_api_key=st.secrets["PINECONE_API_KEY"]
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
llm = ChatGroq(
    model_name="llama-3.1-8b-instant", 
    temperature=0,
    api_key=st.secrets["GROQ_API_KEY"]
)

def retrieve_node(state: RAGState):
    """Retrieves relevant documents from Pinecone."""
    question = state["question"]
    docs = retriever.invoke(question)
    context = [doc.page_content for doc in docs]
    return {"context": context}

def generate_node(state: RAGState):
    """Generates the answer and confidence score strictly from context."""
    question = state["question"]
    context = "\n\n".join(state["context"])
    
    prompt = f"""
    You are a highly precise AI assistant. Your task is to extract answers strictly from the provided context.
    CRITICAL RULES:
    1. Answer the question using ONLY the information explicitly written in the Context below.
    2. DO NOT imply, guess, or add outside knowledge. If a detail says "implied," do not include it.
    3. If the Context does not contain the answer, you must output exactly: "I do not have enough information based on the provided document." and set the confidence_score to 0.
    4. Keep the answer concise and directly list the requested items.
    Return your response exactly in the following JSON format:
    {{
        "answer": "your detailed answer here",
        "confidence_score": 95
    }}
    Context:
    {context}
    Question: 
    {question}
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        content = response.content.replace('```json', '').replace('```', '').strip()
        result = json.loads(content)
        answer = result.get("answer", "Error parsing answer.")
        score = result.get("confidence_score", 0)
    except Exception as e:
        answer = response.content
        score = 0
        
    return {"answer": answer, "confidence_score": score}
workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)
app = workflow.compile()

st.set_page_config(page_title="Agentic AI Chatbot", page_icon="🤖")
st.title("🤖 Agentic AI Knowledge Base")
st.markdown("Ask questions strictly based on the *Agentic AI for Executives* eBook.")

query = st.text_input("Enter your question:")

if st.button("Submit") and query:
    with st.spinner("Retrieving context and generating answer..."):
        inputs = {"question": query}
        result = app.invoke(inputs)
        st.subheader("Answer")
        st.markdown(result["answer"])
        st.subheader("Confidence Score")
        st.progress(result["confidence_score"] / 100.0)
        st.write(f"**{result['confidence_score']}%**")
        with st.expander("View Retrieved Context Chunks"):
            for i, chunk in enumerate(result["context"]):
                st.markdown(f"**Chunk {i+1}:**\n {chunk}")
                st.divider()
