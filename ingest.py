import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
load_dotenv()

def ingest_pdf():
    print("Loading PDF...")
    loader = PyPDFLoader("Ebook-Agentic-AI.pdf")
    documents = loader.load()

    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=300
    )
    docs = text_splitter.split_documents(documents)

    print("Initializing Embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Upserting to Pinecone...")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    
    PineconeVectorStore.from_documents(
        docs,
        embeddings,
        index_name=index_name
    )
    print("Ingestion complete! Data is ready in Pinecone.")

if __name__ == "__main__":
    ingest_pdf()