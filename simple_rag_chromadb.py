"""
Simple RAG Pipeline using ChromaDB, LangChain and sentence-transformers
Note: This requires Python 3.9-3.12 due to ChromaDB compatibility issues with 3.14
"""
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Sample document
sample_text = """
Artificial Intelligence (AI) is transforming the world. Machine learning is a subset of AI 
that enables systems to learn from data. Deep learning uses neural networks with multiple layers.
Natural Language Processing (NLP) helps computers understand human language. 
Computer vision allows machines to interpret visual information from the world.
Reinforcement learning trains agents through rewards and penalties.
"""

def create_rag_pipeline():
    """Create and initialize the RAG pipeline"""
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        length_function=len,
    )
    chunks = text_splitter.split_text(sample_text)
    print(f"Created {len(chunks)} chunks")
    
    # Initialize embeddings with sentence-transformers
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create ChromaDB vector store
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print("Vector store created successfully")
    return vectorstore

def query_rag(vectorstore, query, k=2):
    """Query the RAG system"""
    results = vectorstore.similarity_search(query, k=k)
    
    print(f"\nQuery: {query}")
    print(f"\nTop {k} relevant chunks:")
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. {doc.page_content}")
    
    return results

if __name__ == "__main__":
    # Create the pipeline
    print("Building RAG pipeline with ChromaDB...")
    vectorstore = create_rag_pipeline()
    
    # Example queries
    queries = [
        "What is machine learning?",
        "Tell me about neural networks",
        "How does NLP work?"
    ]
    
    for query in queries:
        query_rag(vectorstore, query)
        print("-" * 50)
