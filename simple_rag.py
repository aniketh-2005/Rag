"""
Simple RAG Pipeline using sentence-transformers and Groq LLM
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import os
from groq import Groq

# Sample document
sample_text = """
Artificial Intelligence (AI) is transforming the world. Machine learning is a subset of AI 
that enables systems to learn from data. Deep learning uses neural networks with multiple layers.
Natural Language Processing (NLP) helps computers understand human language. 
Computer vision allows machines to interpret visual information from the world.
Reinforcement learning trains agents through rewards and penalties.
"""

def split_text(text: str, chunk_size: int = 100, chunk_overlap: int = 20) -> List[str]:
    """Simple text splitter"""
    words = text.split()
    chunks = []
    
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunks.append(' '.join(chunk_words))
        i += chunk_size - chunk_overlap
    
    return chunks

class SimpleVectorStore:
    """Simple in-memory vector store"""
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.texts = []
        self.embeddings = None
    
    def add_texts(self, texts: List[str]):
        """Add texts and compute embeddings"""
        self.texts = texts
        self.embeddings = self.model.encode(texts)
        print(f"Added {len(texts)} texts to vector store")
    
    def similarity_search(self, query: str, k: int = 2) -> List[str]:
        """Find k most similar texts to query"""
        query_embedding = self.model.encode([query])[0]
        
        # Compute cosine similarity
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top k indices
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        
        return [self.texts[i] for i in top_k_indices]

def create_rag_pipeline():
    """Create and initialize the RAG pipeline"""
    
    # Split text into chunks
    chunks = split_text(sample_text, chunk_size=30, chunk_overlap=5)
    print(f"Created {len(chunks)} chunks")
    
    # Create vector store and add texts
    vectorstore = SimpleVectorStore()
    vectorstore.add_texts(chunks)
    
    return vectorstore

def query_rag(vectorstore, query, k=2):
    """Query the RAG system and return relevant chunks"""
    results = vectorstore.similarity_search(query, k=k)
    
    print(f"\nQuery: {query}")
    print(f"\nTop {k} relevant chunks:")
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc}")
    
    return results

def chat_with_rag(vectorstore, query, groq_client, k=2):
    """Chat with RAG using Groq LLM"""
    # Retrieve relevant chunks
    relevant_chunks = vectorstore.similarity_search(query, k=k)
    context = "\n\n".join(relevant_chunks)
    
    # Create prompt with context
    prompt = f"""Use the following context to answer the question. If the answer is not in the context, say so.

Context:
{context}

Question: {query}

Answer:"""
    
    # Get response from Groq
    chat_completion = groq_client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        max_tokens=500,
    )
    
    return chat_completion.choices[0].message.content

if __name__ == "__main__":
    # Initialize Groq client
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY environment variable not set")
        print("Get your API key from: https://console.groq.com/keys")
        print("Set it with: export GROQ_API_KEY='your-api-key'")
        exit(1)
    
    groq_client = Groq(api_key=api_key)
    
    # Create the pipeline
    print("Building RAG pipeline...")
    vectorstore = create_rag_pipeline()
    print("\n" + "="*60)
    
    # Example queries with LLM
    queries = [
        "What is machine learning?",
        "Tell me about neural networks",
        "How does NLP work?"
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Question: {query}")
        print("="*60)
        
        # Get LLM response with RAG
        answer = chat_with_rag(vectorstore, query, groq_client, k=2)
        
        print(f"\nAnswer:\n{answer}")
        print("="*60)
