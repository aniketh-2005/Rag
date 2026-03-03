"""
Streamlit RAG Chat Application with Document Upload
"""
import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import os
from groq import Groq
import PyPDF2
import docx
import io
import pandas as pd

def split_text(text: str, chunk_size: int = 30, chunk_overlap: int = 5) -> List[str]:
    """Simple text splitter"""
    words = text.split()
    chunks = []
    
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunks.append(' '.join(chunk_words))
        i += chunk_size - chunk_overlap
    
    return chunks

def extract_text_from_pdf(file):
    """Extract text from PDF file"""
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file):
    """Extract text from DOCX file"""
    doc = docx.Document(file)
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

def extract_text_from_txt(file):
    """Extract text from TXT file"""
    return file.read().decode('utf-8')

def extract_text_from_csv(file):
    """Extract text from CSV file"""
    try:
        df = pd.read_csv(file)
        # Convert DataFrame to text format
        text = ""
        
        # Add column headers
        text += "Columns: " + ", ".join(df.columns.tolist()) + "\n\n"
        
        # Add each row as text
        for idx, row in df.iterrows():
            row_text = " | ".join([f"{col}: {row[col]}" for col in df.columns])
            text += f"Row {idx + 1}: {row_text}\n"
        
        return text
    except Exception as e:
        st.error(f"Error reading CSV: {str(e)}")
        return None

def extract_text_from_file(uploaded_file):
    """Extract text from uploaded file based on type"""
    file_type = uploaded_file.name.split('.')[-1].lower()
    
    try:
        if file_type == 'pdf':
            return extract_text_from_pdf(uploaded_file)
        elif file_type == 'docx':
            return extract_text_from_docx(uploaded_file)
        elif file_type == 'txt':
            return extract_text_from_txt(uploaded_file)
        elif file_type == 'csv':
            return extract_text_from_csv(uploaded_file)
        else:
            return None
    except Exception as e:
        st.error(f"Error extracting text: {str(e)}")
        return None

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
    
    def similarity_search(self, query: str, k: int = 2) -> List[str]:
        """Find k most similar texts to query"""
        if self.embeddings is None or len(self.texts) == 0:
            return []
            
        query_embedding = self.model.encode([query])[0]
        
        # Compute cosine similarity
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top k indices
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        
        return [self.texts[i] for i in top_k_indices]

@st.cache_resource
def get_embedding_model():
    """Get embedding model (cached)"""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def create_vectorstore(text, chunk_size=200, chunk_overlap=50):
    """Create vector store from text"""
    if not text or text.strip() == "":
        return None
    
    chunks = split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return None
        
    vectorstore = SimpleVectorStore()
    vectorstore.add_texts(chunks)
    return vectorstore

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
    
    return chat_completion.choices[0].message.content, relevant_chunks

# Streamlit UI
st.set_page_config(page_title="RAG Chat", page_icon="🤖", layout="wide")

st.title("🤖 RAG Chat with Groq")
st.markdown("Ask questions about AI concepts from the knowledge base!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Get your API key from https://console.groq.com/keys"
    )
    
    st.markdown("---")
    st.markdown("### � Upload Document")
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['txt', 'pdf', 'docx', 'csv'],
        help="Upload a TXT, PDF, DOCX, or CSV file"
    )
    
    # Text input option
    st.markdown("**Or paste text directly:**")
    manual_text = st.text_area("Paste your text here", height=150)
    
    if st.button("📝 Process Document"):
        if uploaded_file:
            with st.spinner("Extracting text from file..."):
                extracted_text = extract_text_from_file(uploaded_file)
                if extracted_text:
                    st.session_state.document_text = extracted_text
                    st.session_state.vectorstore = None  # Reset vectorstore
                    st.success(f"✅ Extracted {len(extracted_text)} characters")
                else:
                    st.error("Failed to extract text from file")
        elif manual_text:
            st.session_state.document_text = manual_text
            st.session_state.vectorstore = None  # Reset vectorstore
            st.success("✅ Text loaded successfully")
        else:
            st.warning("Please upload a file or paste text")
    
    st.markdown("---")
    st.markdown("### 🔧 Settings")
    chunk_size = st.slider("Chunk size (words)", 50, 500, 200)
    chunk_overlap = st.slider("Chunk overlap (words)", 10, 100, 50)
    num_chunks = st.slider("Number of chunks to retrieve", 1, 5, 2)
    
    # Show document preview
    if "document_text" in st.session_state and st.session_state.document_text:
        st.markdown("---")
        st.markdown("### 📚 Document Preview")
        preview_text = st.session_state.document_text[:500] + "..." if len(st.session_state.document_text) > 500 else st.session_state.document_text
        st.text_area("Current Document", preview_text, height=150, disabled=True)

# Initialize session state
if "document_text" not in st.session_state:
    st.session_state.document_text = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main chat interface
if not api_key:
    st.warning("⚠️ Please enter your Groq API key in the sidebar")
    st.info("Get your free API key at: https://console.groq.com/keys")
    st.stop()

if not st.session_state.document_text:
    st.info("👈 Please upload a document or paste text in the sidebar to get started")
    st.stop()

# Initialize
try:
    groq_client = Groq(api_key=api_key)
    
    # Create vectorstore if not exists
    if st.session_state.vectorstore is None:
        with st.spinner("🔄 Processing document and creating embeddings..."):
            st.session_state.vectorstore = create_vectorstore(
                st.session_state.document_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            if st.session_state.vectorstore is None:
                st.error("Failed to create vector store from document")
                st.stop()
            st.success("✅ Document processed successfully!")
    
    vectorstore = st.session_state.vectorstore
    
except Exception as e:
    st.error(f"Error initializing: {str(e)}")
    st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "chunks" in message:
            with st.expander("📄 Retrieved Context"):
                for i, chunk in enumerate(message["chunks"], 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.text(chunk)

# Chat input
if prompt := st.chat_input("Ask a question about AI..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, chunks = chat_with_rag(vectorstore, prompt, groq_client, k=num_chunks)
                st.markdown(answer)
                
                with st.expander("📄 Retrieved Context"):
                    for i, chunk in enumerate(chunks, 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.text(chunk)
                
                # Add to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "chunks": chunks
                })
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Sidebar buttons
st.sidebar.markdown("---")
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
with col2:
    if st.button("🔄 Reset All"):
        st.session_state.document_text = None
        st.session_state.vectorstore = None
        st.session_state.messages = []
        st.rerun()
