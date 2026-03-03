# Simple RAG Pipeline Lab

A "chat with docs" RAG system using sentence-transformers and Groq LLM.

## Python Version Compatibility

⚠️ **Important**: ChromaDB currently has compatibility issues with Python 3.14. 

**Recommended**: Use Python 3.9, 3.10, 3.11, or 3.12

## Setup

### 1. Get Groq API Key

Sign up at [https://console.groq.com](https://console.groq.com) and get your API key.

### 2. Set Environment Variable (Optional)

```bash
export GROQ_API_KEY='your-api-key-here'
```

Or enter it directly in the Streamlit app sidebar.

### 3. Install Dependencies

```bash
pip install sentence-transformers numpy groq streamlit
```

## Run

### Streamlit Web App (Recommended)
```bash
streamlit run app.py
```

### Command Line Version
```bash
export GROQ_API_KEY='your-api-key-here'
python simple_rag.py
```

## Components

- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **LLM**: Groq (llama-3.3-70b-versatile)
- **Vector DB**: In-memory vector store
- **UI**: Streamlit

## Files

- `app.py` - Streamlit web application
- `simple_rag.py` - Command line RAG with Groq LLM
- `simple_rag_chromadb.py` - Full implementation with ChromaDB and LangChain
- `.env.example` - Example environment variables
