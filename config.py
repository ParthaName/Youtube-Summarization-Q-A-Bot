"""Configuration settings for the YouTube Q&A Bot Agent."""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
TRANSCRIPTS_DIR.mkdir(exist_ok=True)

# Chroma settings
CHROMA_COLLECTION_NAME = "youtube_transcripts"

# Embedding model (Sentence-Transformer)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast and efficient for local use

# Ollama settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")  # or "mistral", "codellama", etc.

# RAG settings
CHUNK_SIZE = 500  # Characters per chunk
CHUNK_OVERLAP = 50  # Overlap between chunks
TOP_K_RESULTS = 5  # Number of results to retrieve for RAG

# Streamlit settings
PAGE_TITLE = "YouTube Q&A Bot Agent"
PAGE_ICON = "🎥"

