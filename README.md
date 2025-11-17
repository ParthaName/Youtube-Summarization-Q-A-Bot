# YouTube Q&A Bot Agent

An Agentic AI system that ingests YouTube transcripts or Whisper ASR outputs, creates time-aligned embeddings in Chroma, and answers user queries with timestamped citations and deep video links. Features a RAG pipeline with Sentence-Transformer embeddings for multi-video semantic search, auto-summarization, and chapter generation.

## Features

- 🎥 **YouTube Transcript Ingestion**: Automatically fetch and process YouTube video transcripts
- 🎤 **Whisper ASR Support**: Import transcripts from OpenAI Whisper ASR outputs
- 🔍 **Semantic Search**: Multi-video semantic search using Sentence-Transformer embeddings
- 📚 **Chroma Vector Store**: Time-aligned embeddings stored in Chroma for efficient retrieval
- 💬 **RAG Pipeline**: Retrieval-Augmented Generation with Ollama (LLaMA) models
- ⏱️ **Timestamped Citations**: Answers include precise timestamps and deep video links
- 📝 **Auto-Summarization**: Automatically generate video summaries
- 📑 **Chapter Generation**: Create video chapters based on transcript analysis
- 🌐 **Streamlit Interface**: Beautiful, interactive web interface
- 🏠 **Local & Offline**: Runs entirely locally using Ollama for LLM inference

## Requirements

- Python 3.8+
- Ollama installed and running (for LLM inference)
- Internet connection (for YouTube transcript fetching)

## Installation

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Install and start Ollama:
   - Download from: https://ollama.ai/
   - Install Ollama
   - Pull a model (e.g., llama2):
```bash
ollama pull llama2
```

4. Start Ollama server (if not already running):
```bash
ollama serve
```

## Usage

1. Start the Streamlit application:
```bash
streamlit run src/app.py
```

2. Open your browser to the URL shown (typically `http://localhost:8501`)

3. Add videos:
   - **YouTube Videos**: Paste a YouTube URL in the sidebar and click "Add Video Transcript"
   - **Whisper Outputs**: Upload a JSON file with Whisper ASR output

4. Ask questions:
   - Type your question in the main input field
   - Optionally filter by specific videos
   - Click "Search" to get an answer with timestamped citations

5. Generate chapters:
   - Select a video from the dropdown
   - Click "Generate Chapters" to create automatic chapter markers

## Whisper ASR Format

If using Whisper ASR, your JSON file should follow this format:

```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 5.0,
      "text": "Transcript text here"
    },
    {
      "start": 5.0,
      "end": 10.0,
      "text": "More transcript text"
    }
  ]
}
```

## Configuration

Edit `src/config.py` to customize:

- **Embedding Model**: Change `EMBEDDING_MODEL` (default: "all-MiniLM-L6-v2")
- **Ollama Model**: Set `OLLAMA_MODEL` environment variable (default: "llama2")
- **Ollama URL**: Set `OLLAMA_BASE_URL` environment variable (default: "http://localhost:11434")
- **RAG Settings**: Adjust `TOP_K_RESULTS`, `CHUNK_SIZE`, etc.

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration settings
│   ├── transcript_ingestion.py # YouTube/Whisper ingestion
│   ├── vector_store.py         # Chroma vector database
│   ├── rag_pipeline.py         # RAG pipeline with Ollama
│   └── app.py                  # Streamlit interface
├── data/
│   └── transcripts/            # Stored transcript files
├── chroma_db/                  # Chroma vector database
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## How It Works

1. **Ingestion**: YouTube transcripts or Whisper outputs are fetched and processed into time-aligned chunks
2. **Embedding**: Each chunk is embedded using Sentence-Transformers
3. **Storage**: Embeddings and metadata are stored in Chroma with timestamps
4. **Retrieval**: User queries are embedded and matched against stored chunks using cosine similarity
5. **Generation**: Retrieved chunks are used as context for Ollama LLM to generate answers
6. **Citation**: Answers include timestamped citations with deep video links

## Troubleshooting

- **Ollama connection error**: Make sure Ollama is running (`ollama serve`)
- **No transcript found**: Some YouTube videos don't have captions. Try a different video.
- **Slow embedding**: The first time loading the embedding model may take a moment.
- **Out of memory**: Try using a smaller embedding model or reduce chunk size.

## License

MIT License - feel free to use and modify as needed.

## Contributing

Contributions welcome! Please feel free to submit issues or pull requests.
