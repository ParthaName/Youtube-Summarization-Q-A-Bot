"""RAG pipeline for query answering with timestamped citations."""
import requests
from typing import List, Dict, Optional
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, TOP_K_RESULTS
from src.vector_store import VectorStore


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline for YouTube Q&A."""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.ollama_base_url = OLLAMA_BASE_URL
        self.ollama_model = OLLAMA_MODEL
    
    def _call_ollama(self, prompt: str, system_prompt: str = None) -> str:
        """
        Call Ollama API for LLM inference.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            
        Returns:
            Generated response text
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/chat",
                json={
                    "model": self.ollama_model,
                    "messages": messages,
                    "stream": False
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "")
        except Exception as e:
            print(f"Error calling Ollama: {e}")
            return f"Error: Could not generate response. Make sure Ollama is running at {self.ollama_base_url}"
    
    def answer_query(self, query: str, video_ids: List[str] = None, 
                    include_summary: bool = True) -> Dict:
        """
        Answer a query using RAG with timestamped citations.
        
        Args:
            query: User query
            video_ids: Optional list of video IDs to search in
            include_summary: Whether to include video summary
            
        Returns:
            Dictionary with answer, citations, and metadata
        """
        # 1. Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(
            query=query,
            n_results=TOP_K_RESULTS,
            video_ids=video_ids
        )
        
        if not retrieved_chunks:
            return {
                'answer': "I couldn't find any relevant information in the transcripts.",
                'citations': [],
                'videos': []
            }
        
        # 2. Build context from retrieved chunks
        context_parts = []
        citations = []
        videos_seen = set()
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            context_parts.append(
                f"[{i}] {chunk['text']} (Time: {chunk['timestamp']})"
            )
            citations.append({
                'text': chunk['text'],
                'video_id': chunk['video_id'],
                'video_title': chunk['video_title'],
                'timestamp': chunk['timestamp'],
                'start_time': chunk['start_time'],
                'end_time': chunk['end_time'],
                'youtube_link': f"https://youtube.com/watch?v={chunk['video_id']}&t={int(chunk['start_time'])}s"
            })
            videos_seen.add((chunk['video_id'], chunk['video_title']))
        
        context = "\n\n".join(context_parts)
        
        # 3. Build prompt for LLM
        system_prompt = """You are a helpful assistant that answers questions based on YouTube video transcripts.
Always cite the specific timestamp when referencing information from the transcripts.
Be concise and accurate. If you're not sure about something, say so."""
        
        user_prompt = f"""Based on the following context from YouTube video transcripts, please answer the question.
Provide specific timestamp references when mentioning information from the videos.

Context:
{context}

Question: {query}

Answer:"""
        
        # 4. Generate answer using Ollama
        answer = self._call_ollama(user_prompt, system_prompt)
        
        # 5. Generate summary if requested
        summary = None
        if include_summary and retrieved_chunks:
            summary = self._generate_video_summary(list(videos_seen))
        
        return {
            'answer': answer,
            'citations': citations,
            'videos': [{'video_id': vid, 'video_title': title} for vid, title in videos_seen],
            'summary': summary,
            'query': query
        }
    
    def _generate_video_summary(self, videos: List[tuple]) -> Dict[str, str]:
        """Generate summaries for videos."""
        summaries = {}
        
        for video_id, video_title in videos:
            # Get all chunks for this video
            chunks = self.vector_store.search(
                query="summary overview main topics",
                n_results=20,
                video_ids=[video_id]
            )
            
            if chunks:
                # Combine chunks for summary
                combined_text = " ".join([c['text'] for c in chunks[:10]])
                
                prompt = f"""Please provide a brief summary (2-3 sentences) of this YouTube video transcript:

{combined_text[:1000]}

Summary:"""
                
                summary = self._call_ollama(prompt)
                summaries[video_id] = {
                    'title': video_title,
                    'summary': summary
                }
        
        return summaries
    
    def generate_chapters(self, video_id: str, max_chapters: int = 10) -> List[Dict]:
        """
        Generate chapters for a video based on transcript.
        
        Args:
            video_id: Video ID to generate chapters for
            max_chapters: Maximum number of chapters
            
        Returns:
            List of chapters with timestamps
        """
        # Get diverse chunks from the video
        queries = [
            "introduction beginning start",
            "main topic discussion",
            "examples demonstrations",
            "conclusion summary end"
        ]
        
        all_chunks = []
        for query in queries:
            chunks = self.vector_store.search(
                query=query,
                n_results=5,
                video_ids=[video_id]
            )
            all_chunks.extend(chunks)
        
        # Sort by start_time
        all_chunks.sort(key=lambda x: x['start_time'])
        
        # Generate chapter titles
        chapters = []
        for i, chunk in enumerate(all_chunks[:max_chapters]):
            prompt = f"""Based on this video transcript segment, suggest a short chapter title (3-5 words):

{chunk['text']}

Chapter title:"""
            
            title = self._call_ollama(prompt)
            title = title.strip().strip('"').strip("'")
            
            chapters.append({
                'title': title,
                'timestamp': chunk['timestamp'],
                'start_time': chunk['start_time'],
                'youtube_link': f"https://youtube.com/watch?v={video_id}&t={int(chunk['start_time'])}s"
            })
        
        return chapters

