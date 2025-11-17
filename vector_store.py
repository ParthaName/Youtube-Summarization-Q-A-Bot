"""Module for managing Chroma vector database with time-aligned embeddings."""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_DIR, CHROMA_COLLECTION_NAME, EMBEDDING_MODEL


class VectorStore:
    """Manages Chroma vector database for YouTube transcripts."""
    
    def __init__(self, collection_name: str = CHROMA_COLLECTION_NAME):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    
    def add_transcript(self, chunks: List[Dict], video_id: str, video_title: str = None):
        """
        Add transcript chunks to vector store with time-aligned embeddings.
        
        Args:
            chunks: List of processed transcript chunks
            video_id: YouTube video ID
            video_title: Video title
        """
        if not chunks:
            return
        
        # Extract texts and metadata
        texts = [chunk['text'] for chunk in chunks]
        ids = [f"{video_id}_{i}" for i in range(len(chunks))]
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True).tolist()
        
        # Prepare metadata
        metadatas = []
        for chunk in chunks:
            metadata = {
                'video_id': video_id,
                'video_title': video_title or '',
                'start_time': chunk['start_time'],
                'end_time': chunk['end_time'],
                'timestamp': chunk['timestamp'],
                'text': chunk['text'][:500]  # Store first 500 chars for display
            }
            metadatas.append(metadata)
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Added {len(chunks)} chunks for video {video_id}")
    
    def search(self, query: str, n_results: int = 5, video_ids: List[str] = None) -> List[Dict]:
        """
        Search for relevant chunks using semantic search.
        
        Args:
            query: Search query
            n_results: Number of results to return
            video_ids: Optional list of video IDs to filter by
            
        Returns:
            List of relevant chunks with metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Build where clause if filtering by video_ids
        where_clause = None
        if video_ids:
            where_clause = {"video_id": {"$in": video_ids}}
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause if where_clause else None
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                result = {
                    'text': results['documents'][0][i],
                    'video_id': results['metadatas'][0][i]['video_id'],
                    'video_title': results['metadatas'][0][i].get('video_title', ''),
                    'start_time': results['metadatas'][0][i]['start_time'],
                    'end_time': results['metadatas'][0][i]['end_time'],
                    'timestamp': results['metadatas'][0][i]['timestamp'],
                    'distance': results['distances'][0][i] if 'distances' in results else None
                }
                formatted_results.append(result)
        
        return formatted_results
    
    def get_all_videos(self) -> List[Dict]:
        """Get list of all videos in the database."""
        # Get all items (this might be slow for large collections)
        all_items = self.collection.get()
        
        # Extract unique videos
        videos = {}
        if all_items['metadatas']:
            for metadata in all_items['metadatas']:
                video_id = metadata['video_id']
                if video_id not in videos:
                    videos[video_id] = {
                        'video_id': video_id,
                        'video_title': metadata.get('video_title', '')
                    }
        
        return list(videos.values())
    
    def delete_video(self, video_id: str):
        """Delete all chunks for a specific video."""
        # Get all items for this video
        items = self.collection.get(where={"video_id": video_id})
        
        if items['ids']:
            self.collection.delete(ids=items['ids'])
            print(f"Deleted {len(items['ids'])} chunks for video {video_id}")
    
    def count_chunks(self, video_id: str = None) -> int:
        """Count total chunks in the database."""
        if video_id:
            items = self.collection.get(where={"video_id": video_id})
            return len(items['ids']) if items['ids'] else 0
        else:
            return self.collection.count()

