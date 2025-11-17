"""Module for ingesting YouTube transcripts and Whisper ASR outputs."""
import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from datetime import timedelta

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api.formatters import TextFormatter
except ImportError:
    YouTubeTranscriptApi = None
    TextFormatter = None

from src.config import TRANSCRIPTS_DIR


class TranscriptIngestion:
    """Handles ingestion of YouTube transcripts and Whisper ASR outputs."""
    
    def __init__(self):
        self.transcripts_dir = TRANSCRIPTS_DIR
    
    def get_youtube_transcript(self, video_id: str, languages: List[str] = ['en']) -> Optional[List[Dict]]:
        """
        Fetch transcript from YouTube API.
        
        Args:
            video_id: YouTube video ID
            languages: List of language codes to try
            
        Returns:
            List of transcript entries with 'text', 'start', 'duration'
        """
        if YouTubeTranscriptApi is None:
            raise ImportError("youtube-transcript-api not installed. Install with: pip install youtube-transcript-api")
        
        try:
            # New API for version 1.2.3+
            ytt_api = YouTubeTranscriptApi()
            transcript = ytt_api.fetch(video_id, languages=languages).to_raw_data()
            return transcript
        except Exception as e:
            print(f"Error fetching transcript: {e}")
            return None
    
    def extract_video_id(self, youtube_url: str) -> Optional[str]:
        """Extract video ID from YouTube URL."""
        patterns = [
            r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})',
            r'youtube\.com\/watch\?.*v=([a-zA-Z0-9_-]{11})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, youtube_url)
            if match:
                return match.group(1)
        return None
    
    def load_whisper_output(self, file_path: str) -> Optional[List[Dict]]:
        """
        Load Whisper ASR output file.
        
        Expected format: JSON with 'segments' containing:
        {
            "segments": [
                {
                    "start": 0.0,
                    "end": 5.0,
                    "text": "Transcript text here"
                }
            ]
        }
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            if 'segments' in data:
                # Convert Whisper format to our format
                transcript = []
                for segment in data['segments']:
                    transcript.append({
                        'text': segment.get('text', ''),
                        'start': segment.get('start', 0),
                        'duration': segment.get('end', 0) - segment.get('start', 0)
                    })
                return transcript
            return None
        except Exception as e:
            print(f"Error loading Whisper output: {e}")
            return None
    
    def process_transcript(self, transcript: List[Dict], video_id: str = None, 
                          video_title: str = None) -> List[Dict]:
        """
        Process transcript into time-aligned chunks.
        
        Args:
            transcript: Raw transcript data
            video_id: YouTube video ID
            video_title: Video title
            
        Returns:
            List of processed chunks with metadata
        """
        processed_chunks = []
        
        for entry in transcript:
            text = entry.get('text', '').strip()
            start_time = entry.get('start', 0)
            duration = entry.get('duration', 0)
            end_time = start_time + duration
            
            if text:
                chunk = {
                    'text': text,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': duration,
                    'video_id': video_id,
                    'video_title': video_title,
                    'timestamp': self._format_timestamp(start_time)
                }
                processed_chunks.append(chunk)
        
        return processed_chunks
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds into HH:MM:SS format."""
        td = timedelta(seconds=int(seconds))
        hours, remainder = divmod(td.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    
    def save_transcript(self, transcript: List[Dict], filename: str):
        """Save processed transcript to JSON file."""
        file_path = self.transcripts_dir / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(transcript, f, indent=2, ensure_ascii=False)
        print(f"Transcript saved to {file_path}")
    
    def load_transcript(self, filename: str) -> Optional[List[Dict]]:
        """Load transcript from JSON file."""
        file_path = self.transcripts_dir / filename
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

