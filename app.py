"""Streamlit application for YouTube Q&A Bot Agent."""
import streamlit as st
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import PAGE_TITLE, PAGE_ICON
from src.transcript_ingestion import TranscriptIngestion
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline


# Page configuration
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide"
)

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None
if 'transcript_ingestion' not in st.session_state:
    st.session_state.transcript_ingestion = None


def initialize_components():
    """Initialize vector store and RAG pipeline."""
    if st.session_state.vector_store is None:
        with st.spinner("Initializing vector store and models..."):
            st.session_state.vector_store = VectorStore()
            st.session_state.rag_pipeline = RAGPipeline(st.session_state.vector_store)
            st.session_state.transcript_ingestion = TranscriptIngestion()
        st.success("Components initialized!")


def main():
    """Main Streamlit application."""
    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.markdown("Ask questions about YouTube videos using AI-powered semantic search!")
    
    # Initialize components
    initialize_components()
    
    # Sidebar
    with st.sidebar:
        st.header("📥 Add Videos")
        
        # YouTube URL input
        youtube_url = st.text_input("YouTube Video URL", placeholder="https://youtube.com/watch?v=...")
        
        if st.button("Add Video Transcript"):
            if youtube_url:
                with st.spinner("Fetching transcript..."):
                    ingestion = st.session_state.transcript_ingestion
                    vector_store = st.session_state.vector_store
                    
                    video_id = ingestion.extract_video_id(youtube_url)
                    if not video_id:
                        st.error("Invalid YouTube URL")
                    else:
                        transcript = ingestion.get_youtube_transcript(video_id)
                        if transcript:
                            chunks = ingestion.process_transcript(
                                transcript, 
                                video_id=video_id,
                                video_title=f"Video {video_id}"
                            )
                            vector_store.add_transcript(chunks, video_id)
                            st.success(f"Added transcript for video: {video_id}")
                            st.rerun()
                        else:
                            st.error("Could not fetch transcript. Make sure the video has captions.")
        
        # Whisper file upload
        st.subheader("Upload Whisper Output")
        uploaded_file = st.file_uploader("Upload JSON file", type=['json'])
        
        if uploaded_file and st.button("Add Whisper Transcript"):
            with st.spinner("Processing Whisper output..."):
                import json
                import tempfile
                import os
                
                ingestion = st.session_state.transcript_ingestion
                vector_store = st.session_state.vector_store
                
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
                    content = uploaded_file.read().decode('utf-8')
                    f.write(content)
                    temp_path = f.name
                
                try:
                    transcript = ingestion.load_whisper_output(temp_path)
                    if transcript:
                        video_id = f"whisper_{uploaded_file.name}"
                        chunks = ingestion.process_transcript(
                            transcript,
                            video_id=video_id,
                            video_title=uploaded_file.name
                        )
                        vector_store.add_transcript(chunks, video_id)
                        st.success(f"Added transcript from {uploaded_file.name}")
                        st.rerun()
                    else:
                        st.error("Invalid Whisper output format")
                finally:
                    # Clean up temp file
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
        
        # List videos
        st.header("📚 Indexed Videos")
        vector_store = st.session_state.vector_store
        videos = vector_store.get_all_videos()
        
        if videos:
            for video in videos:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"**{video['video_title'] or video['video_id']}**")
                    st.caption(video['video_id'])
                with col2:
                    if st.button("Delete", key=f"del_{video['video_id']}"):
                        vector_store.delete_video(video['video_id'])
                        st.rerun()
        else:
            st.info("No videos indexed yet. Add a video above!")
        
        # Statistics
        st.header("📊 Statistics")
        total_chunks = vector_store.count_chunks()
        st.metric("Total Chunks", total_chunks)
    
    # Main content area
    st.header("❓ Ask Questions")
    
    # Query input
    query = st.text_input("Enter your question", placeholder="What is this video about?")
    
    # Filter by videos
    videos = vector_store.get_all_videos()
    if videos:
        selected_videos = st.multiselect(
            "Filter by videos (optional)",
            options=[v['video_id'] for v in videos],
            format_func=lambda vid: next((v['video_title'] or vid for v in videos if v['video_id'] == vid), vid)
        )
    else:
        selected_videos = None
    
    # Query button
    if st.button("Search", type="primary") and query:
        with st.spinner("Searching and generating answer..."):
            rag_pipeline = st.session_state.rag_pipeline
            result = rag_pipeline.answer_query(
                query=query,
                video_ids=selected_videos if selected_videos else None
            )
            
            # Display answer
            st.subheader("💡 Answer")
            st.write(result['answer'])
            
            # Display citations
            if result['citations']:
                st.subheader("📍 Citations")
                for i, citation in enumerate(result['citations'], 1):
                    with st.expander(f"[{i}] {citation['timestamp']} - {citation['video_title']}"):
                        st.write(citation['text'])
                        st.markdown(f"[🎥 Watch at this timestamp]({citation['youtube_link']})")
            
            # Display summary if available
            if result.get('summary'):
                st.subheader("📝 Video Summary")
                for video_id, summary_data in result['summary'].items():
                    st.write(f"**{summary_data['title']}**")
                    st.write(summary_data['summary'])
    
    # Chapter generation
    videos = vector_store.get_all_videos()
    if videos:
        st.header("📑 Generate Chapters")
        selected_video_for_chapters = st.selectbox(
            "Select video",
            options=[v['video_id'] for v in videos],
            format_func=lambda vid: next((v['video_title'] or vid for v in videos if v['video_id'] == vid), vid)
        )
        
        if st.button("Generate Chapters"):
            with st.spinner("Generating chapters..."):
                rag_pipeline = st.session_state.rag_pipeline
                chapters = rag_pipeline.generate_chapters(selected_video_for_chapters)
                
                if chapters:
                    st.subheader("Chapters")
                    for chapter in chapters:
                        st.markdown(f"**{chapter['title']}** - {chapter['timestamp']}")
                        st.markdown(f"[🎥 Jump to chapter]({chapter['youtube_link']})")
                        st.markdown("---")


if __name__ == "__main__":
    main()

