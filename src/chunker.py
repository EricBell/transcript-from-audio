"""Audio chunker using FFmpeg to split large audio files."""

import os
import tempfile
import shutil
from pathlib import Path
from typing import List, Tuple
import ffmpeg
from dataclasses import dataclass


@dataclass
class AudioChunk:
    """Represents an audio chunk with metadata."""
    file_path: str
    start_time: float
    end_time: float
    duration: float
    chunk_index: int


class AudioChunker:
    """Handles splitting large audio files into smaller chunks."""
    
    def __init__(self, chunk_duration: int = 600, overlap: float = 2.0):
        """
        Initialize the chunker.
        
        Args:
            chunk_duration: Duration of each chunk in seconds (default 600 = 10 minutes)
            overlap: Overlap between chunks in seconds (default 2 seconds)
        """
        self.chunk_duration = chunk_duration
        self.overlap = overlap
        self.temp_dir = None
    
    def get_audio_duration(self, input_file: str) -> float:
        """Get the total duration of the audio file."""
        try:
            probe = ffmpeg.probe(input_file)
            duration = float(probe['streams'][0]['duration'])
            return duration
        except Exception as e:
            raise ValueError(f"Could not get duration of {input_file}: {e}")
    
    def create_temp_directory(self) -> str:
        """Create a temporary directory for chunks."""
        if self.temp_dir is None:
            self.temp_dir = tempfile.mkdtemp(prefix="audio_chunks_")
        return self.temp_dir
    
    def chunk_audio(self, input_file: str, output_dir: str = None) -> List[AudioChunk]:
        """
        Split audio file into chunks.
        
        Args:
            input_file: Path to the input audio file
            output_dir: Directory to save chunks (uses temp dir if None)
            
        Returns:
            List of AudioChunk objects with metadata
        """
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        # Use provided output dir or create temp directory
        if output_dir is None:
            output_dir = self.create_temp_directory()
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        # Get total duration
        total_duration = self.get_audio_duration(input_file)
        
        # Calculate chunk parameters
        effective_chunk_duration = self.chunk_duration - self.overlap
        num_chunks = int((total_duration - self.overlap) / effective_chunk_duration) + 1
        
        chunks = []
        
        for i in range(num_chunks):
            start_time = i * effective_chunk_duration
            end_time = min(start_time + self.chunk_duration, total_duration)
            
            # Skip if chunk would be too short (less than 1 second)
            if end_time - start_time < 1.0:
                break
            
            chunk_filename = f"chunk_{i:03d}.mp3"
            chunk_path = os.path.join(output_dir, chunk_filename)
            
            # Create the chunk using ffmpeg
            try:
                (
                    ffmpeg
                    .input(input_file, ss=start_time, t=end_time - start_time)
                    .output(chunk_path, acodec='mp3', ac=1, ar=16000)
                    .overwrite_output()
                    .run(quiet=True)
                )
                
                chunk = AudioChunk(
                    file_path=chunk_path,
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    chunk_index=i
                )
                chunks.append(chunk)
                
            except ffmpeg.Error as e:
                print(f"Error creating chunk {i}: {e}")
                continue
        
        return chunks
    
    def cleanup_temp_files(self):
        """Remove temporary directory and all chunk files."""
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            self.temp_dir = None
    
    def __del__(self):
        """Cleanup on object destruction."""
        self.cleanup_temp_files()