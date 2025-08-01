"""Configuration management for the transcription app."""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Import version manager
try:
    from common_tools.version_manager import get_version_string
except ImportError:
    def get_version_string():
        return "v1.0.0"


@dataclass
class TranscriptionConfig:
    """Configuration settings for the transcription process."""
    
    # OpenAI API settings
    openai_api_key: str
    whisper_model: str = "whisper-1"
    language: Optional[str] = None
    
    # Audio chunking settings
    chunk_duration: int = 600  # 10 minutes
    chunk_overlap: float = 2.0  # 2 seconds
    
    # Processing settings
    max_concurrent_transcriptions: int = 3
    rate_limit_delay: float = 1.0
    max_retries: int = 3
    
    # Output settings
    output_format: str = "txt"
    output_dir: Optional[str] = None
    cleanup_chunks: bool = True
    show_progress: bool = True
    
    # Version info
    version: str = None
    
    def __post_init__(self):
        """Set version after initialization."""
        if self.version is None:
            self.version = get_version_string()
    
    @classmethod
    def from_env(cls) -> 'TranscriptionConfig':
        """Create configuration from environment variables."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        return cls(
            openai_api_key=api_key,
            whisper_model=os.getenv("WHISPER_MODEL", "whisper-1"),
            language=os.getenv("WHISPER_LANGUAGE"),
            chunk_duration=int(os.getenv("CHUNK_DURATION", "600")),
            chunk_overlap=float(os.getenv("CHUNK_OVERLAP", "2.0")),
            max_concurrent_transcriptions=int(os.getenv("MAX_CONCURRENT", "3")),
            rate_limit_delay=float(os.getenv("RATE_LIMIT_DELAY", "1.0")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            output_format=os.getenv("OUTPUT_FORMAT", "txt"),
            output_dir=os.getenv("OUTPUT_DIR"),
            cleanup_chunks=os.getenv("CLEANUP_CHUNKS", "true").lower() == "true",
            show_progress=os.getenv("SHOW_PROGRESS", "true").lower() == "true"
        )
    
    def validate(self):
        """Validate configuration settings."""
        if not self.openai_api_key:
            raise ValueError("OpenAI API key is required")
        
        if self.chunk_duration <= 0:
            raise ValueError("Chunk duration must be positive")
        
        if self.chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative")
        
        if self.max_concurrent_transcriptions <= 0:
            raise ValueError("Max concurrent transcriptions must be positive")
        
        if self.output_format not in ["txt", "srt", "vtt", "json"]:
            raise ValueError(f"Unsupported output format: {self.output_format}")
        
        return True