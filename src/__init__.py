"""Audio transcription package using OpenAI Whisper API."""

from .chunker import AudioChunker, AudioChunk
from .transcriber import WhisperTranscriber, TranscriptionResult
from .merger import TranscriptMerger, FormattedTranscript
from .config import TranscriptionConfig

# Import version from version manager
try:
    from common_tools.version_manager import get_version_string
    __version__ = get_version_string()
except ImportError:
    __version__ = "1.0.0"

__author__ = "Audio Transcription Tool"

__all__ = [
    "AudioChunker",
    "AudioChunk", 
    "WhisperTranscriber",
    "TranscriptionResult",
    "TranscriptMerger",
    "FormattedTranscript",
    "TranscriptionConfig"
]