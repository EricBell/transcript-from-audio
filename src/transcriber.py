"""Whisper API transcriber for audio chunks."""

import os
import time
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import openai
from tqdm import tqdm

from .chunker import AudioChunk


@dataclass
class TranscriptionResult:
    """Represents the result of transcribing an audio chunk."""
    chunk_index: int
    text: str
    start_time: float
    end_time: float
    duration: float
    segments: List[Dict[str, Any]] = None
    language: str = None
    confidence: float = None


class WhisperTranscriber:
    """Handles transcription of audio chunks using OpenAI Whisper API."""
    
    def __init__(self, api_key: str = None, model: str = "whisper-1", language: str = None):
        """
        Initialize the transcriber.
        
        Args:
            api_key: OpenAI API key (uses OPENAI_API_KEY env var if None)
            model: Whisper model to use (default: whisper-1)
            language: Language code for transcription (auto-detect if None)
        """
        if api_key:
            openai.api_key = api_key
        elif not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OpenAI API key must be provided or set in OPENAI_API_KEY environment variable")
        
        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.language = language
        self.rate_limit_delay = 1.0  # Delay between API calls in seconds
    
    def transcribe_chunk(self, chunk: AudioChunk, response_format: str = "verbose_json") -> TranscriptionResult:
        """
        Transcribe a single audio chunk.
        
        Args:
            chunk: AudioChunk object to transcribe
            response_format: Response format (text, json, srt, verbose_json, vtt)
            
        Returns:
            TranscriptionResult with transcribed text and metadata
        """
        if not os.path.exists(chunk.file_path):
            raise FileNotFoundError(f"Chunk file not found: {chunk.file_path}")
        
        try:
            with open(chunk.file_path, "rb") as audio_file:
                # Prepare transcription parameters
                params = {
                    "model": self.model,
                    "file": audio_file,
                    "response_format": response_format
                }
                
                if self.language:
                    params["language"] = self.language
                
                # Make API call with retry logic
                response = self._transcribe_with_retry(params)
                
                # Parse response based on format
                result = self._parse_response(response, chunk, response_format)
                
                # Rate limiting
                time.sleep(self.rate_limit_delay)
                
                return result
                
        except Exception as e:
            raise RuntimeError(f"Error transcribing chunk {chunk.chunk_index}: {e}")
    
    def _transcribe_with_retry(self, params: Dict[str, Any], max_retries: int = 3) -> Any:
        """Transcribe with exponential backoff retry logic."""
        for attempt in range(max_retries):
            try:
                return self.client.audio.transcriptions.create(**params)
            except openai.RateLimitError as e:
                if attempt == max_retries - 1:
                    raise e
                wait_time = (2 ** attempt) * 60  # Exponential backoff in seconds
                print(f"Rate limit hit, waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            except openai.APIError as e:
                if attempt == max_retries - 1:
                    raise e
                wait_time = (2 ** attempt) * 5  # Shorter backoff for API errors
                print(f"API error, retrying in {wait_time} seconds...")
                time.sleep(wait_time)
    
    def _parse_response(self, response: Any, chunk: AudioChunk, response_format: str) -> TranscriptionResult:
        """Parse the API response into a TranscriptionResult."""
        if response_format == "verbose_json":
            return TranscriptionResult(
                chunk_index=chunk.chunk_index,
                text=response.text,
                start_time=chunk.start_time,
                end_time=chunk.end_time,
                duration=chunk.duration,
                segments=getattr(response, 'segments', None),
                language=getattr(response, 'language', None)
            )
        else:
            # For text, json, srt, vtt formats
            text = response if isinstance(response, str) else response.text
            return TranscriptionResult(
                chunk_index=chunk.chunk_index,
                text=text,
                start_time=chunk.start_time,
                end_time=chunk.end_time,
                duration=chunk.duration
            )
    
    def transcribe_chunks(self, chunks: List[AudioChunk], show_progress: bool = True) -> List[TranscriptionResult]:
        """
        Transcribe multiple audio chunks sequentially.
        
        Args:
            chunks: List of AudioChunk objects to transcribe
            show_progress: Show progress bar
            
        Returns:
            List of TranscriptionResult objects
        """
        results = []
        
        # Sort chunks by index to maintain order
        sorted_chunks = sorted(chunks, key=lambda x: x.chunk_index)
        
        progress_bar = tqdm(sorted_chunks, desc="Transcribing chunks") if show_progress else sorted_chunks
        
        for chunk in progress_bar:
            try:
                result = self.transcribe_chunk(chunk)
                results.append(result)
                
                if show_progress:
                    progress_bar.set_postfix({
                        'chunk': f"{chunk.chunk_index:03d}",
                        'duration': f"{chunk.duration:.1f}s"
                    })
                    
            except Exception as e:
                print(f"Failed to transcribe chunk {chunk.chunk_index}: {e}")
                # Create empty result to maintain order
                empty_result = TranscriptionResult(
                    chunk_index=chunk.chunk_index,
                    text="[TRANSCRIPTION FAILED]",
                    start_time=chunk.start_time,
                    end_time=chunk.end_time,
                    duration=chunk.duration
                )
                results.append(empty_result)
        
        return results
    
    async def transcribe_chunks_async(self, chunks: List[AudioChunk], max_concurrent: int = 3) -> List[TranscriptionResult]:
        """
        Transcribe multiple chunks with controlled concurrency.
        
        Args:
            chunks: List of AudioChunk objects to transcribe
            max_concurrent: Maximum number of concurrent transcriptions
            
        Returns:
            List of TranscriptionResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def transcribe_with_semaphore(chunk):
            async with semaphore:
                # Run synchronous transcription in thread pool
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(None, self.transcribe_chunk, chunk)
        
        # Create tasks for all chunks
        tasks = [transcribe_with_semaphore(chunk) for chunk in chunks]
        
        # Wait for all transcriptions to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions and maintain order
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"Failed to transcribe chunk {chunks[i].chunk_index}: {result}")
                empty_result = TranscriptionResult(
                    chunk_index=chunks[i].chunk_index,
                    text="[TRANSCRIPTION FAILED]",
                    start_time=chunks[i].start_time,
                    end_time=chunks[i].end_time,
                    duration=chunks[i].duration
                )
                final_results.append(empty_result)
            else:
                final_results.append(result)
        
        # Sort by chunk index to maintain order
        return sorted(final_results, key=lambda x: x.chunk_index)