"""Text merger and formatter for combining transcription results."""

import re
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import timedelta

from .transcriber import TranscriptionResult


@dataclass
class FormattedTranscript:
    """Represents a formatted transcript in various formats."""
    text: str
    srt: str
    vtt: str
    json_data: Dict[str, Any]


class TranscriptMerger:
    """Handles merging and formatting of transcription results."""
    
    def __init__(self, overlap_threshold: float = 2.0):
        """
        Initialize the merger.
        
        Args:
            overlap_threshold: Time threshold for detecting overlapping segments
        """
        self.overlap_threshold = overlap_threshold
    
    def merge_transcriptions(self, results: List[TranscriptionResult]) -> FormattedTranscript:
        """
        Merge transcription results into various formats.
        
        Args:
            results: List of TranscriptionResult objects
            
        Returns:
            FormattedTranscript with text, SRT, VTT, and JSON formats
        """
        # Sort results by chunk index
        sorted_results = sorted(results, key=lambda x: x.chunk_index)
        
        # Remove failed transcriptions
        valid_results = [r for r in sorted_results if not r.text.startswith("[TRANSCRIPTION FAILED]")]
        
        if not valid_results:
            raise ValueError("No valid transcriptions to merge")
        
        # Merge overlapping segments
        merged_results = self._remove_overlaps(valid_results)
        
        # Generate different formats
        plain_text = self._generate_plain_text(merged_results)
        srt_content = self._generate_srt(merged_results)
        vtt_content = self._generate_vtt(merged_results)
        json_data = self._generate_json(merged_results)
        
        return FormattedTranscript(
            text=plain_text,
            srt=srt_content,
            vtt=vtt_content,
            json_data=json_data
        )
    
    def _remove_overlaps(self, results: List[TranscriptionResult]) -> List[TranscriptionResult]:
        """Remove overlapping text between consecutive chunks."""
        if len(results) <= 1:
            return results
        
        merged = [results[0]]
        
        for i in range(1, len(results)):
            current = results[i]
            previous = merged[-1]
            
            # Check for temporal overlap
            if current.start_time < previous.end_time:
                # Find overlapping text by comparing last sentences of previous with first sentences of current
                cleaned_text = self._remove_duplicate_sentences(previous.text, current.text)
                
                # Create new result with cleaned text
                cleaned_result = TranscriptionResult(
                    chunk_index=current.chunk_index,
                    text=cleaned_text,
                    start_time=current.start_time,
                    end_time=current.end_time,
                    duration=current.duration,
                    segments=current.segments,
                    language=current.language,
                    confidence=current.confidence
                )
                merged.append(cleaned_result)
            else:
                merged.append(current)
        
        return merged
    
    def _remove_duplicate_sentences(self, prev_text: str, curr_text: str) -> str:
        """Remove duplicate sentences at the boundary between chunks."""
        # Split into sentences
        prev_sentences = self._split_sentences(prev_text)
        curr_sentences = self._split_sentences(curr_text)
        
        if not prev_sentences or not curr_sentences:
            return curr_text
        
        # Find overlapping sentences from the end of prev and beginning of curr
        overlap_count = 0
        max_check = min(3, len(prev_sentences), len(curr_sentences))  # Check up to 3 sentences
        
        for i in range(1, max_check + 1):
            prev_end = prev_sentences[-i].strip().lower()
            curr_start = curr_sentences[i-1].strip().lower()
            
            # Check for exact match or high similarity
            if prev_end == curr_start or self._similarity_score(prev_end, curr_start) > 0.8:
                overlap_count = i
            else:
                break
        
        # Return current text with overlapping sentences removed
        if overlap_count > 0:
            return ' '.join(curr_sentences[overlap_count:])
        
        return curr_text
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting on periods, exclamations, and questions
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _similarity_score(self, text1: str, text2: str) -> float:
        """Calculate similarity score between two text strings."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _generate_plain_text(self, results: List[TranscriptionResult]) -> str:
        """Generate plain text transcript."""
        paragraphs = []
        
        for result in results:
            if result.text.strip():
                # Clean up the text
                cleaned_text = self._clean_text(result.text)
                if cleaned_text:
                    paragraphs.append(cleaned_text)
        
        return '\n\n'.join(paragraphs)
    
    def _generate_srt(self, results: List[TranscriptionResult]) -> str:
        """Generate SRT subtitle format."""
        srt_entries = []
        
        for i, result in enumerate(results, 1):
            if result.text.strip():
                start_time = self._seconds_to_srt_time(result.start_time)
                end_time = self._seconds_to_srt_time(result.end_time)
                
                srt_entry = f"{i}\n{start_time} --> {end_time}\n{self._clean_text(result.text)}\n"
                srt_entries.append(srt_entry)
        
        return '\n'.join(srt_entries)
    
    def _generate_vtt(self, results: List[TranscriptionResult]) -> str:
        """Generate VTT subtitle format."""
        vtt_content = ["WEBVTT", ""]
        
        for result in results:
            if result.text.strip():
                start_time = self._seconds_to_vtt_time(result.start_time)
                end_time = self._seconds_to_vtt_time(result.end_time)
                
                vtt_entry = f"{start_time} --> {end_time}\n{self._clean_text(result.text)}\n"
                vtt_content.append(vtt_entry)
        
        return '\n'.join(vtt_content)
    
    def _generate_json(self, results: List[TranscriptionResult]) -> Dict[str, Any]:
        """Generate JSON format with metadata."""
        segments = []
        total_duration = 0
        
        for result in results:
            if result.text.strip():
                segment = {
                    "chunk_index": result.chunk_index,
                    "text": self._clean_text(result.text),
                    "start_time": result.start_time,
                    "end_time": result.end_time,
                    "duration": result.duration,
                    "language": result.language
                }
                
                if result.segments:
                    segment["word_segments"] = result.segments
                
                segments.append(segment)
                total_duration = max(total_duration, result.end_time)
        
        return {
            "transcript": self._generate_plain_text(results),
            "segments": segments,
            "metadata": {
                "total_duration": total_duration,
                "num_segments": len(segments),
                "language": results[0].language if results else None
            }
        }
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not text:
            return ""
        
        # Remove extra whitespace
        cleaned = re.sub(r'\s+', ' ', text.strip())
        
        # Ensure proper sentence capitalization
        sentences = re.split(r'([.!?]+)', cleaned)
        for i in range(0, len(sentences), 2):
            if sentences[i].strip():
                sentences[i] = sentences[i].strip().capitalize()
        
        return ''.join(sentences)
    
    def _seconds_to_srt_time(self, seconds: float) -> str:
        """Convert seconds to SRT time format (HH:MM:SS,mmm)."""
        td = timedelta(seconds=seconds)
        hours, remainder = divmod(td.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        milliseconds = int(td.microseconds / 1000)
        
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
    
    def _seconds_to_vtt_time(self, seconds: float) -> str:
        """Convert seconds to VTT time format (HH:MM:SS.mmm)."""
        td = timedelta(seconds=seconds)
        hours, remainder = divmod(td.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        milliseconds = int(td.microseconds / 1000)
        
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
    
    def save_transcript(self, transcript: FormattedTranscript, output_path: str, format_type: str = "txt"):
        """
        Save transcript to file in specified format.
        
        Args:
            transcript: FormattedTranscript object
            output_path: Output file path
            format_type: Format type (txt, srt, vtt, json)
        """
        format_type = format_type.lower()
        
        if format_type == "txt":
            content = transcript.text
        elif format_type == "srt":
            content = transcript.srt
        elif format_type == "vtt":
            content = transcript.vtt
        elif format_type == "json":
            content = json.dumps(transcript.json_data, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format_type}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Transcript saved to {output_path}")