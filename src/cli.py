"""Command line interface for the audio transcription app."""

import os
import sys
import asyncio
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv

from .config import TranscriptionConfig
from .chunker import AudioChunker
from .transcriber import WhisperTranscriber
from .merger import TranscriptMerger

# Import version manager functions
try:
    from common_tools.version_manager import get_version_string
except ImportError:
    def get_version_string():
        return "v1.0.0"


@click.command()
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))
@click.option('--output', '-o', type=click.Path(path_type=Path), 
              help='Output file path (default: input_file.{format})')
@click.option('--format', '-f', type=click.Choice(['txt', 'srt', 'vtt', 'json']), 
              default='txt', help='Output format (default: txt)')
@click.option('--chunk-duration', type=int, default=600, 
              help='Chunk duration in seconds (default: 600)')
@click.option('--chunk-overlap', type=float, default=2.0, 
              help='Overlap between chunks in seconds (default: 2.0)')
@click.option('--language', type=str, 
              help='Language code for transcription (auto-detect if not specified)')
@click.option('--model', type=str, default='whisper-1', 
              help='Whisper model to use (default: whisper-1)')
@click.option('--concurrent', type=int, default=3, 
              help='Max concurrent transcriptions (default: 3)')
@click.option('--output-dir', type=click.Path(path_type=Path), 
              help='Directory to save output files')
@click.option('--keep-chunks', is_flag=True, 
              help='Keep temporary chunk files after processing')
@click.option('--async-mode', is_flag=True, 
              help='Use async processing for faster transcription')
@click.option('--quiet', '-q', is_flag=True, 
              help='Suppress progress output')
@click.option('--api-key', type=str, 
              help='OpenAI API key (overrides OPENAI_API_KEY env var)')
def transcribe(
    input_file: Path,
    output: Optional[Path],
    format: str,
    chunk_duration: int,
    chunk_overlap: float,
    language: Optional[str],
    model: str,
    concurrent: int,
    output_dir: Optional[Path],
    keep_chunks: bool,
    async_mode: bool,
    quiet: bool,
    api_key: Optional[str]
):
    """
    Transcribe large audio files using OpenAI Whisper API.
    
    INPUT_FILE: Path to the audio file to transcribe (MP3, WAV, M4A, etc.)
    """
    
    # Load environment variables
    load_dotenv()
    
    try:
        # Create configuration
        config = TranscriptionConfig(
            openai_api_key=api_key or os.getenv("OPENAI_API_KEY", ""),
            whisper_model=model,
            language=language,
            chunk_duration=chunk_duration,
            chunk_overlap=chunk_overlap,
            max_concurrent_transcriptions=concurrent,
            output_format=format,
            output_dir=str(output_dir) if output_dir else None,
            cleanup_chunks=not keep_chunks,
            show_progress=not quiet
        )
        
        # Validate configuration
        config.validate()
        
        # Determine output file path
        if not output:
            if output_dir:
                output_dir.mkdir(parents=True, exist_ok=True)
                output = output_dir / f"{input_file.stem}.{format}"
            else:
                output = input_file.parent / f"{input_file.stem}.{format}"
        
        # Run transcription
        if async_mode:
            asyncio.run(transcribe_async(input_file, output, config))
        else:
            transcribe_sync(input_file, output, config)
        
        click.echo(f"✅ Transcription completed: {output}")
        
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


def transcribe_sync(input_file: Path, output: Path, config: TranscriptionConfig):
    """Synchronous transcription workflow."""
    
    if config.show_progress:
        click.echo(f"🎵 Processing audio file: {input_file}")
        click.echo(f"📦 Transcript from Audio {config.version}")
        click.echo(f"⚙️  Chunk duration: {config.chunk_duration}s, Overlap: {config.chunk_overlap}s")
    
    # Initialize components
    chunker = AudioChunker(
        chunk_duration=config.chunk_duration,
        overlap=config.chunk_overlap
    )
    
    transcriber = WhisperTranscriber(
        api_key=config.openai_api_key,
        model=config.whisper_model,
        language=config.language
    )
    
    merger = TranscriptMerger()
    
    try:
        # Step 1: Chunk the audio file
        if config.show_progress:
            click.echo("🔄 Splitting audio into chunks...")
        
        chunks = chunker.chunk_audio(str(input_file))
        
        if config.show_progress:
            click.echo(f"📦 Created {len(chunks)} chunks")
        
        # Step 2: Transcribe chunks
        if config.show_progress:
            click.echo("🎤 Transcribing chunks...")
        
        results = transcriber.transcribe_chunks(chunks, show_progress=config.show_progress)
        
        # Step 3: Merge and format results
        if config.show_progress:
            click.echo("🔗 Merging transcriptions...")
        
        transcript = merger.merge_transcriptions(results)
        
        # Step 4: Save output
        merger.save_transcript(transcript, str(output), config.output_format)
        
    finally:
        # Cleanup
        if config.cleanup_chunks:
            chunker.cleanup_temp_files()


async def transcribe_async(input_file: Path, output: Path, config: TranscriptionConfig):
    """Asynchronous transcription workflow."""
    
    if config.show_progress:
        click.echo(f"🎵 Processing audio file: {input_file}")
        click.echo(f"📦 Transcript from Audio {config.version}")
        click.echo(f"⚙️  Chunk duration: {config.chunk_duration}s, Overlap: {config.chunk_overlap}s")
        click.echo(f"🚀 Using async mode with {config.max_concurrent_transcriptions} concurrent transcriptions")
    
    # Initialize components
    chunker = AudioChunker(
        chunk_duration=config.chunk_duration,
        overlap=config.chunk_overlap
    )
    
    transcriber = WhisperTranscriber(
        api_key=config.openai_api_key,
        model=config.whisper_model,
        language=config.language
    )
    
    merger = TranscriptMerger()
    
    try:
        # Step 1: Chunk the audio file
        if config.show_progress:
            click.echo("🔄 Splitting audio into chunks...")
        
        chunks = chunker.chunk_audio(str(input_file))
        
        if config.show_progress:
            click.echo(f"📦 Created {len(chunks)} chunks")
        
        # Step 2: Transcribe chunks asynchronously
        if config.show_progress:
            click.echo("🎤 Transcribing chunks (async)...")
        
        results = await transcriber.transcribe_chunks_async(
            chunks, 
            max_concurrent=config.max_concurrent_transcriptions
        )
        
        # Step 3: Merge and format results
        if config.show_progress:
            click.echo("🔗 Merging transcriptions...")
        
        transcript = merger.merge_transcriptions(results)
        
        # Step 4: Save output
        merger.save_transcript(transcript, str(output), config.output_format)
        
    finally:
        # Cleanup
        if config.cleanup_chunks:
            chunker.cleanup_temp_files()


@click.group()
@click.version_option(version=get_version_string(), prog_name="transcript-from-audio")
def cli():
    """Audio transcription tool using OpenAI Whisper API."""
    pass


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
def info(input_file: str):
    """Get information about an audio file."""
    try:
        chunker = AudioChunker()
        duration = chunker.get_audio_duration(input_file)
        
        click.echo(f"📁 File: {input_file}")
        click.echo(f"⏱️  Duration: {duration:.2f} seconds ({duration/60:.1f} minutes)")
        
        # Estimate chunks and cost
        chunk_duration = 600  # default
        num_chunks = max(1, int(duration / chunk_duration) + 1)
        estimated_cost = num_chunks * 0.006  # $0.006 per minute
        
        click.echo(f"📦 Estimated chunks: {num_chunks}")
        click.echo(f"💰 Estimated cost: ${estimated_cost:.2f}")
        
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)


@cli.command()
def version():
    """Show version information and exit."""
    try:
        from common_tools.version_manager import version_manager
        major, minor, patch = version_manager.get_current_version()
        click.echo(f"Transcript from Audio v{major}.{minor}.{patch}")
        click.echo(f"OpenAI Whisper API Audio Transcription Tool")
    except ImportError:
        click.echo("Transcript from Audio v1.0.0")


# Add the transcribe command to the CLI group
cli.add_command(transcribe)


if __name__ == '__main__':
    cli()