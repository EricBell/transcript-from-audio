# Audio Transcription Tool

A Python application that transcribes large audio files using OpenAI's Whisper API. The tool automatically chunks large audio files using FFmpeg and processes them through Whisper for accurate transcription.

## Features

- **Large File Support**: Automatically chunks audio files that exceed Whisper's 25MB limit
- **Multiple Output Formats**: Generate transcripts in TXT, SRT, VTT, or JSON formats
- **Overlap Handling**: Smart overlap detection and removal between chunks
- **Async Processing**: Optional concurrent processing for faster transcription
- **Progress Tracking**: Real-time progress bars and status updates
- **Error Recovery**: Retry logic and graceful handling of failed chunks
- **Cost Estimation**: Preview estimated transcription costs before processing

## Prerequisites

- Python 3.8+
- FFmpeg installed on your system
- OpenAI API key

## Installation

1. Clone or download this repository
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up your OpenAI API key:
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

## Usage

### Basic Usage

Transcribe an audio file to text:
```bash
python main.py transcribe audio.mp3
```

### Advanced Options

```bash
# Specify output format and location
python main.py transcribe audio.mp3 -o transcript.srt -f srt

# Configure chunking parameters
python main.py transcribe audio.mp3 --chunk-duration 300 --chunk-overlap 3.0

# Use async processing for faster transcription
python main.py transcribe audio.mp3 --async-mode --concurrent 5

# Specify language (improves accuracy and speed)
python main.py transcribe audio.mp3 --language en

# Keep temporary chunk files for debugging
python main.py transcribe audio.mp3 --keep-chunks
```

### Get File Information

Preview file details and cost estimation:
```bash
python main.py info audio.mp3
```

### Available Commands

- `transcribe`: Transcribe an audio file
- `info`: Get information about an audio file

### Output Formats

- **txt**: Plain text transcript
- **srt**: SubRip subtitle format
- **vtt**: WebVTT subtitle format  
- **json**: Structured JSON with timestamps and metadata

## Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
OPENAI_API_KEY=your_api_key_here
WHISPER_MODEL=whisper-1
WHISPER_LANGUAGE=en
CHUNK_DURATION=600
CHUNK_OVERLAP=2.0
MAX_CONCURRENT=3
OUTPUT_FORMAT=txt
CLEANUP_CHUNKS=true
SHOW_PROGRESS=true
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--chunk-duration` | Duration of each chunk in seconds | 600 (10 min) |
| `--chunk-overlap` | Overlap between chunks in seconds | 2.0 |
| `--language` | Language code (en, es, fr, etc.) | Auto-detect |
| `--model` | Whisper model to use | whisper-1 |
| `--concurrent` | Max concurrent transcriptions | 3 |
| `--async-mode` | Use async processing | False |
| `--keep-chunks` | Keep temporary chunk files | False |
| `--quiet` | Suppress progress output | False |

## How It Works

1. **Audio Analysis**: The tool analyzes the input audio file and determines optimal chunking strategy
2. **Chunking**: Large files are split into smaller chunks using FFmpeg with configurable overlap
3. **Transcription**: Each chunk is sent to OpenAI's Whisper API for transcription
4. **Merging**: Transcribed chunks are intelligently merged, removing duplicate text at boundaries
5. **Formatting**: Final transcript is formatted and saved in the requested format

## Cost Estimation

Whisper API pricing is $0.006 per minute of audio. The tool provides cost estimates:

- A 1-hour audio file costs approximately $0.36
- A 10-minute file costs approximately $0.06

## Error Handling

The tool includes robust error handling:

- **Rate limiting**: Automatic backoff when hitting API limits
- **Network errors**: Retry logic for temporary failures
- **Invalid chunks**: Skip problematic audio segments
- **Partial failures**: Continue processing even if some chunks fail

## Supported Audio Formats

The tool supports all audio formats that FFmpeg can process:
- MP3, WAV, M4A, FLAC, OGG, MP4, MOV, AVI, and more

## Troubleshooting

### Common Issues

1. **FFmpeg not found**: Install FFmpeg and ensure it's in your PATH
2. **API key errors**: Verify your OpenAI API key is correct and has sufficient credits
3. **Large file errors**: Check available disk space for temporary chunks
4. **Rate limiting**: Reduce `--concurrent` parameter or increase delays

### Debug Mode

Use `--keep-chunks` to preserve temporary files for debugging:
```bash
python main.py transcribe audio.mp3 --keep-chunks
```

## Examples

### Basic transcription
```bash
python main.py transcribe podcast.mp3
```

### Generate subtitles for video
```bash
python main.py transcribe video.mp4 -f srt -o subtitles.srt
```

### Process with custom settings
```bash
python main.py transcribe interview.wav \
  --chunk-duration 300 \
  --language en \
  --async-mode \
  --output-dir ./transcripts/
```

### Batch processing
```bash
for file in *.mp3; do
  python main.py transcribe "$file" -f json
done
```

## License

This project is provided as-is for educational and personal use.