# Whisper Transcriber

CLI tool for transcribing audio files with OpenAI Whisper.

## Setup

```bash
uv sync
```

## Usage

- Extract MP3 from your recording (optional helper script):

```bash
./scripts/extract_audio.sh data/input/<filename>.mov
```

- Transcribe the MP3:

```bash
uv run python main.py data/input/<filename>.mp3
```

By default, transcript output is saved to:

```text
data/output/<filename>.txt
```

## Options

```bash
uv run python main.py data/input/<filename>.mp3 --model small.en
uv run python main.py data/input/<filename>.mp3 --output-dir data/output/custom
```

## Batch Mode (All In One)

Run without `audio_file`:

```bash
uv run python main.py
```

Batch mode will:
- Scan `data/input` for `.mov` files
- Convert each `.mov` to `.mp3` with `scripts/extract_audio.sh`
- Transcribe all `.mp3` files in `data/input`
- Save transcripts into `data/output`

You can override paths:

```bash
uv run python main.py --input-dir data/input --output-dir data/output --extractor-script scripts/extract_audio.sh
```

Available models:

`tiny.en`, `tiny`, `base.en`, `base`, `small.en`, `small`, `medium.en`, `medium`, `large`, `turbo`

## Notes

- The CLI uses Typer + Rich for styled logs and progress states.
- See the [Whisper repository](https://github.com/openai/whisper) for model details.

