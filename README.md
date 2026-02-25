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

Available models:

`tiny.en`, `tiny`, `base.en`, `base`, `small.en`, `small`, `medium.en`, `medium`, `large`, `turbo`

## Notes

- The CLI uses Typer + Rich for styled logs and progress states.
- See the [Whisper repository](https://github.com/openai/whisper) for model details.
