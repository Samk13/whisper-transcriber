# Transcribe audio files using OpenAI's Whisper model

See the [Whisper repository](https://github.com/openai/whisper) for more information.

## Usage

The happy bath is to use the recordings from OBS as QuickTime movie and use the script to extract the audio as MP3 and put as default within data impact folder, and then run the forward command

```bash
# extract the audio form the QuickTime movie and save it as an MP3 file.
./scripts/extract_audio.sh data/input/2026-02-25_13-17-27.mov
uv run python main.py data/input/2026-02-25_13-17-27.mp3
```

You can also optionally choose what model you want to use

```bash
uv run python main.py data/input/2026-02-25_13-17-27.mp3 --model small.en
```
