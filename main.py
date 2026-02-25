from enum import Enum
from pathlib import Path

import typer
import whisper
from rich.console import Console


class WhisperModel(str, Enum):
    TINY_EN = "tiny.en"
    TINY = "tiny"
    BASE_EN = "base.en"
    BASE = "base"
    SMALL_EN = "small.en"
    SMALL = "small"
    MEDIUM_EN = "medium.en"
    MEDIUM = "medium"
    LARGE = "large"
    TURBO = "turbo"


app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    audio_file: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to MP3 file (for example: data/input/file.mp3)",
    ),
    output_dir: Path = typer.Option(
        Path("data/output"),
        "--output-dir",
        help="Directory where transcript files are saved (default: data/output)",
    ),
    model: WhisperModel = typer.Option(
        WhisperModel.TURBO,
        "--model",
        case_sensitive=True,
        help="Whisper model to use (default: turbo)",
    ),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    whisper_model = whisper.load_model(model.value)

    # load audio and pad/trim it to fit 30 seconds
    audio = whisper.load_audio(str(audio_file))
    audio = whisper.pad_or_trim(audio)

    # make log-Mel spectrogram and move to the same device as the model
    mel = whisper.log_mel_spectrogram(audio, n_mels=whisper_model.dims.n_mels).to(
        whisper_model.device
    )

    # detect the spoken language
    _, probs = whisper_model.detect_language(mel)
    console.print(f"Detected language: [bold]{max(probs, key=probs.get)}[/bold]")

    # decode the audio
    options = whisper.DecodingOptions()
    result = whisper.decode(whisper_model, mel, options)

    # print the recognized text
    console.print(result.text)

    output_file = output_dir / f"{audio_file.stem}.txt"
    output_file.write_text(result.text.strip() + "\n", encoding="utf-8")
    console.print(f"Transcript saved to: [bold]{output_file}[/bold]")

if __name__ == "__main__":
    app()
