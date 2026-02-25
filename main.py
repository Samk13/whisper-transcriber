from enum import Enum
from pathlib import Path
from time import perf_counter

import typer
import whisper
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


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
    start_time = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        Panel.fit(
            f"[bold cyan]Whisper Transcriber[/bold cyan]\n"
            f"Input: [green]{audio_file}[/green]\n"
            f"Model: [magenta]{model.value}[/magenta]",
            border_style="cyan",
        )
    )

    with console.status("[bold yellow]Loading model...[/bold yellow]", spinner="dots"):
        whisper_model = whisper.load_model(model.value)

    # load audio and pad/trim it to fit 30 seconds
    with console.status(
        "[bold yellow]Preparing audio features...[/bold yellow]", spinner="earth"
    ):
        audio = whisper.load_audio(str(audio_file))
        audio = whisper.pad_or_trim(audio)

        # make log-Mel spectrogram and move to the same device as the model
        mel = whisper.log_mel_spectrogram(audio, n_mels=whisper_model.dims.n_mels).to(
            whisper_model.device
        )

    # detect the spoken language
    with console.status(
        "[bold yellow]Detecting language and transcribing...[/bold yellow]",
        spinner="line",
    ):
        _, probs = whisper_model.detect_language(mel)
        detected_language = max(probs, key=probs.get)

        # decode the audio
        options = whisper.DecodingOptions()
        result = whisper.decode(whisper_model, mel, options)

    transcript_text = result.text.strip()
    output_file = output_dir / f"{audio_file.stem}.txt"
    output_file.write_text(result.text.strip() + "\n", encoding="utf-8")
    total_seconds = perf_counter() - start_time

    summary = Table.grid(padding=(0, 2))
    summary.add_row("[bold]Language[/bold]", f"[green]{detected_language}[/green]")
    summary.add_row("[bold]Output[/bold]", f"[cyan]{output_file}[/cyan]")
    summary.add_row("[bold]Elapsed[/bold]", f"[yellow]{total_seconds:.2f}s[/yellow]")
    console.print(Panel(summary, title="Done", border_style="green"))
    console.print(Panel(transcript_text, title="Transcript", border_style="blue"))

if __name__ == "__main__":
    app()
