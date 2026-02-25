from enum import Enum
from pathlib import Path
import subprocess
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


class WhisperTask(str, Enum):
    TRANSCRIBE = "transcribe"
    TRANSLATE = "translate"


app = typer.Typer(add_completion=False)
console = Console()


def transcribe_audio(
    whisper_model: whisper.Whisper,
    audio_file: Path,
    output_dir: Path,
    language: str | None,
    task: WhisperTask,
    realtime: bool,
) -> tuple[str, Path, float]:
    start_time = perf_counter()

    if realtime:
        console.print(
            f"[bold yellow]Streaming transcript for {audio_file.name}...[/bold yellow]"
        )
    else:
        console.print(
            f"[bold yellow]Transcribing full audio: {audio_file.name}...[/bold yellow]"
        )

    result = whisper_model.transcribe(
        str(audio_file),
        language=language,
        task=task.value,
        verbose=realtime,
    )
    detected_language = result.get("language", "unknown")

    transcript_text = result.get("text", "").strip()
    output_file = output_dir / f"{audio_file.stem}.txt"
    output_file.write_text(transcript_text + "\n", encoding="utf-8")
    elapsed = perf_counter() - start_time

    summary = Table.grid(padding=(0, 2))
    summary.add_row("[bold]File[/bold]", f"[green]{audio_file.name}[/green]")
    summary.add_row("[bold]Language[/bold]", f"[green]{detected_language}[/green]")
    summary.add_row("[bold]Output[/bold]", f"[cyan]{output_file}[/cyan]")
    summary.add_row("[bold]Elapsed[/bold]", f"[yellow]{elapsed:.2f}s[/yellow]")
    console.print(Panel(summary, title="Done", border_style="green"))
    console.print(Panel(transcript_text, title=f"Transcript - {audio_file.name}", border_style="blue"))
    return detected_language, output_file, elapsed


def convert_mov_to_mp3(input_dir: Path, extractor_script: Path) -> list[Path]:
    mov_files = sorted(
        [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".mov"]
    )
    if not mov_files:
        return []

    if not extractor_script.exists():
        console.print(
            f"[red]Extractor script not found:[/red] {extractor_script}",
        )
        raise typer.Exit(code=1)

    converted_mp3_files: list[Path] = []
    for mov_file in mov_files:
        mp3_file = mov_file.with_suffix(".mp3")
        if mp3_file.exists():
            console.print(
                f"[yellow]Skipping conversion:[/yellow] {mov_file.name} -> {mp3_file.name} (already exists)"
            )
            converted_mp3_files.append(mp3_file)
            continue

        with console.status(
            f"[bold yellow]Converting {mov_file.name} to MP3...[/bold yellow]",
            spinner="dots",
        ):
            try:
                subprocess.run(
                    ["bash", str(extractor_script), str(mov_file)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                console.print(f"[red]Failed to convert {mov_file}[/red]")
                if exc.stderr:
                    console.print(exc.stderr.strip())
                raise typer.Exit(code=1) from exc
        converted_mp3_files.append(mp3_file)
        console.print(f"[green]Converted:[/green] {mov_file.name} -> {mp3_file.name}")

    return converted_mp3_files


@app.command()
def main(
    audio_file: Path | None = typer.Argument(
        None,
        help="Path to one MP3 file. If omitted, batch mode runs over data/input.",
    ),
    output_dir: Path = typer.Option(
        Path("data/output"),
        "--output-dir",
        help="Directory where transcript files are saved (default: data/output)",
    ),
    input_dir: Path = typer.Option(
        Path("data/input"),
        "--input-dir",
        help="Input directory used for batch mode (default: data/input)",
    ),
    extractor_script: Path = typer.Option(
        Path("scripts/extract_audio.sh"),
        "--extractor-script",
        help="Path to MOV-to-MP3 extractor script.",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        help="Optional spoken language (e.g. English, Japanese, sv).",
    ),
    task: WhisperTask = typer.Option(
        WhisperTask.TRANSCRIBE,
        "--task",
        case_sensitive=False,
        help="Use transcribe (default) or translate.",
    ),
    realtime: bool = typer.Option(
        True,
        "--realtime/--no-realtime",
        help="Stream transcript segments while processing.",
    ),
    model: WhisperModel = typer.Option(
        WhisperModel.TURBO,
        "--model",
        case_sensitive=True,
        help="Whisper model to use (default: turbo)",
    ),
) -> None:
    run_start = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)

    with console.status("[bold yellow]Loading model...[/bold yellow]", spinner="dots"):
        whisper_model = whisper.load_model(model.value)

    if task == WhisperTask.TRANSLATE and model == WhisperModel.TURBO:
        console.print(
            "[yellow]Warning:[/yellow] model 'turbo' is not ideal for translation. "
            "Prefer 'medium' or 'large'."
        )

    if audio_file is not None:
        if not audio_file.exists() or not audio_file.is_file():
            console.print(f"[red]Audio file not found:[/red] {audio_file}")
            raise typer.Exit(code=1)
        console.print(
            Panel.fit(
                f"[bold cyan]Whisper Transcriber[/bold cyan]\n"
                f"Mode: [magenta]single[/magenta]\n"
                f"Input: [green]{audio_file}[/green]\n"
                f"Model: [magenta]{model.value}[/magenta]\n"
                f"Task: [magenta]{task.value}[/magenta]\n"
                f"Language: [magenta]{language or 'auto'}[/magenta]",
                border_style="cyan",
            )
        )
        transcribe_audio(
            whisper_model, audio_file, output_dir, language, task, realtime
        )
    else:
        console.print(
            Panel.fit(
                f"[bold cyan]Whisper Transcriber[/bold cyan]\n"
                f"Mode: [magenta]batch[/magenta]\n"
                f"Input dir: [green]{input_dir}[/green]\n"
                f"Model: [magenta]{model.value}[/magenta]\n"
                f"Task: [magenta]{task.value}[/magenta]\n"
                f"Language: [magenta]{language or 'auto'}[/magenta]",
                border_style="cyan",
            )
        )
        mov_files = sorted(
            [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".mov"]
        )
        if mov_files:
            console.print(
                f"[cyan]Found {len(mov_files)} MOV file(s); converting to MP3 with {extractor_script}[/cyan]"
            )
            convert_mov_to_mp3(input_dir, extractor_script)
        else:
            console.print("[yellow]No MOV files found for conversion.[/yellow]")

        mp3_files = sorted(
            [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".mp3"]
        )
        if not mp3_files:
            console.print(f"[red]No MP3 files found in {input_dir}.[/red]")
            raise typer.Exit(code=1)

        results_table = Table(title="Batch Results", border_style="green")
        results_table.add_column("File", style="cyan")
        results_table.add_column("Language", style="green")
        results_table.add_column("Output", style="blue")
        results_table.add_column("Elapsed", style="yellow", justify="right")

        for mp3_file in mp3_files:
            console.rule(f"[bold white]Transcribing {mp3_file.name}")
            detected_language, output_file, elapsed = transcribe_audio(
                whisper_model, mp3_file, output_dir, language, task, realtime
            )
            results_table.add_row(
                mp3_file.name, detected_language, str(output_file), f"{elapsed:.2f}s"
            )

        console.print(results_table)

    total_seconds = perf_counter() - run_start
    console.print(
        Panel.fit(
            f"[bold green]Run complete[/bold green]\nTotal elapsed: [yellow]{total_seconds:.2f}s[/yellow]",
            border_style="green",
        )
    )

if __name__ == "__main__":
    app()
