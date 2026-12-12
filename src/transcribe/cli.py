"""Transcribe .mp3/.mp4 files in a directory to Markdown using mlx-whisper."""

import argparse
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from transcribe import summarize

MEDIA_EXTENSIONS = {".mp3", ".mp4"}
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_GAP = 0.8


def find_media(directory: Path) -> list[Path]:
    """Return .mp3/.mp4 files directly inside `directory`, sorted by name."""
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    )


def segments_to_paragraphs(
    segments: Iterable[Mapping[str, Any]], gap: float = 1.5
) -> list[str]:
    """Group Whisper segments into paragraphs, splitting on pauses > `gap` seconds."""
    paragraphs: list[list[str]] = []
    prev_end: float | None = None
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        if not paragraphs or (prev_end is not None and start - prev_end > gap):
            paragraphs.append([])
        paragraphs[-1].append(text)
        prev_end = float(seg.get("end", start))
    return [" ".join(p) for p in paragraphs]


def words_to_paragraphs(
    words: Iterable[Mapping[str, Any]],
    gap: float = DEFAULT_GAP,
    question_breaks: bool = True,
) -> list[str]:
    """Group timestamped words into paragraphs.

    A new paragraph starts when the silence between two words exceeds `gap`
    seconds, or (if `question_breaks`) right after a word ending in "?".
    """
    paragraphs: list[list[str]] = []
    prev: Mapping[str, Any] | None = None
    for w in words:
        token = str(w.get("word", ""))
        if not token.strip():
            continue
        new_para = prev is None
        if prev is not None:
            pause = float(w.get("start", 0.0)) - float(prev.get("end", 0.0))
            asked = question_breaks and str(prev.get("word", "")).rstrip().endswith("?")
            new_para = pause > gap or asked
        if new_para:
            paragraphs.append([])
        paragraphs[-1].append(token)
        prev = w
    return [s for p in paragraphs if (s := "".join(p).strip())]


def transcribe_file(
    path: Path, model: str, gap: float = DEFAULT_GAP, question_breaks: bool = True
) -> str:
    """Transcribe one media file and return Markdown text."""
    import mlx_whisper  # imported lazily: heavy import, and keeps --help fast

    result = mlx_whisper.transcribe(
        str(path), path_or_hf_repo=model, word_timestamps=True
    )
    segments = result.get("segments", [])
    words = [w for seg in segments for w in seg.get("words", [])]
    if words:
        paragraphs = words_to_paragraphs(words, gap, question_breaks)
    else:
        paragraphs = segments_to_paragraphs(segments, gap)
    if not paragraphs and str(result.get("text", "")).strip():
        paragraphs = [str(result["text"]).strip()]
    return "\n\n".join(paragraphs) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe .mp3/.mp4 files in a directory to Markdown files.",
    )
    parser.add_argument("directory", type=Path, help="directory containing media")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"mlx-whisper model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="re-transcribe if .md already exists"
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=DEFAULT_GAP,
        metavar="SECONDS",
        help=f"pause length that starts a new paragraph (default: {DEFAULT_GAP})",
    )
    parser.add_argument(
        "--no-question-breaks",
        dest="question_breaks",
        action="store_false",
        help="don't start a new paragraph after a question",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="also summarize each transcript (see `summarize`)",
    )
    parser.add_argument(
        "--summary-provider",
        choices=sorted(summarize.PROVIDERS),
        default=summarize.DEFAULT_PROVIDER,
        help=f"provider for --summarize (default: {summarize.DEFAULT_PROVIDER})",
    )
    parser.add_argument(
        "--summary-model",
        help="model ID for --summarize (default: the provider's default model)",
    )
    parser.add_argument(
        "--export",
        choices=("html", "pdf"),
        metavar="{html,pdf}",
        help="after summarizing, combine all summaries into one file (see `export`)",
    )
    args = parser.parse_args(argv)
    if args.export and not args.summarize:
        parser.error("--export requires --summarize")

    directory: Path = args.directory
    if not directory.is_dir():
        parser.error(f"not a directory: {directory}")

    files = find_media(directory)
    if not files:
        print(f"No .mp3 or .mp4 files found in {directory}")
        return 0

    failures = 0
    transcripts: list[Path] = []
    for i, path in enumerate(files, 1):
        out = summarize.transcript_path(path)
        prefix = f"[{i}/{len(files)}] {path.name}"
        if out.exists() and not args.overwrite:
            print(f"{prefix}: skipped ({out.name} exists)")
            transcripts.append(out)
            continue
        print(f"{prefix} -> {out.name}", flush=True)
        try:
            text = transcribe_file(path, args.model, args.gap, args.question_breaks)
            out.write_text(text, encoding="utf-8")
            transcripts.append(out)
        except Exception as exc:  # keep going with remaining files
            failures += 1
            print(f"  error: {exc}", file=sys.stderr)

    if args.summarize and transcripts:
        print("Summarizing transcripts...")
        failures += summarize.run_summaries(
            transcripts, args.summary_provider, args.summary_model, args.overwrite
        )

    if args.export:
        from transcribe import export  # lazy: export imports this module

        try:
            out = export.export(directory, args.export)
            print(f"Exported summaries -> {out}")
        except (export.ExportError, OSError) as exc:
            failures += 1
            print(f"error: export failed: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
