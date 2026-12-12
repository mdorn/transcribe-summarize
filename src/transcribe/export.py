"""Combine "[SUMMARY] *.md" files into one HTML or PDF document."""

from __future__ import annotations

import argparse
import html
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import markdown

from transcribe.cli import MEDIA_EXTENSIONS
from transcribe.summarize import SUMMARY_PREFIX

EXPORT_PREFIX = "[EXPORT] "
FORMATS = ("html", "pdf")
# Where Homebrew puts Pango & co. on Apple Silicon and Intel Macs.
HOMEBREW_LIB_DIRS = ("/opt/homebrew/lib", "/usr/local/lib")

CSS = """
:root { color-scheme: light; }
body {
  font-family: Georgia, "Times New Roman", serif;
  line-height: 1.55; color: #1d1d1f;
  max-width: 46rem; margin: 2.5rem auto; padding: 0 1.25rem;
}
h1 { font-size: 1.9rem; margin: 0 0 .25rem; }
.count { color: #6e6e73; margin: 0 0 2.5rem; }
section { padding-top: 1.5rem; border-top: 1px solid #d2d2d7; margin-top: 2rem; }
h2 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 1.3rem; margin: 0; word-break: break-word;
}
.date { color: #6e6e73; font-size: .9rem; margin: .2rem 0 1rem; }
h3 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 1rem; text-transform: uppercase; letter-spacing: .04em;
  color: #48484a; margin: 1.4rem 0 .4rem;
}
ul { padding-left: 1.3rem; }
li { margin: .35rem 0; }
@page {
  size: letter; margin: 2cm 2cm 2.2cm;
  @bottom-center {
    content: counter(page) " / " counter(pages);
    font-size: 9pt; color: #6e6e73;
  }
}
@media print {
  body { margin: 0; max-width: none; padding: 0; }
  section { border-top: none; margin-top: 0; padding-top: 0; break-before: page; }
  section:first-of-type { break-before: auto; }
}
"""


class ExportError(Exception):
    """Nothing to export, or the output could not be produced."""


@dataclass
class Entry:
    title: str
    timestamp: float
    markdown: str


def find_summaries(directory: Path) -> list[Path]:
    """Return "[SUMMARY] *.md" files directly inside `directory`."""
    return [
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.name.startswith(SUMMARY_PREFIX)
        and p.suffix.lower() == ".md"
    ]


def source_media(summary: Path) -> Path | None:
    """`[SUMMARY] interview.md` -> the `interview.mp3`/`.mp4` beside it, if any."""
    stem = summary.name.removeprefix(SUMMARY_PREFIX).removesuffix(summary.suffix)
    matches = sorted(
        p
        for p in summary.parent.iterdir()
        if p.is_file() and p.stem == stem and p.suffix.lower() in MEDIA_EXTENSIONS
    )
    return matches[0] if matches else None


def collect_entries(directory: Path) -> list[Entry]:
    """Read every summary, sorted oldest to newest by its recording's mtime."""
    entries = []
    for summary in find_summaries(directory):
        media = source_media(summary)
        source = media or summary
        title = media.name if media else summary.stem.removeprefix(SUMMARY_PREFIX)
        text = summary.read_text(encoding="utf-8")
        entries.append(Entry(title, source.stat().st_mtime, text))
    return sorted(entries, key=lambda e: (e.timestamp, e.title))


def _entry_html(entry: Entry) -> str:
    # Nest the summary's "## Summary" / "## Key Takeaways" under the filename.
    body_md = re.sub(
        r"^(#{1,6}) ",
        lambda m: "#" * min(6, max(3, len(m.group(1)) + 1)) + " ",
        entry.markdown,
        flags=re.MULTILINE,
    )
    body = markdown.markdown(body_md)
    date = datetime.fromtimestamp(entry.timestamp).strftime("%Y-%m-%d %H:%M")
    return (
        "<section>\n"
        f"<h2>{html.escape(entry.title)}</h2>\n"
        f'<p class="date">{date}</p>\n'
        f"{body}\n"
        "</section>"
    )


def render_html(entries: list[Entry], heading: str) -> str:
    count = f"{len(entries)} recording{'s' if len(entries) != 1 else ''}"
    sections = "\n".join(_entry_html(e) for e in entries)
    title = html.escape(heading)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
        f'<h1>{title}</h1>\n<p class="count">{count}</p>\n'
        f"{sections}\n</body>\n</html>\n"
    )


def _load_weasyprint():
    """Import WeasyPrint, helping it find Homebrew's Pango on macOS."""
    if sys.platform == "darwin":
        dirs = [d for d in HOMEBREW_LIB_DIRS if os.path.isdir(d)]
        existing = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH")
        if existing:
            dirs.append(existing)
        if dirs:
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(dirs)
    try:
        import weasyprint
    except OSError as exc:
        raise ExportError(
            "PDF export needs the Pango library (macOS: `brew install pango`). "
            f"WeasyPrint could not load it: {exc}"
        ) from exc
    return weasyprint


def default_output(directory: Path, fmt: str) -> Path:
    name = directory.resolve().name or "export"
    return directory / f"{EXPORT_PREFIX}{name}.{fmt}"


def export(directory: Path, fmt: str, output: Path | None = None) -> Path:
    """Write all summaries in `directory` to one HTML or PDF file."""
    if fmt not in FORMATS:
        raise ExportError(f"unknown format: {fmt}")
    entries = collect_entries(directory)
    if not entries:
        raise ExportError(f'no "{SUMMARY_PREFIX}*.md" files found in {directory}')
    out = output or default_output(directory, fmt)
    page = render_html(entries, directory.resolve().name or "Summaries")
    if fmt == "html":
        out.write_text(page, encoding="utf-8")
    else:
        _load_weasyprint().HTML(string=page).write_pdf(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="export",
        description=(
            f'Combine the "{SUMMARY_PREFIX}*.md" files in a directory, oldest '
            "recording first, into one HTML or PDF file."
        ),
    )
    parser.add_argument("directory", type=Path, help="directory containing summaries")
    parser.add_argument("--format", choices=FORMATS, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help=f'output file (default: "<directory>/{EXPORT_PREFIX}<name>.<format>")',
    )
    args = parser.parse_args(argv)

    if not args.directory.is_dir():
        parser.error(f"not a directory: {args.directory}")
    try:
        out = export(args.directory, args.format, args.output)
    except (ExportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Exported {len(find_summaries(args.directory))} summaries -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
