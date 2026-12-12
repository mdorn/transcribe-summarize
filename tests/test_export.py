import os
import sys
import types
from types import SimpleNamespace as NS

import pytest

from transcribe import cli
from transcribe.export import (
    ExportError,
    _load_weasyprint,
    collect_entries,
    export,
    main,
    source_media,
)
from transcribe.summarize import PROVIDERS, Summary

SUMMARY_MD = """## Summary

About {name}.

## Key Takeaways

- First point about {name}.
- Second point.
"""

BASE = 1_700_000_000  # fixed epoch so mtimes are deterministic


def add_recording(directory, name, mtime, ext=".mp3", audio=True):
    """Create `[SUMMARY] name.md` (and `name.ext`), with the audio at `mtime`."""
    summary = directory / f"[SUMMARY] {name}.md"
    summary.write_text(SUMMARY_MD.format(name=name))
    os.utime(summary, (BASE + 999, BASE + 999))  # summaries all "newer"
    if audio:
        media = directory / f"{name}{ext}"
        media.touch()
        os.utime(media, (BASE + mtime, BASE + mtime))
    return summary


@pytest.fixture
def recordings(tmp_path):
    # Alphabetical order is a, b, c; recording order is c, a, b.
    add_recording(tmp_path, "a", 20)
    add_recording(tmp_path, "b", 30, ext=".MP4")
    add_recording(tmp_path, "c", 10)
    return tmp_path


def test_source_media(tmp_path):
    s = add_recording(tmp_path, "talk", 0, ext=".MP3")
    (tmp_path / "talk.wav").touch()
    (tmp_path / "talk2.mp3").touch()
    media = source_media(s)
    assert media is not None and media.name == "talk.MP3"
    orphan = add_recording(tmp_path, "gone", 0, audio=False)
    assert source_media(orphan) is None


def test_entries_sorted_by_audio_mtime(recordings):
    assert [e.title for e in collect_entries(recordings)] == ["c.mp3", "a.mp3", "b.MP4"]


def test_missing_audio_falls_back_to_summary_time(recordings):
    orphan = add_recording(recordings, "orphan", 0, audio=False)
    os.utime(orphan, (BASE + 25, BASE + 25))  # between a (20) and b (30)
    titles = [e.title for e in collect_entries(recordings)]
    assert titles == ["c.mp3", "a.mp3", "orphan", "b.MP4"]


def test_html_export(recordings):
    out = export(recordings, "html")
    assert out.name == f"[EXPORT] {recordings.name}.html"
    page = out.read_text()
    positions = [page.index(f"<h2>{t}</h2>") for t in ("c.mp3", "a.mp3", "b.MP4")]
    assert positions == sorted(positions)
    assert page.count("<h3>Summary</h3>") == 3
    assert page.count("<h3>Key Takeaways</h3>") == 3
    assert "<li>First point about a.</li>" in page
    assert "<h2>Summary</h2>" not in page
    assert "3 recordings" in page


def test_html_escapes_titles(tmp_path):
    add_recording(tmp_path, "Q&A <live>", 0)
    page = export(tmp_path, "html").read_text()
    assert "<h2>Q&amp;A &lt;live&gt;.mp3</h2>" in page


def test_output_override(recordings, tmp_path_factory):
    target = tmp_path_factory.mktemp("out") / "all.html"
    assert main([str(recordings), "--format", "html", "--output", str(target)]) == 0
    assert target.exists()
    assert not list(recordings.glob("[[]EXPORT[]]*"))


def test_empty_directory(tmp_path, capsys):
    assert main([str(tmp_path), "--format", "html"]) == 1
    assert "no " in capsys.readouterr().err
    with pytest.raises(ExportError):
        export(tmp_path, "html")


def test_pdf_export(recordings):
    try:
        _load_weasyprint()
    except ExportError as exc:
        pytest.skip(str(exc))
    out = export(recordings, "pdf")
    assert out.name == f"[EXPORT] {recordings.name}.pdf"
    assert out.read_bytes().startswith(b"%PDF")


# --- transcribe --export --------------------------------------------------


def test_transcribe_export_requires_summarize(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(tmp_path), "--export", "html"])
    assert exc.value.code == 2


def test_transcribe_summarize_export(tmp_path, monkeypatch):
    def transcribe(path, **kwargs):
        return {"text": "Hi.", "segments": [{"start": 0, "end": 1, "text": "Hi."}]}

    monkeypatch.setitem(
        sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe)
    )
    parsed = Summary(summary="S.", key_takeaways=[f"T{i}." for i in range(5)])
    fake = NS(
        beta=NS(
            messages=NS(
                parse=lambda **kw: NS(
                    stop_reason="end_turn", stop_details=None, parsed_output=parsed
                )
            )
        )
    )
    monkeypatch.setattr(PROVIDERS["claude"], "make_client", lambda: fake)
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.mp3").touch()

    assert cli.main([str(tmp_path), "--summarize", "--export", "html"]) == 0
    page = (tmp_path / f"[EXPORT] {tmp_path.name}.html").read_text()
    assert "<h2>a.mp3</h2>" in page and "<h2>b.mp3</h2>" in page
