import sys
import types

import pytest

from transcribe.cli import (
    find_media,
    main,
    segments_to_paragraphs,
    words_to_paragraphs,
)


def w(word, start, end):
    return {"word": word, "start": start, "end": end, "probability": 1.0}


INTERVIEW_WORDS = [
    w(" Welcome", 0.0, 0.4),
    w(" to", 0.4, 0.5),
    w(" the", 0.5, 0.6),
    w(" show.", 0.6, 1.0),
    w(" Glad", 2.0, 2.3),  # 1.0s pause -> new paragraph
    w(" to", 2.3, 2.4),
    w(" be", 2.4, 2.5),
    w(" here.", 2.5, 2.9),
]


@pytest.fixture
def fake_whisper(monkeypatch):
    calls = []

    def transcribe(path, **kwargs):
        calls.append((path, kwargs))
        return {
            "text": "Welcome to the show. Glad to be here.",
            "segments": [{"start": 0.0, "end": 2.9, "words": INTERVIEW_WORDS}],
        }

    monkeypatch.setitem(
        sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe)
    )
    return calls


def test_find_media(tmp_path):
    for name in ["b.mp3", "a.MP4", "c.wav", "notes.txt"]:
        (tmp_path / name).touch()
    (tmp_path / "sub.mp3").mkdir()
    assert [p.name for p in find_media(tmp_path)] == ["a.MP4", "b.mp3"]


def test_segments_to_paragraphs_fallback():
    segs = [
        {"start": 0.0, "end": 1.0, "text": " One."},
        {"start": 1.2, "end": 2.0, "text": " Two."},
        {"start": 5.0, "end": 6.0, "text": " Three."},
        {"start": 6.1, "end": 6.5, "text": "  "},
    ]
    assert segments_to_paragraphs(segs) == ["One. Two.", "Three."]


def test_words_split_on_gap():
    assert words_to_paragraphs(INTERVIEW_WORDS, gap=0.8) == [
        "Welcome to the show.",
        "Glad to be here.",
    ]


def test_words_no_split_below_gap():
    assert words_to_paragraphs(INTERVIEW_WORDS, gap=1.5) == [
        "Welcome to the show. Glad to be here."
    ]


def test_words_split_after_question():
    words = [w(" Why?", 0.0, 0.3), w(" Because.", 0.4, 0.8)]
    assert words_to_paragraphs(words) == ["Why?", "Because."]
    assert words_to_paragraphs(words, question_breaks=False) == ["Why? Because."]


def test_main_writes_markdown(tmp_path, fake_whisper):
    (tmp_path / "interview.mp3").touch()
    (tmp_path / "talk.mp4").touch()
    assert main([str(tmp_path)]) == 0
    assert (
        tmp_path / "[TRANSCRIPTION] interview.md"
    ).read_text() == "Welcome to the show.\n\nGlad to be here.\n"
    assert (tmp_path / "[TRANSCRIPTION] talk.md").exists()
    assert len(fake_whisper) == 2
    assert all(kw["word_timestamps"] is True for _, kw in fake_whisper)


def test_main_gap_flag(tmp_path, fake_whisper):
    (tmp_path / "a.mp3").touch()
    main([str(tmp_path), "--gap", "2"])
    assert (
        tmp_path / "[TRANSCRIPTION] a.md"
    ).read_text() == "Welcome to the show. Glad to be here.\n"


def test_main_no_question_breaks_flag(tmp_path, monkeypatch):
    def transcribe(path, **kwargs):
        words = [w(" Why?", 0.0, 0.3), w(" Because.", 0.4, 0.8)]
        return {"text": "", "segments": [{"words": words}]}

    monkeypatch.setitem(
        sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe)
    )
    (tmp_path / "a.mp3").touch()
    main([str(tmp_path), "--no-question-breaks"])
    assert (tmp_path / "[TRANSCRIPTION] a.md").read_text() == "Why? Because.\n"


def test_main_skips_existing_unless_overwrite(tmp_path, fake_whisper):
    (tmp_path / "a.mp3").touch()
    (tmp_path / "[TRANSCRIPTION] a.md").write_text("old")
    main([str(tmp_path)])
    assert (tmp_path / "[TRANSCRIPTION] a.md").read_text() == "old"
    main([str(tmp_path), "--overwrite"])
    assert (tmp_path / "[TRANSCRIPTION] a.md").read_text() != "old"


def test_main_bad_directory(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "missing")])
    assert exc.value.code != 0
