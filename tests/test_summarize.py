import sys
import types
from types import SimpleNamespace as NS

import anthropic
import httpx2
import openai
import pytest

from transcribe import cli
from transcribe.summarize import (
    PROVIDERS,
    Summary,
    find_transcripts,
    main,
    render_markdown,
    summary_path,
    transcript_path,
)

SAMPLE = Summary(
    summary="A host interviews an author\nabout a new book.",
    key_takeaways=[f"Takeaway {i}." for i in range(1, 7)],
)


class FakeClaude:
    """Stands in for anthropic.Anthropic(); records parse() calls."""

    def __init__(self, stop_reason="end_turn", parsed=SAMPLE, error=None):
        self.calls = []

        def parse(**kwargs):
            self.calls.append(kwargs)
            if error:
                raise error
            return NS(
                stop_reason=stop_reason,
                stop_details=NS(category="cyber"),
                parsed_output=parsed,
            )

        self.beta = NS(messages=NS(parse=parse))


class FakeOpenAI:
    """Stands in for openai.OpenAI(); records responses.parse() calls."""

    def __init__(self, status="completed", refusal=None, parsed=SAMPLE, error=None):
        self.calls = []

        def parse(**kwargs):
            self.calls.append(kwargs)
            if error:
                raise error
            content = [NS(type="refusal", refusal=refusal)] if refusal else []
            return NS(
                status=status,
                incomplete_details=NS(reason="max_output_tokens"),
                output=[NS(type="message", content=content)],
                output_parsed=None if refusal else parsed,
            )

        self.responses = NS(parse=parse)


def use(monkeypatch, provider, client):
    monkeypatch.setattr(PROVIDERS[provider], "make_client", lambda: client)
    return client


@pytest.fixture
def fake_claude(monkeypatch):
    return use(monkeypatch, "claude", FakeClaude())


@pytest.fixture
def fake_openai(monkeypatch):
    return use(monkeypatch, "openai", FakeOpenAI())


@pytest.fixture
def transcript(tmp_path):
    (tmp_path / "[TRANSCRIPTION] a.md").write_text("Hello there.")
    return tmp_path


def _request():
    return httpx2.Request("POST", "https://example.invalid")


def _response(status):
    return httpx2.Response(status, request=_request())


def test_paths(tmp_path):
    t = transcript_path(tmp_path / "interview.mp3")
    assert t.name == "[TRANSCRIPTION] interview.md"
    assert summary_path(t).name == "[SUMMARY] interview.md"


def test_find_transcripts(tmp_path):
    for name in [
        "[TRANSCRIPTION] b.md",
        "[TRANSCRIPTION] a.md",
        "[SUMMARY] a.md",
        "notes.md",
        "[TRANSCRIPTION] c.txt",
    ]:
        (tmp_path / name).write_text("x")
    assert [p.name for p in find_transcripts(tmp_path)] == [
        "[TRANSCRIPTION] a.md",
        "[TRANSCRIPTION] b.md",
    ]


def test_render_markdown():
    s = Summary(summary="One  para\ngraph.", key_takeaways=["- First.", " Second. "])
    assert render_markdown(s) == (
        "## Summary\n\nOne para graph.\n\n## Key Takeaways\n\n- First.\n- Second.\n"
    )


def test_render_markdown_caps_takeaways():
    s = Summary(summary="x", key_takeaways=[str(i) for i in range(15)])
    assert render_markdown(s).count("\n- ") == 10


# --- Claude ---------------------------------------------------------------


def test_claude_writes_summary(transcript, fake_claude):
    assert main([str(transcript)]) == 0
    out = (transcript / "[SUMMARY] a.md").read_text()
    assert out.startswith("## Summary\n\nA host interviews an author about a new book.")
    assert "## Key Takeaways\n\n- Takeaway 1.\n" in out
    call = fake_claude.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_format"] is Summary
    assert call["fallbacks"] == "default"
    assert "Hello there." in call["messages"][0]["content"]


def test_skips_existing_unless_overwrite(transcript, fake_claude):
    (transcript / "[SUMMARY] a.md").write_text("old")
    main([str(transcript)])
    assert (transcript / "[SUMMARY] a.md").read_text() == "old"
    assert fake_claude.calls == []
    main([str(transcript), "--overwrite"])
    assert (transcript / "[SUMMARY] a.md").read_text() != "old"


def test_claude_refusal_fails(transcript, monkeypatch):
    use(monkeypatch, "claude", FakeClaude(stop_reason="refusal"))
    assert main([str(transcript)]) == 1
    assert not (transcript / "[SUMMARY] a.md").exists()


def test_claude_auth_error_stops(transcript, monkeypatch, capsys):
    (transcript / "[TRANSCRIPTION] b.md").write_text("More.")
    err = anthropic.AuthenticationError("bad key", response=_response(401), body=None)
    client = use(monkeypatch, "claude", FakeClaude(error=err))
    assert main([str(transcript)]) == 1
    assert len(client.calls) == 1  # stopped after the first file
    assert "Set ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_empty_transcript_fails(tmp_path, fake_claude):
    (tmp_path / "[TRANSCRIPTION] a.md").write_text("  \n")
    assert main([str(tmp_path)]) == 1
    assert fake_claude.calls == []


# --- OpenAI ---------------------------------------------------------------


def test_openai_writes_summary(transcript, fake_openai, fake_claude):
    assert main([str(transcript), "--provider", "openai"]) == 0
    out = (transcript / "[SUMMARY] a.md").read_text()
    assert out == render_markdown(SAMPLE)
    call = fake_openai.calls[0]
    assert call["model"] == "gpt-6.2-sol"
    assert call["text_format"] is Summary
    assert "Hello there." in call["input"]
    assert fake_claude.calls == []


def test_openai_model_override(transcript, fake_openai):
    main([str(transcript), "--provider", "openai", "--model", "gpt-other"])
    assert fake_openai.calls[0]["model"] == "gpt-other"


@pytest.mark.parametrize(
    "fake",
    [FakeOpenAI(refusal="I can't help with that."), FakeOpenAI(status="incomplete")],
    ids=["refusal", "incomplete"],
)
def test_openai_bad_response_fails(transcript, monkeypatch, fake):
    use(monkeypatch, "openai", fake)
    assert main([str(transcript), "--provider", "openai"]) == 1
    assert not (transcript / "[SUMMARY] a.md").exists()


def test_openai_api_error_continues(transcript, monkeypatch, capsys):
    (transcript / "[TRANSCRIPTION] b.md").write_text("More.")
    err = openai.APIConnectionError(request=_request())
    client = use(monkeypatch, "openai", FakeOpenAI(error=err))
    assert main([str(transcript), "--provider", "openai"]) == 1
    assert len(client.calls) == 2  # kept going
    assert "OpenAI API error" in capsys.readouterr().err


def test_openai_auth_error_stops(transcript, monkeypatch, capsys):
    err = openai.AuthenticationError("bad key", response=_response(401), body=None)
    use(monkeypatch, "openai", FakeOpenAI(error=err))
    assert main([str(transcript), "--provider", "openai"]) == 1
    assert "Set OPENAI_API_KEY" in capsys.readouterr().err


def test_openai_missing_key(transcript, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main([str(transcript), "--provider", "openai"]) == 1
    assert "Set OPENAI_API_KEY" in capsys.readouterr().err


# --- transcribe --summarize -----------------------------------------------


@pytest.fixture
def fake_whisper(monkeypatch):
    def transcribe(path, **kwargs):
        return {"text": "Hi.", "segments": [{"start": 0, "end": 1, "text": "Hi."}]}

    monkeypatch.setitem(
        sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=transcribe)
    )


@pytest.mark.parametrize("provider", ["claude", "openai"])
def test_transcribe_with_summarize_flag(
    tmp_path, fake_whisper, fake_claude, fake_openai, provider
):
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.mp4").touch()
    args = [str(tmp_path), "--summarize", "--summary-provider", provider]
    assert cli.main(args) == 0
    assert (tmp_path / "[SUMMARY] a.md").exists()
    assert (tmp_path / "[SUMMARY] b.md").exists()
    used, unused = (
        (fake_claude, fake_openai)
        if provider == "claude"
        else (fake_openai, fake_claude)
    )
    assert len(used.calls) == 2
    assert unused.calls == []
