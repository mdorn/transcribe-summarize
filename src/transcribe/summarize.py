"""Summarize "[TRANSCRIPTION] *.md" files into "[SUMMARY] *.md" (Claude or OpenAI)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

TRANSCRIPT_PREFIX = "[TRANSCRIPTION] "
SUMMARY_PREFIX = "[SUMMARY] "
DEFAULT_PROVIDER = "claude"
MIN_TAKEAWAYS, MAX_TAKEAWAYS = 5, 10
MAX_OUTPUT_TOKENS = 16000

SYSTEM_PROMPT = f"""\
You summarize transcripts of recorded audio, usually interviews or conversations.

The transcript was produced by speech recognition. It has no speaker labels, and \
paragraph breaks only approximate changes of speaker, so infer who is speaking \
from context. It may contain mis-heard words; read through them rather than \
quoting them.

Return:
- summary: a single paragraph (no line breaks) that says who is talking, if \
names or roles are evident, and what the recording covers, including its main \
arguments or conclusions.
- key_takeaways: {MIN_TAKEAWAYS} to {MAX_TAKEAWAYS} takeaways, most important \
first. Each is one or two plain-prose sentences that stand on their own and are \
specific to this recording (concrete claims, facts, advice, or decisions), \
without bullet characters or Markdown."""


class Summary(BaseModel):
    summary: str
    key_takeaways: list[str]


class SummarizeError(Exception):
    """The provider did not return a usable summary for a transcript."""


class AuthError(Exception):
    """The provider rejected (or could not find) the API key."""

    def __init__(self, provider: str, env_var: str) -> None:
        super().__init__(f"{provider} authentication failed. Set {env_var}.")


def _user_content(text: str) -> str:
    return f"<transcript>\n{text}\n</transcript>"


# --- Claude ---------------------------------------------------------------


def _claude_client() -> Any:
    import anthropic

    return anthropic.Anthropic()


def _summarize_claude(text: str, model: str, client: Any) -> Summary:
    import anthropic

    try:
        response = client.beta.messages.parse(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _user_content(text)}],
            output_format=Summary,
        )
    except anthropic.AuthenticationError as exc:
        raise AuthError("Anthropic", "ANTHROPIC_API_KEY") from exc
    except anthropic.APIError as exc:
        raise SummarizeError(f"Anthropic API error: {exc}") from exc

    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise SummarizeError(f"Claude declined to summarize (category: {category})")
    if response.stop_reason == "max_tokens":
        raise SummarizeError("response was cut off (max_tokens)")
    if response.parsed_output is None:
        raise SummarizeError(f"no structured output (stop: {response.stop_reason})")
    return response.parsed_output


# --- OpenAI ---------------------------------------------------------------


def _openai_client() -> Any:
    import openai

    try:
        return openai.OpenAI()
    except openai.OpenAIError as exc:  # raised when OPENAI_API_KEY is missing
        raise AuthError("OpenAI", "OPENAI_API_KEY") from exc


def _openai_refusal(response: Any) -> str | None:
    for item in response.output or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return part.refusal
    return None


def _summarize_openai(text: str, model: str, client: Any) -> Summary:
    import openai

    try:
        response = client.responses.parse(
            model=model,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            instructions=SYSTEM_PROMPT,
            input=_user_content(text),
            text_format=Summary,
        )
    except openai.AuthenticationError as exc:
        raise AuthError("OpenAI", "OPENAI_API_KEY") from exc
    except openai.APIError as exc:
        raise SummarizeError(f"OpenAI API error: {exc}") from exc

    if refusal := _openai_refusal(response):
        raise SummarizeError(f"OpenAI declined to summarize: {refusal}")
    if response.status == "incomplete":
        reason = getattr(response.incomplete_details, "reason", None)
        raise SummarizeError(f"response was cut off ({reason})")
    if response.output_parsed is None:
        raise SummarizeError(f"no structured output (status: {response.status})")
    return response.output_parsed


# --- Provider registry ----------------------------------------------------


@dataclass
class Provider:
    default_model: str
    make_client: Callable[[], Any]
    summarize: Callable[[str, str, Any], Summary]


PROVIDERS: dict[str, Provider] = {
    "claude": Provider("claude-opus-5-5", _claude_client, _summarize_claude),
    "openai": Provider("gpt-6.2-sol", _openai_client, _summarize_openai),
}


# --- Paths and rendering --------------------------------------------------


def transcript_path(media_path: Path) -> Path:
    """`dir/interview.mp3` -> `dir/[TRANSCRIPTION] interview.md`."""
    return media_path.with_name(f"{TRANSCRIPT_PREFIX}{media_path.stem}.md")


def summary_path(transcript: Path) -> Path:
    """`dir/[TRANSCRIPTION] interview.md` -> `dir/[SUMMARY] interview.md`."""
    name = transcript.name.removeprefix(TRANSCRIPT_PREFIX)
    return transcript.with_name(f"{SUMMARY_PREFIX}{name}")


def find_transcripts(directory: Path) -> list[Path]:
    """Return "[TRANSCRIPTION] *.md" files directly inside `directory`, sorted."""
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.name.startswith(TRANSCRIPT_PREFIX)
        and p.suffix.lower() == ".md"
    )


def render_markdown(summary: Summary) -> str:
    takeaways = [t.strip().lstrip("-*• ").strip() for t in summary.key_takeaways]
    takeaways = [t for t in takeaways if t][:MAX_TAKEAWAYS]
    paragraph = " ".join(summary.summary.split())
    bullets = "\n".join(f"- {t}" for t in takeaways)
    return f"## Summary\n\n{paragraph}\n\n## Key Takeaways\n\n{bullets}\n"


# --- Orchestration --------------------------------------------------------


def summarize_text(
    text: str,
    provider: str = DEFAULT_PROVIDER,
    model: str | None = None,
    client: Any = None,
) -> Summary:
    """Ask `provider` for a summary paragraph and key takeaways of `text`."""
    if not text.strip():
        raise SummarizeError("transcript is empty")
    p = PROVIDERS[provider]
    return p.summarize(text, model or p.default_model, client or p.make_client())


def summarize_file(
    transcript: Path,
    provider: str = DEFAULT_PROVIDER,
    model: str | None = None,
    client: Any = None,
) -> Path:
    """Summarize one transcript file and write its "[SUMMARY] " file."""
    text = transcript.read_text(encoding="utf-8")
    summary = summarize_text(text, provider, model, client)
    if len(summary.key_takeaways) < MIN_TAKEAWAYS:
        print(
            f"  warning: only {len(summary.key_takeaways)} takeaways returned",
            file=sys.stderr,
        )
    out = summary_path(transcript)
    out.write_text(render_markdown(summary), encoding="utf-8")
    return out


def run_summaries(
    transcripts: list[Path],
    provider: str = DEFAULT_PROVIDER,
    model: str | None = None,
    overwrite: bool = False,
) -> int:
    """Summarize each transcript; return the number of failures."""
    failures = 0
    client = None
    for i, transcript in enumerate(transcripts, 1):
        out = summary_path(transcript)
        prefix = f"[{i}/{len(transcripts)}] {transcript.name}"
        if out.exists() and not overwrite:
            print(f"{prefix}: skipped ({out.name} exists)")
            continue
        print(f"{prefix} -> {out.name}", flush=True)
        try:
            client = client or PROVIDERS[provider].make_client()
            summarize_file(transcript, provider, model, client)
        except AuthError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return failures + len(transcripts) - i + 1
        except (SummarizeError, OSError) as exc:
            failures += 1
            print(f"  error: {exc}", file=sys.stderr)
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="summarize",
        description=(
            f'Summarize "{TRANSCRIPT_PREFIX}*.md" files in a directory with Claude '
            f'or OpenAI, writing "{SUMMARY_PREFIX}*.md" files.'
        ),
    )
    parser.add_argument("directory", type=Path, help="directory containing transcripts")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help=f"model provider (default: {DEFAULT_PROVIDER})",
    )
    defaults = ", ".join(f"{k}: {v.default_model}" for k, v in PROVIDERS.items())
    parser.add_argument("--model", help=f"model ID (defaults: {defaults})")
    parser.add_argument(
        "--overwrite", action="store_true", help="re-summarize if summary exists"
    )
    args = parser.parse_args(argv)

    if not args.directory.is_dir():
        parser.error(f"not a directory: {args.directory}")

    transcripts = find_transcripts(args.directory)
    if not transcripts:
        print(f'No "{TRANSCRIPT_PREFIX}*.md" files found in {args.directory}')
        return 0
    failures = run_summaries(transcripts, args.provider, args.model, args.overwrite)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
