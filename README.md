# transcribe

A small command-line toolkit for turning a folder of recordings (interviews,
podcasts, meetings) into readable notes, all running from one directory:

1. **`transcribe`** runs each `.mp3` / `.mp4` through
   [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)
   on Apple Silicon and writes a Markdown transcript, starting a new paragraph at
   pauses and after questions (usually where the speaker changes).
2. **`summarize`** sends each transcript to Claude (default) or OpenAI and writes
   a one-paragraph summary plus 5–10 key takeaways.
3. **`export`** combines every summary in the folder, oldest recording first, into
   a single HTML or PDF document.

For a recording named `interview.mp3`, the folder ends up with:

```
interview.mp3
[TRANSCRIPTION] interview.md
[SUMMARY] interview.md
[EXPORT] <folder name>.pdf      # one file for the whole folder
```

## Requirements

- An Apple Silicon Mac (mlx-whisper uses Apple's MLX framework)
- [uv](https://docs.astral.sh/uv/) (Python 3.14 is installed automatically)
- `ffmpeg` for audio decoding: `brew install ffmpeg`
- For summaries, an API key: `ANTHROPIC_API_KEY` (Claude) or `OPENAI_API_KEY`
- For PDF export, Pango: `brew install pango`

```sh
uv sync
```

The first transcription downloads the Whisper model (about 1.6 GB) from
Hugging Face.

## Usage

### Transcribe

```sh
uv run transcribe ~/Recordings/interviews
```

Existing transcripts are skipped unless you pass `--overwrite`. Paragraph breaks
can be tuned:

```sh
uv run transcribe ~/Recordings/interviews --gap 1.2            # longer pause per break
uv run transcribe ~/Recordings/interviews --no-question-breaks # don't break after "?"
uv run transcribe ~/Recordings/interviews --model mlx-community/whisper-large-v3-mlx
```

The transcripts have no speaker names. Paragraph breaks only approximate
changes of speaker.

### Summarize

```sh
export ANTHROPIC_API_KEY=...
uv run summarize ~/Recordings/interviews

export OPENAI_API_KEY=...
uv run summarize ~/Recordings/interviews --provider openai
uv run summarize ~/Recordings/interviews --provider openai --model gpt-other
```

Each `[SUMMARY]` file looks like this:

```markdown
## Summary

A single paragraph describing who is talking and what the recording covers.

## Key Takeaways

- First takeaway.
- Second takeaway.
```

Default models are `claude-opus-5-5` (Claude) and `gpt-6.2-sol` (OpenAI).
Existing summaries are skipped unless you pass `--overwrite`.

### Export

```sh
uv run export ~/Recordings/interviews --format html
uv run export ~/Recordings/interviews --format pdf
uv run export ~/Recordings/interviews --format pdf --output ~/Desktop/interviews.pdf
```

Entries are ordered by each audio file's modification date and headed with its
filename. If an audio file has been deleted, the summary's own date is used. In
the PDF, each recording starts on a new page.

### All at once

```sh
uv run transcribe ~/Recordings/interviews --summarize --export pdf
uv run transcribe ~/Recordings/interviews --summarize --summary-provider openai
```

`--export` requires `--summarize`.

Run any command with `--help` to see all options.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format .
```
