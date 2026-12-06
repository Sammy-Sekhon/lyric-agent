# Lyric Agent

An LLM agent that finds, syncs and translates the songs you listen to.

Type a song title and artist. A tool-calling agent finds the lyrics and a playable recording, lines them up in time, and translates the whole song in context into one of 39 languages. The lyrics then scroll with the music, original and translation side by side, so you can follow a song in a language you don't read.

ECE 553 (Generative AI) final project by **Sammy Sekhon** and **Yojan Gautam**.

> Status: academic prototype. It runs locally on your own computer (the server only listens on `127.0.0.1`), is not a hosted multi-user service, and is not affiliated with LRCLIB, YouTube, Microsoft or Google.

## Features

- **Find, play & translate.** From a title and artist, the agent searches [LRCLIB](https://lrclib.net) for lyrics and YouTube for a matching recording. It checks in the browser which videos really play, pairs a lyric record with a recording of the same length (within 2 s), and translates the full song. Playback uses YouTube's official embedded player; nothing is downloaded.
- **Your own audio file.** Pick an MP3/M4A/WAV file instead. Title and artist are read from the file's tags or name. The audio stays in your browser unless the app needs to listen to it (see below).
- **Timing by listening (optional).** When no timed lyrics exist, the app can listen to the song on your computer: Demucs isolates the vocals, Whisper (`large-v3-turbo`) transcribes them, and deterministic code aligns the lyrics to the heard words. The language model never writes a timestamp.
- **Context-aware translation into 39 languages and scripts.** These include Latin, Cyrillic, Greek, Arabic, Hebrew, Devanagari and other Indic scripts, Thai, Chinese, Japanese and Korean. Songs that mix languages (for example French and Spanish in one song) are translated as a whole. The server checks every translation before saving: every line exactly once, in order, in the right script.
- **Reading aids.**
  - *Explain this line*: a second agent explains slang, references and culture, optionally looking things up on Wikipedia.
  - *Romanized / transliterated* readings for non-Latin scripts.
  - *Word-by-word* highlighting timed from speech recognition.
  - A sync nudge (±0.25 s) for recordings that drift.
- **Library.** Saved translations are kept in a local SQLite database. You can search by title, artist or lyric text, re-link a translation to another YouTube video, or remove it.
- **Follow the Music app (macOS).** Translate whatever is playing in Apple's Music app and follow along with its playback position.
- **AI DJ (optional).** Pick several of your own audio files and describe a vibe. A set agent orders the songs and chooses each transition from options the planner has checked: beatmatched bass or harmony swaps, or echo-outs, with no two vocals overlapping. The set then plays in the browser with the lyrics handing off between songs.
- **Two model choices.** GPT-6 Luna on Azure (default) or Gemma 4 12B running offline through [Ollama](https://ollama.com).

## How it works

```
Browser (vanilla JS)            Local Python server (stdlib)            Models & services
─────────────────────           ──────────────────────────────          ─────────────────────
Stage: synced lyrics   ◄──────► 4 tool-calling agents:          ◄──────► GPT-6 Luna (Azure) or
YouTube IFrame player           • discovery & translation                Gemma 4 12B (Ollama)
Playback probe                  • explain a line                         LRCLIB (lyrics)
Web Audio DJ player             • romanization                           YouTube Data API v3
                                • DJ set                                 Wikipedia API
                                Server-side validators
                                        │
                                        ▼
                         On-device audio ML (optional)      SQLite library
                         Whisper · Demucs · beat tracking    (data/lyrics.sqlite3)
```

A typical discovery run, as the model calls the tools:

1. `search_lyrics(title, artist)` returns LRCLIB records, timed or plain.
2. `search_music_video(query, match_lyrics_record_id)` searches the artist's official channel first, then YouTube search. The browser tries each candidate, and videos that refuse to embed are hidden before the model sees them.
3. `select_recording(record, video)` keeps lyric timestamps only if the lengths differ by 2 s or less.
4. `validate_lyrics()` lets the model read every line as `{id, text}`.
5. `validate_translation(items)` checks the full translation: every id once, in order, in the target script.
6. `save_translation()` stores the server's validated copy.

If there are no usable timestamps, the agent can call `transcribe_audio` and `align_lyrics` (or `segment_transcript` when there are no lyrics at all).

The server enforces its rules in code, not in the prompt: the model can only pick IDs returned by its own searches, the number of searches is capped, and saves store the copy the server validated. When a rule rejects a call, the model receives the error as a tool result and corrects itself.

### Source map

| Path | What it is |
|---|---|
| `lyric_agent/server.py` | Loopback HTTP server, JSON routes, background jobs |
| `lyric_agent/agent.py` | Discovery/translation agent and its tools |
| `lyric_agent/explain.py`, `romanize.py` | Explain-a-line and romanization agents |
| `lyric_agent/providers.py` | LRCLIB, YouTube Data API, Wikipedia/Wikidata, Azure and Ollama clients |
| `lyric_agent/core.py` | LRC parsing, translation validation, SQLite library |
| `lyric_agent/settings.py` | Keys entered in the Settings window: validation and saving to `.env` |
| `lyric_agent/listen.py`, `align.py`, `words.py` | On-device listening, lyric alignment, word timing |
| `lyric_agent/music_app.py` | macOS Music app integration (AppleScript) |
| `lyric_agent/dj/` | AI DJ: analysis, planner, mixer, set agent, CLI |
| `static/` | Browser UI (no build step) |
| `tests/` | Python `unittest` and Node test suites |
| `AGENTS.md` | Detailed design notes and measurements |

## Installation

Requirements:

- Python 3.10 or newer.
- A current browser (Chrome, Safari, Firefox or Edge).
- macOS, Linux or Windows. The Music-app feature is macOS only.

```sh
git clone https://github.com/Sammy-Sekhon/lyric-agent.git
cd lyric-agent
python3 -m lyric_agent.server
```

The core app uses only the Python standard library, so no `pip install` is needed to start it. Open <http://127.0.0.1:8765/>.

### Add your keys in the app (easiest)

The first time you open the app, a **Settings** window appears; you can reopen it any time with the **Settings** button at the top right.

1. Paste your Azure endpoint, deployment name and API key, and your YouTube API key. Where to find each one is described below and in the window itself.
2. Click **Save & test**. The app saves the keys and tries each service once. It then says whether each key works, or what is wrong: for example a refused key, or a deployment name that doesn't exist at that endpoint.
3. That's it. No restart is needed.

The keys are written to a `.env` file in the app folder on your computer. Only you can read that file, and git ignores it. Keys are sent only to Azure and Google, and the app never shows a saved key again. To change one, paste the new key; to keep it, leave the box empty. You only need the YouTube key for "Find, play & translate". Without it you can still translate your own audio files.

### Or edit `.env` by hand

If you prefer, copy `.env.example` to `.env` and fill it in, then restart the server. The same file also holds the optional settings below.

| Setting | Needed for | How to get it |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_KEY` | Translation with GPT-6 Luna (default model) | Deploy the model in Azure AI Foundry, then copy the resource endpoint (`https://<resource>.openai.azure.com` or `…services.ai.azure.com`), the deployment name and a key |
| `YOUTUBE_API_KEY` | "Find, play & translate" | Google Cloud console → enable **YouTube Data API v3** → Credentials → API key (free quota: 10,000 units/day; one song uses roughly 100–300) |
| `LOCAL_MODEL`, `OLLAMA_URL` | Offline model option | Install [Ollama](https://ollama.com), then `ollama pull gemma4:12b` |
| `YOUTUBE_AUDIO_DOWNLOAD` | Letting the transcriber listen to a YouTube song | Leave at `0` unless you accept that downloading is outside YouTube's terms. Playback never needs it |

`.env` is ignored by git; never commit it. Settings you set before starting the server (environment variables) take priority over the file.

### Optional: on-device listening

This adds automatic lyric timing, transcription and word-by-word highlighting.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-audio.txt
```

The Whisper model (~1.6 GB) downloads on first use. yt-dlp is only used when `YOUTUBE_AUDIO_DOWNLOAD=1`, and it needs Deno or Node.

### Optional: AI DJ and vocal isolation

```sh
.venv/bin/pip install -r requirements-dj.txt
```

This installs PyTorch, Demucs, beat_this, librosa and pedalboard. Model weights download on first use. With this installed, the transcriber also separates the vocals before listening, which makes timing more accurate.

## Usage

Start the server:

```sh
python3 -m lyric_agent.server        # or .venv/bin/python -m lyric_agent.server
```

Then open <http://127.0.0.1:8765/>. On macOS you can double-click `Start Lyric Agent.command` instead; it uses `.venv` when present. Stop the server with Ctrl+C. If a status chip at the top is orange (for example Azure or YouTube), open **Settings** and add that key.

**Find, play & translate**

1. On the **Song** tab, enter a title, an artist and a target language.
2. Choose the model: GPT-6 Luna, or Gemma 4 12B on this computer.
3. Click **Find, play & translate**. The video appears as soon as the agent picks a recording, and the translation fills in when it has been validated and saved.
4. Watch every tool call live in the **Agent** tab.

**Your own audio file**

1. Under "Or use your own audio file", pick a file.
2. Check the title and artist, then click **Find matching lyrics**.
3. Pick the right LRCLIB record. "Synced to your file" records keep their timing; others are reading-only, or are timed by listening if that is installed.
4. Prepare the translation. Reopening a saved song later asks you to select the same file again; audio is never stored by the app.

**While a song plays**

- Click a line to jump to it; press Space to play or pause.
- **Both / Original / Translation** changes the view.
- ✦ on a line explains it.
- **Script / Romanized / Transliterated** adds a Latin reading under non-Latin lines.
- **Word by word** times individual words; this needs on-device listening.
- `[` and `]` nudge the sync by 0.25 s.

**Library:** search, reopen, link to another YouTube video, or remove saved translations.

**DJ:** on the **DJ** tab, add two or more of your own audio files, describe the set, and click **Plan & mix my set**. You can also use the command line:

```sh
.venv/bin/python -m lyric_agent.dj analyze SONG.mp3
.venv/bin/python -m lyric_agent.dj mix A.mp3 B.mp3            # writes a transition preview WAV
.venv/bin/python -m lyric_agent.dj set A.mp3 B.mp3 C.mp3 --render
```

## Tests

```sh
python3 -m unittest discover -s tests -v
node --test tests/*.test.mjs
```

Tests need no API keys or network access. A few DJ tests are skipped when the optional audio packages are not installed.

## Privacy and data

What leaves your computer:

- Song titles and artists go to LRCLIB.
- Search queries go to the YouTube Data API.
- Lyric text goes to the chosen language model (Azure). With the Ollama option it stays local.
- Video streams straight from YouTube into the embedded player.

What stays local:

- Audio files, vocal stems and transcripts. They are kept in temporary folders or under the ignored `data/` folder.
- The SQLite library (`data/lyrics.sqlite3`).
- Your keys, in `.env`, whether you typed them in Settings or in the file.

## Limitations

- Lyrics and timestamps come from LRCLIB's community data and may be missing or inaccurate. The app removes timing it cannot trust rather than inventing it.
- Some videos refuse to play when embedded on other sites. The app detects and skips them, but sometimes no playable upload exists.
- Speech recognition over loud music is weaker for low-resource languages, so some songs stay reading-only.
- Translation quality varies by language and model. Structural validation does not judge meaning; GPT-6 Luna is clearly stronger than the offline Gemma 4 12B.
- The AI DJ works only with your own audio files. Streaming services and the YouTube embed do not expose audio.

## Acknowledgements

LRCLIB, the YouTube Data API and IFrame Player API, the MediaWiki/Wikipedia and Wikidata APIs, faster-whisper / OpenAI Whisper, Demucs, beat_this, librosa, pyloudnorm, Spotify's pedalboard and Ollama.
