# Lyric Agent — agent handoff

Last updated: 2026-11-17. ECE 553 Generative AI final project.

## User intent and current scope

Build a real lyric-translation application with an LLM agent at the center. The agent must call tools, not just make one translation request. Current playback uses user-selected audio files, not Apple Music or Spotify. Apple required a paid developer membership, and the user chose local audio to avoid it. The user explicitly requested app code plus handoff notes in GitHub, with no README for now. Do not add one unless requested.

Use the user's Azure GPT-6 Luna deployment, configured locally in `.env`. Do not silently substitute another model or use a demo/simulated translation or playback fallback. Long-term interest: open-source model quantization, mobile deployment, and possibly a low-cost commercial app. Those are future goals, not implemented capabilities.

## Run and configure

Python 3.10+; Python standard library only. A current browser with HTML audio support is needed. Node is used only for JavaScript tests.

```sh
cp .env.example .env
# Fill in Azure endpoint, deployment name, and API key locally.
python3 -m lyric_agent.server
```

Open `http://127.0.0.1:8765/`. The server binds only to loopback. Stop the previous instance before restarting. `Start Lyric Agent.command` is a macOS launcher. If the site is unreachable, check whether the Python server stopped before changing application code. Agent-run shell processes have stopped between chat turns; the user can run the launcher in their own terminal for an ongoing session. Do not claim a long-lived service is installed.

`.env` is ignored. A fresh checkout does not include Azure credentials, music, or the SQLite database. The app creates `data/lyrics.sqlite3` on startup. Prior local saved translations must be preserved; do not reset/delete the existing database during development.

## User workflow

1. Select an audio file (up to 200 MB / two hours; decoding depends on browser codec support).
2. Enter title and artist. The filename seeds the title, but embedded ID3 metadata is not read.
3. Find lyrics and explicitly select the correct LRCLIB recording.
4. Choose one of 39 language/script options and prepare with the agent.
5. Play/pause/seek actual audio and read original/translated lines.
6. Reopen a saved translation and reselect the exact same audio file to restore its link.

Audio is held in a browser object URL and never uploaded or stored by the app. SHA-256 of the file bytes binds an artifact to that audio; changing tags also changes this fingerprint. Replacing audio revokes the previous object URL. Reloading requires selecting the file again. Protected Apple Music downloads are not ordinary playable audio files.

## Architecture and source map

- `lyric_agent/server.py`: loopback HTTP/static server, same-origin checks, JSON routes, two-worker bounded preparation jobs, environment loading.
- `lyric_agent/providers.py`: LRCLIB retrieval and Azure v1 Chat Completions adapter. Azure tool calling uses `reasoning_effort=none`, no mock/model fallback.
- `lyric_agent/agent.py`: bounded ten-turn tool loop, model/tool event trace, full-song semantic translation prompt. Tool sequence: `fetch_lyrics`, `validate_lyrics`, `validate_translation`, `save_translation`. Saves only the exact successfully validated translations. All source line IDs must occur once in order.
- `lyric_agent/core.py`: LRC parsing, stable line IDs, blank-marker gaps, structural translation validation, SQLite artifact storage/cache identities. Original four-line sample constants exist for tests, not a simulated UI mode.
- `lyric_agent/local_audio.py`: validates browser metadata/fingerprint and rechecks fetched lyric records. Explicitly confirmed metadata mismatches become untimed translations, with all timestamps stripped server-side.
- `lyric_agent/matching.py`: strict title/artist normalization and duration matching (within two seconds) for synchronized use. Unicode combining marks must be preserved, especially for Indic scripts.
- `lyric_agent/languages.py`: shared target-language catalog returned by status route. Punjabi includes Gurmukhi (`pa-Guru`) and Shahmukhi (`pa-Arab`). Prompt requests native script and handles code-switching. UI uses `dir=auto` and language tags.
- `static/music-player.mjs`: real HTMLAudioElement playback and file fingerprinting. No synthetic clock. Highlighting requires matching local-file identity and timestamp bounds.
- `static/app.js`, `static/index.html`, `static/style.css`: vanilla JavaScript interface, playback, lyric search/selection, language choice, job polling, saved library, bilingual reader. No frontend build process.
- `lyric_agent/apple_music.py` and `tests/test_apple.py`: retained optional legacy Apple adapter/tests. No active Apple UI/routes. Not needed for current playback; do not reintroduce Apple credentials as a requirement.

Routes: GET `/api/status`, `/api/library`, `/api/library/{id}`, `/api/jobs/{id}`; POST `/api/lyrics` with track metadata, POST `/api/prepare` with `record_id`, `target`, `track`, and optional boolean `allow_mismatch`. Local POSTs require `X-Lyric-Agent: 1`.

Data flow: audio stays in browser; title/artist searches go through local server to LRCLIB; lyric text and selected metadata go to Azure; original lines, translations, timing, model/prompt/source provenance, and audio fingerprint go to SQLite. Private keys/API keys and audio bytes never go into GitHub.

## Latest bug fix: lyric search appeared empty

The old UI filtered out all results unless exact normalized title, artist credit, and duration matched. This concealed valid provider results for downloaded audio, varied artist credits, and different versions.

Current behavior:

- Structured title+artist search first. If empty, retry a keyword query, then title-only, removing common filename/video decorations. Requests are sequential, with a short delay between fallback calls. HTTP/provider errors remain explicit, not disguised as empty results.
- Display all usable noninstrumental candidates, including mismatches, with artist, album, duration, and mismatch reasons. Never silently select an alternate song.
- Strict compatible candidates can use provider timing. Selecting a mismatch explicitly permits reading-only translation (`allow_mismatch`); `LocalLyrics` strips synced lyrics and derives plain text from LRC if needed. Mismatches must never drive highlighting.
- The server fetches/rechecks the selected record during the agent tool loop. Do not fix search by blindly trusting client assertions or retaining timestamps for alternate recordings.

## Verification already performed

Most recent suite: 30 Python tests + seven Node tests (37 total), passing.

```sh
python3 -m unittest discover -s tests -v
node --test tests/player.test.mjs
node --input-type=module --check < static/app.js
```

Tests cover LRC boundaries/gaps/offsets, missing/reordered/duplicate IDs, exact validated-save enforcement, provider error handling, search fallback, Unicode persistence, Punjabi combining marks, file identity, player controls/cleanup, mismatch rejection and confirmed untimed fallback, and legacy Apple token signatures.

Live Azure checks translated the original four-line project sample into both Punjabi scripts and completed all four tools. Those checks used temporary databases, not user data. This verifies API/tool completion and script output, not fluent-speaker semantic evaluation. No guarantee of equal quality across all language options.

Browser checks loaded/played a generated five-second WAV as a test input. Real LRCLIB searches returned candidates for `Tití me preguntó` / `Bad Bunny` and `295` / `Sidhu Moose Wala`. The repaired browser UI visibly showed Punjabi-song candidates despite deliberately mismatched audio duration and enabled preparation after explicit selection. No actual user song was paired with the generated WAV for timed playback, and no claim of full-song alignment verification should be made.

## Known limitations and next steps

- Community lyrics/timestamps may be missing or inaccurate. Segment ends are inferred. No automatic transcription, forced alignment, timing correction, or manual LRC import yet.
- Exact metadata matching is conservative. Untimed fallback is intentional; do not invent timestamps. Manually review source versions and language quality.
- Structural validation does not judge semantic fidelity or correct target script. Future evals should measure retrieval/timing coverage, manually measured timing error, fluent-reader fidelity, latency, tokens, and tool completion.
- Search does not use automatic embedded audio tags. Supporting tag extraction, manual lyric/LRC input, and optional offset control would improve usability.
- Browser hashing reads full file bytes (200 MB cap). No persistent audio storage or cloud hosting is configured.
- App is a local academic prototype, not an authenticated multiuser deployment. Maintain loopback restrictions and untrusted-lyric handling unless deliberately redesigning that boundary.
- Future mobile/commercial work needs separate licensing and model/runtime decisions. No license choice is implied by this initial private repository.

## Repository hygiene

No README was requested. `.env`, keys, SQLite/data files, audio, screenshots, caches, local setup docs, and generated presentation artifacts must remain untracked. `.env.example` must contain placeholders only. Use explicit file staging and inspect staged paths before pushing. Never print the real `.env` or include credentials in notes, commits, logs, screenshots, or GitHub requests.
