# Lyric Agent — agent handoff

Last updated: 2026-11-17 (YouTube discovery added). ECE 553 Generative AI final project.

## User intent and current scope

Build a real lyric-translation application with an LLM agent at the center. The agent must call tools, not just make one translation request. Apple Music/Spotify were dropped (Apple requires a paid developer membership). Two playback paths now exist:

1. **Agent discovery (default):** the user types title + artist; the agent searches LRCLIB and YouTube itself, pairs a lyric record with a duration-matched embeddable recording, and translates. Playback uses YouTube's official IFrame Player API (privacy-enhanced `youtube-nocookie.com` host). Nothing is downloaded.
2. **Own audio file (fallback, unchanged):** the original local-file workflow, under "Or use your own audio file".

The user chose "embed first; yt-dlp download only later if raw audio is needed for alignment." Do not add yt-dlp/downloading without the user asking: it breaks YouTube's terms and the user has long-term commercial interest. The user explicitly requested app code plus handoff notes in GitHub, with no README for now. Do not add one unless requested.

Use the user's Azure GPT-6 Luna deployment, configured locally in `.env`. Do not silently substitute another model or use a demo/simulated translation or playback fallback. Long-term interest: open-source model quantization, mobile deployment, and possibly a low-cost commercial app. Those are future goals, not implemented capabilities.

## Run and configure

Python 3.10+; Python standard library only. Song discovery also needs a free YouTube Data API v3 key (`YOUTUBE_API_KEY` in `.env`; Google Cloud console > enable "YouTube Data API v3" > Credentials > API key). Each discovery uses ~1–3 searches at 101 quota units each against a 10,000/day free quota. A current browser with HTML audio support is needed. Node is used only for JavaScript tests.

```sh
cp .env.example .env
# Fill in Azure endpoint, deployment name, API key, and YOUTUBE_API_KEY locally.
python3 -m lyric_agent.server
```

Open `http://127.0.0.1:8765/`. The server binds only to loopback. Stop the previous instance before restarting. `Start Lyric Agent.command` is a macOS launcher. If the site is unreachable, check whether the Python server stopped before changing application code. Agent-run shell processes have stopped between chat turns; the user can run the launcher in their own terminal for an ongoing session. Do not claim a long-lived service is installed.

`.env` is ignored. A fresh checkout does not include Azure credentials, music, or the SQLite database. The app creates `data/lyrics.sqlite3` on startup. Prior local saved translations must be preserved; do not reset/delete the existing database during development.

## User workflow

Agent discovery: enter title, artist, language → "Find, play & translate". The YouTube player appears as soon as the agent selects a recording; the translation fills in when saved. Saved YouTube translations reopen and reload their video from the library.

Own audio file:

1. Select an audio file (up to 200 MB / two hours; decoding depends on browser codec support).
2. Enter title and artist. The filename seeds the title, but embedded ID3 metadata is not read.
3. Find lyrics and explicitly select the correct LRCLIB recording.
4. Choose one of 39 language/script options and prepare with the agent.
5. Play/pause/seek actual audio and read original/translated lines.
6. Reopen a saved translation and reselect the exact same audio file to restore its link.

Audio is held in a browser object URL and never uploaded or stored by the app. SHA-256 of the file bytes binds an artifact to that audio; changing tags also changes this fingerprint. Replacing audio revokes the previous object URL. Reloading requires selecting the file again. Protected Apple Music downloads are not ordinary playable audio files.

## Architecture and source map

- `lyric_agent/server.py`: loopback HTTP/static server, same-origin checks, JSON routes, two-worker bounded preparation jobs, environment loading.
- `lyric_agent/providers.py`: LRCLIB retrieval, YouTube Data API search (`search.list` + `videos.list` for durations/embeddable/live status; filters unembeddable, live and >2 h videos; flags `Artist - Topic` channels), and Azure v1 Chat Completions adapter. Azure tool calling uses `reasoning_effort=none`, no mock/model fallback.
- `lyric_agent/agent.py`: one bounded tool loop, two modes. `run()` (own audio, 10 turns): `fetch_lyrics`, `validate_lyrics`, `validate_translation`, `save_translation`. `discover()` (16 turns, 300 s): `search_lyrics`, `search_music_video`, `select_recording`, then the same validate/save tools. Server-enforced guards: only IDs returned by the agent's own searches are accepted; at most 3 lyric and 3 video searches per job; timestamps kept only when the LRCLIB record and video durations differ by ≤2 s, otherwise stripped (reading-only). `search_music_video` reports `duration_difference` and `timed_lyrics_record_ids_within_2s` so the agent can switch to another LRCLIB record of the same song (LRCLIB often has album/single variants). `select_recording` stores up to 3 `alternates`: same-song uploads (normalized title contains the track name) that also satisfy the timing tolerance. Two consecutive non-tool replies end the job with the model's explanation. Saves only exact validated translations; all source line IDs once, in order.
- `lyric_agent/core.py`: LRC parsing, stable line IDs, blank-marker gaps, structural translation validation, SQLite artifact storage/cache identities. Original four-line sample constants exist for tests, not a simulated UI mode.
- `lyric_agent/local_audio.py`: validates browser metadata/fingerprint and rechecks fetched lyric records. Explicitly confirmed metadata mismatches become untimed translations, with all timestamps stripped server-side.
- `lyric_agent/matching.py`: strict title/artist normalization and duration matching (within two seconds) for synchronized use. Unicode combining marks must be preserved, especially for Indic scripts.
- `lyric_agent/languages.py`: shared target-language catalog returned by status route. Punjabi includes Gurmukhi (`pa-Guru`) and Shahmukhi (`pa-Arab`). Prompt requests native script and handles code-switching. UI uses `dir=auto` and language tags.
- `static/music-player.mjs`: real HTMLAudioElement playback and file fingerprinting. No synthetic clock. `activeLineId` requires same provider + same ID (or a YouTube alternate) and timestamp bounds.
- `static/youtube-player.mjs`: IFrame API loader and `YouTubePlayer` with the same interface as `LocalPlayer` (`select/toggle/seek/clear/snapshot`), polling `getCurrentTime()` every 100 ms. No autoplay. Embed errors carry `code`; the UI tries alternates on 5/101/150.
- `static/app.js`, `static/index.html`, `static/style.css`: vanilla JavaScript interface (no build step, no external fonts/CSS; CSP allows only self + YouTube). Immersive dark "stage" design (2026-11-17 makeover): left rail with now-playing card (YouTube embed ≥200 px tall per YouTube's minimum, or a gradient cover for local audio), Song / Library / Agent tabs; right stage with large bilingual lyrics, view toggle (Both / Original / Translation, remembered in localStorage), and a transport bar. Background hues are derived from a hash of title+artist (`--h1..--h3`, animated via `@property`). Lyric sync: a `requestAnimationFrame` loop samples the active player while playing; the active line is scrolled to 36% of the viewport, earlier lines get `.past`, the active line gets a per-line progress hairline (`--p`, linear over the LRC segment, not word timing), and instrumental gaps over 2 s show breathing dots on the next line (`.waiting`). Wheel/touch/keyboard scrolling pauses auto-follow for 5 s and shows "Back to the current line". Clicking a timed line seeks there and plays; Space toggles playback. During agent jobs the stage shows a live step list built from job events. Respects `prefers-reduced-motion`.
- `lyric_agent/apple_music.py` and `tests/test_apple.py`: retained optional legacy Apple adapter/tests. No active Apple UI/routes. Not needed for current playback; do not reintroduce Apple credentials as a requirement.

Routes: GET `/api/status` (includes `youtube_configured`), `/api/library`, `/api/library/{id}`, `/api/jobs/{id}`; POST `/api/lyrics` with track metadata; POST `/api/prepare` with `record_id`, `target`, `track`, optional boolean `allow_mismatch`; POST `/api/discover` with `title`, `artist`, `target`. Local POSTs require `X-Lyric-Agent: 1`. Job events include a `selection` event carrying the chosen `music` so the UI can start the player before translation finishes.

CSP allows only `https://www.youtube.com` scripts and YouTube/nocookie frames as third-party content. `Referrer-Policy: strict-origin-when-cross-origin` is sent because embeds without a referrer fail (YouTube error 153).

Data flow: YouTube search queries go through the local server to Google's API; video playback streams directly from YouTube into the embed; local audio stays in browser; title/artist searches go through local server to LRCLIB; lyric text and selected metadata go to Azure; original lines, translations, timing, model/prompt/source provenance, and audio fingerprint go to SQLite. Private keys/API keys and audio bytes never go into GitHub.

## Latest bug fix: lyric search appeared empty

The old UI filtered out all results unless exact normalized title, artist credit, and duration matched. This concealed valid provider results for downloaded audio, varied artist credits, and different versions.

Current behavior:

- Structured title+artist search first. If empty, retry a keyword query, then title-only, removing common filename/video decorations. Requests are sequential, with a short delay between fallback calls. HTTP/provider errors remain explicit, not disguised as empty results.
- Display all usable noninstrumental candidates, including mismatches, with artist, album, duration, and mismatch reasons. Never silently select an alternate song.
- Strict compatible candidates can use provider timing. Selecting a mismatch explicitly permits reading-only translation (`allow_mismatch`); `LocalLyrics` strips synced lyrics and derives plain text from LRC if needed. Mismatches must never drive highlighting.
- The server fetches/rechecks the selected record during the agent tool loop. Do not fix search by blindly trusting client assertions or retaining timestamps for alternate recordings.

## Verification already performed

Most recent suite: 41 Python tests + 14 Node tests (55 total), passing.

```sh
python3 -m unittest discover -s tests -v
node --test tests/player.test.mjs tests/youtube.test.mjs
node --input-type=module --check < static/app.js
```

YouTube discovery (2026-11-17): no YouTube key was available yet, so the **live** check used real Azure GPT-6 Luna + real LRCLIB with a stubbed `search_music_video` (scratch script, temporary DB). For `Tití Me Preguntó` / `Bad Bunny` → English, the agent first picked an LRCLIB record 46 s off the Topic upload; after `timed_lyrics_record_ids_within_2s` was added it switched to the matching record (#6802753), got a timed match (Δ 0.0 s), and saved 85 timed lines (~25k tokens, ~40 s). Real YouTube search, and agent choices among real search results, are **not yet verified**.

Browser pane checks: the IFrame API and the nocookie iframe load under the CSP; a programmatic seek moved the player clock. A label-owned video (`dQw4w9WgXcQ`) returned error 150 on both hosts in the Claude browser pane while `jNQXAC9IVRw` loaded, which led to the alternates fallback. Continuous playback could not be confirmed because the pane reported `visibilityState=hidden`. Whether Topic uploads embed in the user's normal Chrome is unverified.

Tests cover LRC boundaries/gaps/offsets, missing/reordered/duplicate IDs, exact validated-save enforcement, provider error handling, search fallback, Unicode persistence, Punjabi combining marks, file identity, player controls/cleanup, mismatch rejection and confirmed untimed fallback, and legacy Apple token signatures.

Live Azure checks translated the original four-line project sample into both Punjabi scripts and completed all four tools. Those checks used temporary databases, not user data. This verifies API/tool completion and script output, not fluent-speaker semantic evaluation. No guarantee of equal quality across all language options.

Browser checks loaded/played a generated five-second WAV as a test input. Real LRCLIB searches returned candidates for `Tití me preguntó` / `Bad Bunny` and `295` / `Sidhu Moose Wala`. The repaired browser UI visibly showed Punjabi-song candidates despite deliberately mismatched audio duration and enabled preparation after explicit selection. No actual user song was paired with the generated WAV for timed playback, and no claim of full-song alignment verification should be made.

UI makeover check (2026-11-17, Claude browser pane, user's real DB read-only): opened saved timed YouTube translation "Ashke" (46 lines, Gurmukhi). Seeking to 0:05/1:10/2:20/1:40 put the active (or waiting) line at exactly 36% of the lyric viewport with correct `.past` counts; during real playback lines advanced L020→L022 with smooth progress; manual scroll showed the resync button and follow resumed after 5 s; Translation view and a 375 px phone layout rendered without horizontal overflow. Only a dark theme exists (deliberate for the immersive look).

## Known limitations and next steps

- Next planned phase (user request): better singer/lyric sync. Ideas: a manual ±offset nudge (works for YouTube and local files); tap-to-sync for untimed lyrics; with raw audio only (local file or a future opt-in yt-dlp path), forced alignment or Whisper-style word timestamps. The YouTube embed exposes no audio samples, so automatic alignment cannot use it.
- Some label videos refuse embedding on some sites (error 150) despite `status.embeddable`; alternates mitigate but do not eliminate this. YouTube ads may play before the video; the player clock is the video's own time.

- Community lyrics/timestamps may be missing or inaccurate. Segment ends are inferred. No automatic transcription, forced alignment, timing correction, or manual LRC import yet.
- Exact metadata matching is conservative. Untimed fallback is intentional; do not invent timestamps. Manually review source versions and language quality.
- Structural validation does not judge semantic fidelity or correct target script. Future evals should measure retrieval/timing coverage, manually measured timing error, fluent-reader fidelity, latency, tokens, and tool completion.
- Local-file search does not use automatic embedded audio tags. Supporting tag extraction, manual lyric/LRC input, and optional offset control would improve usability.
- Browser hashing reads full file bytes (200 MB cap). No persistent audio storage or cloud hosting is configured.
- App is a local academic prototype, not an authenticated multiuser deployment. Maintain loopback restrictions and untrusted-lyric handling unless deliberately redesigning that boundary.
- Future mobile/commercial work needs separate licensing and model/runtime decisions. No license choice is implied by this initial private repository.

## Repository hygiene

No README was requested. `.env`, keys, SQLite/data files, audio, screenshots, caches, local setup docs, and generated presentation artifacts must remain untracked. `.env.example` must contain placeholders only. Use explicit file staging and inspect staged paths before pushing. Never print the real `.env` or include credentials in notes, commits, logs, screenshots, or GitHub requests.
