# Lyric Agent — agent handoff

Last updated: 2026-11-17 (YouTube discovery added). ECE 553 Generative AI final project.

## User intent and current scope

Build a real lyric-translation application with an LLM agent at the center. The agent must call tools, not just make one translation request. Apple Music/Spotify were dropped (Apple requires a paid developer membership). Two playback paths now exist:

1. **Agent discovery (default):** the user types title + artist; the agent searches LRCLIB and YouTube itself, pairs a lyric record with a duration-matched embeddable recording, and translates. Playback uses YouTube's official IFrame Player API (privacy-enhanced `youtube-nocookie.com` host). Nothing is downloaded.
2. **Own audio file (fallback, unchanged):** the original local-file workflow, under "Or use your own audio file".

The user chose "embed first; yt-dlp download only later if raw audio is needed for alignment." On 2026-11-17 the user asked for that step: yt-dlp is now used **only** to let the on-device transcriber listen to a YouTube song, **only** when `YOUTUBE_AUDIO_DOWNLOAD=1` (opt-in, default 0 in `.env.example`; set to 1 in the user's `.env`), into a temp dir deleted right after transcription. Playback still uses the embed. This is outside YouTube's terms; keep it opt-in.

**Blocked videos (2026-11-17):** YouTube owner embed blocks (errors 101/150, sometimes per site/browser) only appear when playback *starts* — the Data API's `embeddable` flag and a load-only check both miss them. After every `search_music_video`, the agent emits a `probe` event and waits (`PlaybackGate.wait_many`, ≤30 s) while the browser loads each candidate, starts it muted, waits for "playing" or an error (~0.6 s each; blocked ones fail instantly), then pauses, rewinds and unmutes. Blocked videos are removed before the model sees results and remembered in `blocked_videos` (hidden from later searches). `select_recording` re-checks (cached verdict). After two searches with nothing playable, or if the model gives up, the job ends `needs_input` *before translation* and the UI asks for another song. No browser answer → continue unverified. Earlier design (verify per selection) cost ~19k tokens for 8 blocked tries; per-search probing removes those turns.

**Explain this line (2026-11-17):** ✦ button on each lyric line opens a side panel. `lyric_agent/explain.py` is a second, small agent: answers from model knowledge by default; Wikipedia (MediaWiki Action API, no key, any `xx.wikipedia.org` edition) is its only tool — `wikipedia_search` / `wikipedia_page`, ≤2 searches and ≤2 reads, pages only from its own search results, plain-text extracts capped at 6000 chars, treated as untrusted. Answers in the artifact's target language, cite read articles; cached per artifact/line/model/prompt in `explanations`. "Check Wikipedia" forces a lookup (`tool_choice=required` on turn 1). User chose Wikipedia-only for now; no general web search.

**Listening branch (2026-11-17):** when LRCLIB lyrics are missing or unsynced, the agent can listen to the audio with an open-source speech recognizer running locally (faster-whisper `large-v3-turbo`, CPU int8) and either *align* known lyrics to it (step 1) or *transcribe* lyrics from scratch (step 2). Speech recognition supplies every timestamp; the LLM never writes times. The user explicitly requested app code plus handoff notes in GitHub, with no README for now. Do not add one unless requested.

Use the user's Azure GPT-6 Luna deployment, configured locally in `.env`. Do not silently substitute another model or use a demo/simulated translation or playback fallback. Long-term interest: open-source model quantization, mobile deployment, and possibly a low-cost commercial app. Those are future goals, not implemented capabilities.

## Run and configure

Python 3.10+; core app is Python standard library only. On-device listening is optional: `python3 -m venv .venv && .venv/bin/pip install -r requirements-audio.txt` (faster-whisper 1.2.1 + PyAV pinned to 15.1.0 — PyAV 16+ breaks faster-whisper 1.2.1 — and yt-dlp[default], which needs Deno or Node for YouTube). The launcher uses `.venv/bin/python` when present; run manually with `.venv/bin/python -m lyric_agent.server`. The Whisper model (~1.6 GB) downloads to `~/.cache/huggingface` on first use. Env: `WHISPER_MODEL` (default `large-v3-turbo`), `WHISPER_THREADS`, `YOUTUBE_AUDIO_DOWNLOAD`. Song discovery also needs a free YouTube Data API v3 key (`YOUTUBE_API_KEY` in `.env`; Google Cloud console > enable "YouTube Data API v3" > Credentials > API key). Each discovery uses ~1–3 searches at 101 quota units each against a 10,000/day free quota. A current browser with HTML audio support is needed. Node is used only for JavaScript tests.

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
- `lyric_agent/agent.py`: one bounded tool loop, two modes. `run()` (own audio, 10 turns): `fetch_lyrics`, `validate_lyrics`, `validate_translation`, `save_translation`. `discover()` (16 turns, 300 s): `search_lyrics`, `search_music_video`, `select_recording`, then the same validate/save tools. `Agent(..., verify=...)`: `verify([video_ids]) -> {id: {'playable','code'}}` from the browser via `PlaybackGate`; `NeedsUserInput` ends a job early with status `needs_input`. Listening tools when a `Listener` is available (all modes): `transcribe_audio(language)`, `align_lyrics()`, `segment_transcript(lines)`; `select_recording`/`search_music_video` accept a null lyric record; `run(None)` handles a local file with no lyrics. Branch guards: no transcription when chosen lyrics are already timed; at most two transcriptions per job and the second must use a different language (wrong-language retry); align only untimed lyrics; segment only when no lyric record exists; segment lines are contiguous, in-order word ranges, each similar (≥0.5 character ratio) to what was heard so the model can fix mis-hearings but not invent verses, ≥50% of heard words used; lines over 14 words or spanning a >2.5 s pause are split **in code** at pauses with the corrected text mapped onto the pieces (the model miscounted indices when asked to do this). Listening time is excluded from the agent's time budget; progress events stream to the UI. Artifacts record `timing_source` (`lrclib`/`aligned`/`transcribed`/`none`) and `transcription` model/language; aligned/transcribed artifacts drop YouTube alternates. Other server-enforced guards: only IDs returned by the agent's own searches are accepted; at most 3 lyric and 3 video searches per job; timestamps kept only when the LRCLIB record and video durations differ by ≤2 s, otherwise stripped (reading-only). `search_music_video` reports `duration_difference` and `timed_lyrics_record_ids_within_2s` so the agent can switch to another LRCLIB record of the same song (LRCLIB often has album/single variants). `select_recording` stores up to 3 `alternates`: same-song uploads (normalized title contains the track name) that also satisfy the timing tolerance. Two consecutive non-tool replies end the job with the model's explanation. Saves only exact validated translations; all source line IDs once, in order.
- `lyric_agent/core.py`: LRC parsing, stable line IDs, blank-marker gaps, structural translation validation, SQLite artifact storage/cache identities. Original four-line sample constants exist for tests, not a simulated UI mode.
- `lyric_agent/local_audio.py`: validates browser metadata/fingerprint and rechecks fetched lyric records. Explicitly confirmed metadata mismatches become untimed translations, with all timestamps stripped server-side.
- `lyric_agent/listen.py`: optional listening stack, lazily imported. `Transcriber` (faster-whisper, word timestamps, `vad_filter=False` because the speech VAD discarded sung vocals over beats — measured 6–21 words for a whole song with it on; `temperature=0`, `condition_on_previous_text=False`; collapses ≥4 repeated-word loops; caches transcripts in `data/transcripts/`), `UploadCache` (hash-verified temp copies of browser audio, max 4 / 2 h, deleted at exit), `YouTubeAudio` (opt-in yt-dlp fetch of the exact played video, duration-checked), `Listener` (what the agent calls).
- `lyric_agent/align.py`: stdlib aligner. Fuzzy Needleman–Wunsch over words (character similarity ≥0.6), anchors lines with ≥30% matched words, drops out-of-order anchors, interpolates the rest by word count, refuses below 25% line coverage. `fold()` maps Brahmic scripts (Bengali…Malayalam blocks) onto Devanagari for comparison only, so Devanagari lyrics match Gurmukhi speech. `to_lrc()` adds blank LRC markers when the singer stops >4 s before the next line.
- `lyric_agent/explain.py`: line tutor agent (see above). `providers.Wikipedia` validates the language code (`[a-z]{2,3}`) so requests cannot leave `*.wikipedia.org`. `AzureModel.complete` accepts `tool_choice` and omits tools when none are offered.
- `lyric_agent/matching.py`: strict title/artist normalization and duration matching (within two seconds) for synchronized use. Unicode combining marks must be preserved, especially for Indic scripts.
- `lyric_agent/languages.py`: shared target-language catalog returned by status route. Punjabi includes Gurmukhi (`pa-Guru`) and Shahmukhi (`pa-Arab`). Prompt requests native script and handles code-switching. UI uses `dir=auto` and language tags.
- `static/music-player.mjs`: real HTMLAudioElement playback and file fingerprinting. No synthetic clock. `activeLineId` requires same provider + same ID (or a YouTube alternate) and timestamp bounds.
- `static/youtube-player.mjs`: IFrame API loader and `YouTubePlayer` with the same interface as `LocalPlayer` (`select/toggle/seek/clear/snapshot`), polling `getCurrentTime()` every 100 ms. No autoplay. Embed errors carry `code`; the UI tries alternates on 5/101/150.
- `static/app.js`, `static/index.html`, `static/style.css`: vanilla JavaScript interface (no build step, no external fonts/CSS; CSP allows only self + YouTube). Immersive dark "stage" design (2026-11-17 makeover): left rail with now-playing card (YouTube embed ≥200 px tall per YouTube's minimum, or a gradient cover for local audio), Song / Library / Agent tabs; right stage with large bilingual lyrics, view toggle (Both / Original / Translation, remembered in localStorage), and a transport bar. Background hues are derived from a hash of title+artist (`--h1..--h3`, animated via `@property`). Lyric sync: a `requestAnimationFrame` loop samples the active player while playing; the active line is scrolled to 36% of the viewport, earlier lines get `.past`, the active line gets a per-line progress hairline (`--p`, linear over the LRC segment, not word timing), and instrumental gaps over 2 s show breathing dots on the next line (`.waiting`). Wheel/touch/keyboard scrolling pauses auto-follow for 5 s and shows "Back to the current line". Clicking a timed line seeks there and plays; Space toggles playback. During agent jobs the stage shows a live step list built from job events. Respects `prefers-reduced-motion`.
- `lyric_agent/apple_music.py` and `tests/test_apple.py`: retained optional legacy Apple adapter/tests. No active Apple UI/routes. Not needed for current playback; do not reintroduce Apple credentials as a requirement.

Routes: GET `/api/status` (includes `youtube_configured`), `/api/library`, `/api/library/{id}`, `/api/jobs/{id}`; POST `/api/lyrics` with track metadata; POST `/api/prepare` with `record_id`, `target`, `track`, optional boolean `allow_mismatch`; POST `/api/discover` with `title`, `artist`, `target`; POST `/api/jobs/{id}/playback` (`video_id`, `playable` true/false/null, optional `code`) answers the running job's playback check; POST `/api/explain` (`artifact_id`, `line_id`, optional `lookup`) returns a cached explanation (200) or starts a job (202); POST `/api/audio` (raw bytes, `X-Audio-Sha256`, ≤200 MB) shares a local file with the transcriber; `/api/prepare` accepts `record_id: null` (transcribe without lyrics) when that file was shared. Local POSTs require `X-Lyric-Agent: 1`. Job events include a `selection` event carrying the chosen `music` so the UI can start the player before translation finishes.

CSP allows only `https://www.youtube.com` scripts and YouTube/nocookie frames as third-party content. `Referrer-Policy: strict-origin-when-cross-origin` is sent because embeds without a referrer fail (YouTube error 153).

Data flow: when listening is needed, the browser sends the selected local file to the loopback server only (temp copy, never leaves the computer, never committed); YouTube audio (opt-in) is fetched to a temp dir and deleted after transcription; transcripts are cached under ignored `data/transcripts/`. YouTube search queries go through the local server to Google's API; video playback streams directly from YouTube into the embed; local audio stays in browser; title/artist searches go through local server to LRCLIB; lyric text and selected metadata go to Azure; original lines, translations, timing, model/prompt/source provenance, and audio fingerprint go to SQLite. Private keys/API keys and audio bytes never go into GitHub.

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

Blocked-video and explain checks (2026-11-17, Claude browser pane, scratch server on port 8766 with `LYRIC_AGENT_DB` pointing at a scratch DB seeded with a copy of two saved translations; user DB untouched):
- Probe vs. reality: in this pane `dQw4w9WgXcQ` and the Rick Astley Topic upload load fine but fail with 150 on play; Ashke and `jNQXAC9IVRw` play (~0.6 s). After probing, the player is paused at 0:00 and unmuted.
- Discover "Never Gonna Give You Up": first search probed 8 candidates, 7 blocked hidden; the agent used the only playable upload (a BBC live performance), which was 16 s off the LRCLIB length, so it listened and saved `aligned` (124 s). With the earlier per-selection design the same song spent ~19k tokens on 4+4 blocked tries before handing back.
- Explain (Ashke): ordinary line answered without lookup in 4 s; a line with jhoomar/dunali searched and read Wikipedia "Jhumar" (8 s), cited it, and noted the translation dropped "dunali"; second click served from cache (~0.25 s); "Check Wikipedia" forced a lookup (7 s).
- A live run caught a refactor bug (worker pool deleted) that unit tests missed; `tests/test_server.py` now runs real HTTP against a scratch DB.

Listening branch checks (2026-11-17, M3 Pro CPU, large-v3-turbo; temp DBs, nothing written to the user's library). Ground truth = LRCLIB synced lyrics of the same recording.

| Test | Result |
|---|---|
| Aligner alone, Tití Me Preguntó (es) | 98% lines matched · median 0.21 s · 89% within 1 s |
| Aligner alone, Blinding Lights (en) | 89% · median 0.29 s · 83% within 1 s |
| Aligner alone, Ashke (pa, rap) | 30% · median 0.34 s overall (0.18 s on anchored) · 65% within 1 s |
| Agent, local file, LRCLIB timing stripped (Blinding Lights → fr) | `aligned`, 31/35 lines, median 0.29 s, 87 s total |
| Agent, local file, no lyrics (Tití → en) | `transcribed`, 57 lines, word recall 71% / precision 78%, 52/57 lines comparable, median start error 0.65 s, 94 s total |
| Agent, discover, POKITO (Devanagari lyrics, untimed) | Whisper heard ~98 of ~350 Punjabi words; 21% matched (< 25%) → correctly kept unsynced |

Whisper transcription takes ~50–75 s per 3–4 min song. Unit tests now: 76 Python + 16 Node, passing. HTTP check: `/api/audio` accepts a correct fingerprint, rejects a wrong one, 403 without the app header.

## Known limitations and next steps

- Punjabi (and likely other low-resource languages) over heavy beats: Whisper hears too few words, so alignment often falls below the 25% bar and songs stay unsynced (honest, not wrong). Next lever: vocal separation (e.g. Demucs) before transcription — needs PyTorch, so optional. Romanized-vs-native-script lyrics (e.g. Latin Punjabi vs Gurmukhi speech) still cannot be matched.
- The agent may pick a live performance when it is the only playable upload (it is the same song; lyrics are re-timed by listening). The prompt forbids covers, reactions and unrelated lyric videos, not live versions.
- Explanations depend on model knowledge plus Wikipedia only; slang and very recent references may be thin. The model cannot reliably know what it does not know; "Check Wikipedia" is the user's override.
- Planned step 3 (not built): evaluation harness that hides LRCLIB synced lyrics for a song set and reports the table above automatically (scratch scripts did this ad hoc).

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
