"""On-device listening: open-source speech recognition plus the audio it listens to.

Optional dependencies (see requirements-audio.txt) are imported lazily, so the rest
of the app keeps running on the Python standard library alone.

- Transcriber: faster-whisper (open-source Whisper on CTranslate2), word timestamps,
  runs locally on CPU. Transcripts are cached in data/transcripts/.
- UploadCache: user-selected audio sent from the browser to this local server only
  when listening is needed. Temporary, hash-verified, deleted on exit.
- YouTubeAudio: opt-in (YOUTUBE_AUDIO_DOWNLOAD=1) yt-dlp fetch of the exact video
  being played, into a temporary directory removed right after transcription.
"""
import atexit
import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

VIDEO_ID = re.compile(r'[A-Za-z0-9_-]{11}')
SHA256 = re.compile(r'[a-f0-9]{64}')
MAX_AUDIO_BYTES = 200 * 1024 * 1024


def installed(module):
    return importlib.util.find_spec(module) is not None


def vocals_available():
    """Vocal isolation (Demucs, from requirements-dj.txt) before speech recognition.
    WHISPER_VOCALS=0 turns it off."""
    if os.getenv('WHISPER_VOCALS', '1').lower() in ('0', 'false', 'no'):
        return False
    return all(installed(m) for m in ('torch', 'demucs', 'librosa', 'soundfile'))


def isolate_vocals(path, cache_dir=None, progress=lambda message: None):
    """Path of the vocal stem of `path` (Demucs htdemucs). Stems of the user's own files are
    cached with the DJ's (data/dj/<sha256>/stems); pass a temporary cache_dir otherwise."""
    from .dj import stems
    return stems.separate(path, stems.fingerprint(path), cache_dir=cache_dir, progress=progress)['vocals']


def collapse_loops(words, limit=3):
    """Whisper can loop on music ("la la la la ..."); keep at most `limit` repeats."""
    kept, run = [], 0
    for word in words:
        run = run + 1 if kept and word['word'].casefold() == kept[-1]['word'].casefold() else 1
        if run <= limit:
            kept.append(word)
    return kept


class Transcriber:
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.model_name = os.getenv('WHISPER_MODEL', 'large-v3-turbo')
        self.threads = int(os.getenv('WHISPER_THREADS', '0') or 0)
        self._model = None
        self._lock = threading.Lock()

    @property
    def available(self):
        return installed('faster_whisper')

    def languages(self):
        from faster_whisper.tokenizer import _LANGUAGE_CODES
        return set(_LANGUAGE_CODES)

    @property
    def mode(self):
        return 'vocals' if vocals_available() else 'mix'

    def _cache_file(self, key, language):
        # Transcripts of the isolated vocals are cached apart from older full-mix ones.
        suffix = '|vocals' if self.mode == 'vocals' else ''
        digest = hashlib.sha256(f'{key}|{self.model_name}|{language or "auto"}{suffix}'.encode()).hexdigest()[:32]
        return self.cache_dir / f'{digest}.json'

    def cached(self, key, language):
        file = self._cache_file(key, language)
        try:
            return json.loads(file.read_text())
        except (OSError, ValueError):
            return None

    def transcribe(self, path, key, language=None, progress=lambda done, total: None,
                   notify=lambda text: None, stem_cache=None):
        if not self.available:
            raise ValueError('On-device transcription is not installed (pip install -r requirements-audio.txt).')
        if language and language not in self.languages():
            raise ValueError(f'Unsupported language code "{language}". Use an ISO 639-1 code such as en, es, pa, or leave it empty.')
        hit = self.cached(key, language)
        if hit:
            return hit
        from faster_whisper import WhisperModel
        vocals = False
        if self.mode == 'vocals':
            # Whisper hears far more sung words without the beat (measured: see AGENTS.md).
            notify('Separating the vocals from the music…')
            try:
                path, vocals = isolate_vocals(path, stem_cache), True
            except Exception as exc:  # recorded in the transcript: vocals=False
                print(f'Vocal separation failed ({type(exc).__name__}: {exc}); transcribing the full mix.', flush=True)
                notify('Vocal separation failed; listening to the full mix instead.')
        with self._lock:  # one model, one transcription at a time
            if self._model is None:
                self._model = WhisperModel(self.model_name, device='cpu', compute_type='int8', cpu_threads=self.threads)
            started = time.monotonic()
            # Settings chosen from measurements on real songs: the speech VAD discards
            # sung vocals over beats, but on the isolated vocal stem it only removes the silent
            # stretches where Whisper would loop or invent words (and is ~40% faster).
            # Temperature fallback mostly adds loops.
            segments, info = self._model.transcribe(
                str(path), language=language or None, word_timestamps=True, vad_filter=vocals,
                condition_on_previous_text=False, beam_size=5, temperature=0.0)
            words, spans = [], []
            for segment in segments:
                first = len(words)
                for w in segment.words or []:
                    text = w.word.strip()
                    if text:
                        words.append({'word': text, 'start': round(w.start, 2), 'end': round(w.end, 2),
                                      'p': round(w.probability, 2)})
                if len(words) > first:
                    spans.append((first, len(words) - 1))
                progress(segment.end, info.duration)
        result = {'model': self.model_name, 'language': info.language,
                  'language_probability': round(info.language_probability, 2),
                  'duration': round(info.duration, 2), 'seconds': round(time.monotonic() - started, 1),
                  'vocals': vocals,
                  'words': collapse_loops(words)}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_file(key, language).write_text(json.dumps(result, ensure_ascii=False))
        return result


class UploadCache:
    """Audio the user chose to have transcribed. Lives in a private temp dir only."""
    def __init__(self, keep=4, ttl=2 * 3600):
        self.dir = Path(tempfile.mkdtemp(prefix='lyric-agent-audio-'))
        self.keep, self.ttl = keep, ttl
        self.files = {}
        self.lock = threading.Lock()
        atexit.register(shutil.rmtree, self.dir, True)

    def save(self, stream, length, expected):
        if not SHA256.fullmatch(expected or ''):
            raise ValueError('A SHA-256 audio fingerprint is required.')
        if not 0 < length <= MAX_AUDIO_BYTES:
            raise ValueError('Audio must be between 1 byte and 200 MB.')
        digest, remaining = hashlib.sha256(), length
        handle, temp = tempfile.mkstemp(dir=self.dir)
        try:
            with os.fdopen(handle, 'wb') as out:
                while remaining:
                    chunk = stream.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ValueError('Audio upload ended early.')
                    digest.update(chunk)
                    out.write(chunk)
                    remaining -= len(chunk)
            if digest.hexdigest() != expected:
                raise ValueError('Uploaded audio does not match its fingerprint.')
            final = self.dir / expected
            os.replace(temp, final)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
        with self.lock:
            self.files[expected] = (final, time.time())
            self._evict()
        return final

    def path(self, fingerprint):
        with self.lock:
            self._evict()
            entry = self.files.get(fingerprint)
            return entry[0] if entry and entry[0].exists() else None

    def _evict(self):
        now = time.time()
        ordered = sorted(self.files.items(), key=lambda item: item[1][1], reverse=True)
        for index, (key, (file, stamp)) in enumerate(ordered):
            if index >= self.keep or now - stamp > self.ttl:
                file.unlink(missing_ok=True)
                del self.files[key]


class YouTubeAudio:
    """Opt-in only: downloading from YouTube is outside YouTube's Terms of Service."""
    @property
    def enabled(self):
        return os.getenv('YOUTUBE_AUDIO_DOWNLOAD', '').lower() in ('1', 'true', 'yes') and installed('yt_dlp')

    def fetch(self, video_id, directory, expected_duration=None):
        if not self.enabled:
            raise ValueError('YouTube audio download is disabled. Set YOUTUBE_AUDIO_DOWNLOAD=1 in .env to allow listening to YouTube songs.')
        if not isinstance(video_id, str) or not VIDEO_ID.fullmatch(video_id):
            raise ValueError('Invalid YouTube video ID.')
        import yt_dlp
        runtimes = {'deno': {}}
        if shutil.which('node'):
            runtimes['node'] = {}
        options = {'format': 'bestaudio[ext=m4a]/bestaudio', 'outtmpl': str(Path(directory) / '%(id)s.%(ext)s'),
                   'noplaylist': True, 'quiet': True, 'no_warnings': True, 'noprogress': True,
                   'max_filesize': MAX_AUDIO_BYTES, 'js_runtimes': runtimes, 'cachedir': False}
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(f'https://www.youtube.com/watch?v={video_id}', download=True)
                path = Path(ydl.prepare_filename(info))
        except yt_dlp.utils.DownloadError:
            raise ValueError('Could not fetch audio for this YouTube video (it may be restricted).') from None
        if info.get('id') != video_id or not path.exists():
            raise ValueError('YouTube returned unexpected audio.')
        if expected_duration and info.get('duration') and abs(info['duration'] - expected_duration) > 2:
            raise ValueError('Fetched audio length does not match the selected video.')
        return path


class Listener:
    """What the agent's transcribe_audio tool calls: resolve audio, then transcribe."""
    def __init__(self, transcriber, uploads, youtube):
        self.transcriber, self.uploads, self.youtube = transcriber, uploads, youtube

    @property
    def available(self):
        return self.transcriber.available

    @property
    def model(self):
        return self.transcriber.model_name

    def transcribe(self, music, language=None, progress=lambda done, total: None, notify=lambda text: None):
        if not music:
            raise ValueError('Select a recording first.')
        key = f"{music['provider']}:{music['id']}"
        hit = self.transcriber.cached(key, language)
        if hit:
            notify('Using the cached transcript of this recording.')
            return hit
        if music['provider'] == 'local_audio':
            path = self.uploads.path(music['id'])
            if path is None:
                raise ValueError('The audio file was not shared with the local transcriber. Reselect the file and retry.')
            return self.transcriber.transcribe(path, key, language, progress, notify)
        if music['provider'] == 'youtube':
            with tempfile.TemporaryDirectory(prefix='lyric-agent-yt-') as directory:
                notify('Fetching the audio of the selected video…')
                path = self.youtube.fetch(music['id'], directory, music.get('duration'))
                # Downloaded audio and anything derived from it stay in the temp folder.
                return self.transcriber.transcribe(path, key, language, progress, notify, stem_cache=directory)
        raise ValueError('This recording cannot be transcribed.')
