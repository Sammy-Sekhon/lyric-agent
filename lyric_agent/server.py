"""Loopback-only prototype server using Python's standard library."""
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from .core import Store
from .providers import AzureModel, LrcLib, ProviderError, Wikipedia, YouTube
from .explain import Explainer, cache_key as explanation_key
from .agent import Agent, NeedsUserInput, PlaybackGate
from .matching import match_record
from .local_audio import LocalLyrics, validate_track
from .languages import LANGUAGES
from .listen import Listener, Transcriber, UploadCache, YouTubeAudio

ROOT = Path(__file__).resolve().parents[1]


def load_env():
    file = ROOT / '.env'
    if file.exists():
        for line in file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()
# LYRIC_AGENT_DB lets tests run a second server against a scratch database.
STORE = Store(os.getenv('LYRIC_AGENT_DB') or ROOT / 'data' / 'lyrics.sqlite3')
LYRICS = LrcLib()
MODEL = AzureModel()
VIDEOS = YouTube()
WIKI = Wikipedia()
UPLOADS = UploadCache()
LISTENER = Listener(Transcriber(ROOT / 'data' / 'transcripts'), UPLOADS, YouTubeAudio())
JOBS = {}
GATES = {}  # job id -> PlaybackGate (kept out of JOBS, which is serialized to the browser)
LOCK = threading.Lock()
VERIFY_SECONDS = 30
POOL = ThreadPoolExecutor(max_workers=2)


def start_job(task):
    with LOCK:
        if sum(j['status'] == 'running' for j in JOBS.values()) >= 2:
            raise ValueError('Two preparations are already running. Please wait.')
        if len(JOBS) >= 100:
            for old in list(JOBS):
                if JOBS[old]['status'] != 'running':
                    del JOBS[old]
                    break
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {'id': job_id, 'status': 'running', 'events': [], 'artifact': None}
        GATES[job_id] = gate = PlaybackGate()
        for old in [k for k in GATES if k not in JOBS]:
            del GATES[old]

    def emit(event):
        with LOCK:
            JOBS[job_id]['events'].append(event)

    def work():
        try:
            artifact = task(emit, gate)
            with LOCK:
                JOBS[job_id].update(status='complete', artifact=artifact)
        except NeedsUserInput as exc:
            with LOCK:
                JOBS[job_id].update(status='needs_input', error=str(exc))
        except (ProviderError, ValueError) as exc:
            with LOCK:
                JOBS[job_id].update(status='failed', error=str(exc))
        except Exception:
            with LOCK:
                JOBS[job_id].update(status='failed', error='Unexpected processing error. Check the selected recording and retry.')
    POOL.submit(work)
    return job_id


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # No user queries, lyric text, or credentials in access logs.

    STATIC = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'),
              '/music-player.mjs': ('music-player.mjs', 'text/javascript'),
              '/youtube-player.mjs': ('youtube-player.mjs', 'text/javascript'),
              '/style.css': ('style.css', 'text/css')}

    def respond(self, status, body, mime='application/json'):
        raw = json.dumps(body, ensure_ascii=False).encode() if mime == 'application/json' else body
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        # YouTube's official IFrame Player API is the only third-party script/frame.
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' https://www.youtube.com; style-src 'self'; connect-src 'self'; media-src 'self' blob:; img-src 'self' data:; frame-src https://www.youtube-nocookie.com https://www.youtube.com; object-src 'none'; frame-ancestors 'none'; base-uri 'self'")
        # Embedded players require the page origin as referrer (YouTube error 153 otherwise).
        self.send_header('Referrer-Policy', 'strict-origin-when-cross-origin')
        self.end_headers()
        self.wfile.write(raw)

    def allowed(self):
        host = self.headers.get('Host', '')
        expected = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        return host in expected and (not origin or origin in {f'http://{h}' for h in expected})

    def do_GET(self):
        if not self.allowed():
            return self.respond(403, {'error': 'Local same-origin access only.'})
        parsed = urlparse(self.path)
        route = parsed.path
        try:
            if route in self.STATIC:
                filename, mime = self.STATIC[route]
                return self.respond(200, (ROOT / 'static' / filename).read_bytes(), mime)
            if route == '/api/status':
                return self.respond(200, {'azure_configured': MODEL.configured, 'model': MODEL.name or 'GPT-6 Luna deployment not configured',
                                          'youtube_configured': VIDEOS.configured, 'playback': ['youtube', 'local_audio'],
                                          'transcription': {'available': LISTENER.available, 'model': LISTENER.model,
                                                            'youtube_audio': LISTENER.youtube.enabled},
                                          'languages': LANGUAGES, 'lyrics_provider': 'LRCLIB'})
            if route == '/api/library':
                return self.respond(200, {'artifacts': STORE.list()})
            if route.startswith('/api/library/'):
                artifact = STORE.get(route.rsplit('/', 1)[-1])
                return self.respond(200 if artifact else 404, artifact or {'error': 'Artifact not found.'})
            if route.startswith('/api/jobs/'):
                with LOCK:
                    job = JOBS.get(route.rsplit('/', 1)[-1])
                    return self.respond(200 if job else 404, job or {'error': 'Job not found.'})
            return self.respond(404, {'error': 'Not found.'})
        except ValueError as exc:
            self.respond(400, {'error': str(exc)})
        except ProviderError as exc:
            self.respond(502, {'error': str(exc)})

    def do_POST(self):
        if not self.allowed() or self.headers.get('X-Lyric-Agent') != '1':
            return self.respond(403, {'error': 'Local application requests only.'})
        if self.path == '/api/audio':
            return self.receive_audio()
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size < 10000:
                raise ValueError('Invalid request size.')
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError('JSON object required.')
            if self.path.startswith('/api/jobs/') and self.path.endswith('/playback'):
                job_id = self.path.split('/')[3]
                video_id, playable, code = body.get('video_id'), body.get('playable'), body.get('code')
                if not isinstance(video_id, str) or (playable is not None and type(playable) is not bool) or (code is not None and type(code) is not int):
                    raise ValueError('Report video_id, playable, and an optional integer code.')
                with LOCK:
                    gate = GATES.get(job_id) if JOBS.get(job_id, {}).get('status') == 'running' else None
                if gate is None:
                    return self.respond(404, {'error': 'No running job to report to.'})
                gate.report(video_id, playable, code)
                return self.respond(200, {'recorded': True})
            if self.path == '/api/explain':
                if not MODEL.configured:
                    return self.respond(503, {'error': 'Azure is not configured.'})
                artifact_id, line_id, lookup = body.get('artifact_id'), body.get('line_id'), body.get('lookup', False)
                if not isinstance(artifact_id, str) or not isinstance(line_id, str) or type(lookup) is not bool:
                    raise ValueError('Choose a saved translation line to explain.')
                artifact = STORE.get(artifact_id)
                if artifact is None or not any(l['id'] == line_id for l in artifact['lines']):
                    return self.respond(404, {'error': 'That line is not part of a saved translation.'})
                cached = STORE.get_explanation(explanation_key(artifact, line_id, MODEL.name))
                if cached and not (lookup and not cached['used_wikipedia']):
                    return self.respond(200, {'explanation': cached})
                task = lambda emit, gate: Explainer(MODEL, WIKI, STORE, emit).run(artifact, line_id, lookup)
                return self.respond(202, {'job_id': start_job(task)})
            if self.path == '/api/lyrics':
                track = validate_track(body.get('track'))
                candidates = LYRICS.search(track['title'], track['artist'])
                for candidate in candidates:
                    candidate.update(match_record(track, candidate))
                candidates.sort(key=lambda row: (not row['compatible'], not row['has_timestamps']))
                return self.respond(200, {'results': candidates})
            if self.path == '/api/prepare':
                if not MODEL.configured:
                    return self.respond(503, {'error': 'Azure is not configured. Add endpoint, deployment name, and key to .env, then restart.'})
                record_id, target = body.get('record_id'), body.get('target')
                if record_id is not None and (type(record_id) is not int or record_id < 1):
                    raise ValueError('Select a valid lyric recording.')
                if not isinstance(target, str) or target not in LANGUAGES:
                    raise ValueError('Select a supported target language.')
                track = validate_track(body.get('track'))
                if record_id is None and not (LISTENER.available and UPLOADS.path(track['id'])):
                    raise ValueError('Transcribing without lyrics needs on-device transcription and the shared audio file.')
                allow_mismatch = body.get('allow_mismatch', False)
                if type(allow_mismatch) is not bool:
                    raise ValueError('Invalid mismatch confirmation.')
                task = lambda emit, gate: Agent(MODEL, LocalLyrics(LYRICS, track, allow_mismatch), STORE, emit,
                                         listener=LISTENER).run(record_id, target)
                return self.respond(202, {'job_id': start_job(task)})
            if self.path == '/api/discover':
                if not MODEL.configured:
                    return self.respond(503, {'error': 'Azure is not configured. Add endpoint, deployment name, and key to .env, then restart.'})
                if not VIDEOS.configured:
                    return self.respond(503, {'error': 'YouTube search is not configured. Add YOUTUBE_API_KEY to .env, then restart.'})
                target = body.get('target')
                if not isinstance(target, str) or target not in LANGUAGES:
                    raise ValueError('Choose a supported target language.')
                title, artist = body.get('title'), body.get('artist')
                for text in (title, artist):
                    if not isinstance(text, str) or not text.strip() or len(text) > 200:
                        raise ValueError('Enter a song title and artist, each under 200 characters.')
                title, artist = title.strip(), artist.strip()
                task = lambda emit, gate: Agent(MODEL, LYRICS, STORE, emit, VIDEOS, LISTENER,
                                                verify=lambda ids: gate.wait_many(ids, min(VERIFY_SECONDS, 6 + 2.5 * len(ids)))).discover(title, artist, target)
                return self.respond(202, {'job_id': start_job(task)})
            self.respond(404, {'error': 'Not found.'})
        except (ValueError, json.JSONDecodeError) as exc:
            self.respond(400, {'error': str(exc)})
        except ProviderError as exc:
            self.respond(502, {'error': str(exc)})


def _receive_audio(handler):
    """Raw audio body from the browser, only so the on-device transcriber can listen."""
    if not LISTENER.available:
        return handler.respond(503, {'error': 'On-device transcription is not installed.'})
    try:
        size = int(handler.headers.get('Content-Length', '0'))
        UPLOADS.save(handler.rfile, size, handler.headers.get('X-Audio-Sha256', ''))
        return handler.respond(200, {'stored': True})
    except ValueError as exc:
        handler.close_connection = True  # body may be partially unread
        return handler.respond(400, {'error': str(exc)})


Handler.receive_audio = _receive_audio


def main():
    port = int(os.getenv('PORT', '8765'))
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Lyric Agent: http://127.0.0.1:{port}', flush=True)
    print(f'Azure configured: {MODEL.configured}. YouTube search configured: {VIDEOS.configured}.', flush=True)
    print(f'On-device transcription: {LISTENER.available} ({LISTENER.model}). '
          f'YouTube audio for transcription: {LISTENER.youtube.enabled}.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        POOL.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    main()
