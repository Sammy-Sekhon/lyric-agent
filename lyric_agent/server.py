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
from .providers import AzureModel, LrcLib, ProviderError
from .agent import Agent
from .matching import match_record
from .local_audio import LocalLyrics, validate_track
from .languages import LANGUAGES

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
STORE = Store(ROOT / 'data' / 'lyrics.sqlite3')
LYRICS = LrcLib()
MODEL = AzureModel()
JOBS = {}
LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=2)


def start_job(record_id, target, track, allow_mismatch=False):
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

    def emit(event):
        with LOCK:
            JOBS[job_id]['events'].append(event)

    def work():
        try:
            artifact = Agent(MODEL, LocalLyrics(LYRICS, track, allow_mismatch), STORE, emit).run(record_id, target)
            with LOCK:
                JOBS[job_id].update(status='complete', artifact=artifact)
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

    def respond(self, status, body, mime='application/json'):
        raw = json.dumps(body, ensure_ascii=False).encode() if mime == 'application/json' else body
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; media-src 'self' blob:; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'")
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
            if route in ('/', '/app.js', '/music-player.mjs', '/style.css'):
                filename = {'/': 'index.html', '/app.js': 'app.js', '/music-player.mjs': 'music-player.mjs', '/style.css': 'style.css'}[route]
                mime = {'/': 'text/html', '/app.js': 'text/javascript', '/music-player.mjs': 'text/javascript', '/style.css': 'text/css'}[route]
                return self.respond(200, (ROOT / 'static' / filename).read_bytes(), mime)
            if route == '/api/status':
                return self.respond(200, {'azure_configured': MODEL.configured, 'model': MODEL.name or 'GPT-6 Luna deployment not configured',
                                          'playback': 'local_audio', 'languages': LANGUAGES, 'lyrics_provider': 'LRCLIB'})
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
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size < 10000:
                raise ValueError('Invalid request size.')
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError('JSON object required.')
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
                if type(record_id) is not int or record_id < 1 or not isinstance(target, str) or target not in LANGUAGES:
                    raise ValueError('Select a valid lyric recording and a supported target language.')
                track = validate_track(body.get('track'))
                allow_mismatch = body.get('allow_mismatch', False)
                if type(allow_mismatch) is not bool:
                    raise ValueError('Invalid mismatch confirmation.')
                return self.respond(202, {'job_id': start_job(record_id, target, track, allow_mismatch)})
            self.respond(404, {'error': 'Not found.'})
        except (ValueError, json.JSONDecodeError) as exc:
            self.respond(400, {'error': str(exc)})
        except ProviderError as exc:
            self.respond(502, {'error': str(exc)})


def main():
    port = int(os.getenv('PORT', '8765'))
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Lyric Agent: http://127.0.0.1:{port}', flush=True)
    print(f'Azure configured: {MODEL.configured}. Playback: local audio files.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        POOL.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    main()
