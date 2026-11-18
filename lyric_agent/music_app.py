"""Follow the macOS Music app: the user's own Apple Music playback, read through AppleScript.

Free: no MusicKit developer token or paid membership is involved. The Music app plays the
song with the user's own subscription; this module only reads what is playing and where
(and forwards play/pause/seek). Nothing is downloaded. On other systems `available` is
False and the rest of the app works as before.
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

SEP = '\x1f'  # ASCII unit separator: never part of a song title
# "is running" is checked first so polling never launches the Music app.
NOW_SCRIPT = '''
if application "Music" is not running then return "not_running"
tell application "Music"
  set s to player state as text
  if s is "stopped" then return s
  set t to current track
  set sep to character id 31
  return s & sep & (name of t) & sep & (artist of t) & sep & (album of t) & sep & (duration of t) & sep & (player position) & sep & (persistent ID of t)
end tell'''
CONTROL_SCRIPTS = {
    'play': 'tell application "Music" to play',
    'pause': 'tell application "Music" to pause',
    'toggle': 'tell application "Music" to playpause',
}
PERMISSION_HELP = ('macOS did not allow this app to control Music. Open System Settings › Privacy & Security › '
                   'Automation, turn on "Music" for the app that runs Lyric Agent (e.g. Terminal), then try again.')


class MusicAppError(Exception):
    pass


def _number(text):
    # AppleScript formats reals with the system locale's decimal separator.
    return float(text.strip().replace(',', '.'))


def parse_now(output):
    output = output.strip()
    if output == 'not_running':
        return {'running': False, 'state': 'stopped', 'track': None, 'position': 0.0}
    if output == 'stopped':
        return {'running': True, 'state': 'stopped', 'track': None, 'position': 0.0}
    parts = output.split(SEP)
    if len(parts) != 7:
        raise MusicAppError('The Music app returned an unexpected answer.')
    state, title, artist, album, duration, position, persistent_id = parts
    try:
        duration, position = _number(duration), _number(position)
    except ValueError:
        raise MusicAppError('The Music app returned an unexpected answer.') from None
    track = None
    if title.strip() and 0 < duration <= 7200:
        track = {'provider': 'apple_music', 'id': persistent_id.strip()[:32], 'title': title.strip()[:200],
                 'artist': artist.strip()[:200], 'album': album.strip()[:200], 'duration': round(duration, 3)}
    return {'running': True, 'state': state if state in ('playing', 'paused') else 'paused',
            'track': track, 'position': max(0.0, position)}


class MusicApp:
    CACHE_SECONDS = 0.4  # several browser tabs polling at once share one AppleScript call

    def __init__(self, run=subprocess.run, platform=sys.platform, app=Path('/System/Applications/Music.app'),
                 clock=time.time):
        self.run, self.clock = run, clock
        self.enabled = os.getenv('APPLE_MUSIC_APP', '1') != '0'
        self.available = (self.enabled and platform == 'darwin' and Path(app).exists()
                          and shutil.which('osascript') is not None)
        self.lock = threading.Lock()
        self.last = None

    def _osascript(self, script, timeout):
        try:
            done = self.run(['osascript', '-e', script], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            # The first call waits for the user to answer macOS's "control Music" prompt.
            raise MusicAppError('Waiting for macOS permission: click OK on the prompt that asks to control Music.') from None
        except OSError:
            raise MusicAppError('Could not run AppleScript on this computer.') from None
        if done.returncode != 0:
            if '-1743' in (done.stderr or ''):
                raise MusicAppError(PERMISSION_HELP)
            raise MusicAppError('The Music app did not answer. Make sure it is open and try again.')
        return done.stdout

    def now(self):
        """What the Music app is playing. `sampled_at` (epoch s) is when `position` was read."""
        if not self.available:
            raise MusicAppError('Following the Music app needs macOS with the Music app.')
        with self.lock:  # one AppleScript at a time
            if self.last and self.clock() - self.last['received'] < self.CACHE_SECONDS:
                return self.last['value']
            started = self.clock()
            value = parse_now(self._osascript(NOW_SCRIPT, timeout=120))
            finished = self.clock()
            value['sampled_at'] = round((started + finished) / 2, 3)  # position was read mid-call
            self.last = {'received': finished, 'value': value}
            return value

    def control(self, action, position=None):
        if not self.available:
            raise MusicAppError('Following the Music app needs macOS with the Music app.')
        if action == 'seek':
            if type(position) not in (int, float) or not 0 <= position <= 7200:
                raise ValueError('Seek position must be between 0 and 7200 seconds.')
            script = f'tell application "Music" to set player position to {float(position):.3f}'
        elif action in CONTROL_SCRIPTS:
            script = CONTROL_SCRIPTS[action]
        else:
            raise ValueError('Action must be play, pause, toggle or seek.')
        if not self.now()['running']:
            raise MusicAppError('Open the Music app and start a song first.')
        with self.lock:
            self._osascript(script, timeout=10)
            self.last = None  # the next read reflects the change
        return self.now()
