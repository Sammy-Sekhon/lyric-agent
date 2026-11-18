// Follows the macOS Music app through the local server (AppleScript). The Music app plays the
// song with the user's own Apple Music subscription; this page only reads where it is.
// Same interface as LocalPlayer / YouTubePlayer: snapshot / toggle / seek / clear (+ start).

const plain = s => String(s || '').normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}\p{M}]+/gu, ' ').trim();

// Is the Music app playing the recording a translation was made for? The persistent ID can
// differ between a library copy and the streamed catalog track, so title + length also count.
export function sameSong(music, track) {
  if (!music || !track) return false;
  if (music.id && music.id === track.id) return true;
  return !!plain(music.title) && plain(music.title) === plain(track.title)
    && Math.abs(Number(music.duration) - Number(track.duration)) <= 2;
}

export class MusicAppPlayer {
  constructor(fetchNow, sendControl, onChange = () => {}, {clock = () => Date.now() / 1000, interval = () => 1000,
                                                          timers = globalThis} = {}) {
    Object.assign(this, {fetchNow, sendControl, onChange, clock, interval, timers});
    this.now = null; this.track = null; this.error = null; this.active = false; this.timer = null;
    this.changed = () => onChange(this.snapshot());
  }
  start() { if (this.active) return; this.active = true; this.poll(); }
  async poll() {
    this.timers.clearTimeout(this.timer);
    if (!this.active) return;
    try { this.apply(await this.fetchNow()); this.error = null; }
    catch (e) { this.now = null; this.track = null; this.error = e.message; }
    if (!this.active) return;
    this.changed();
    this.timer = this.timers.setTimeout(() => this.poll(), this.interval());
  }
  apply(now) { this.now = now; this.track = now?.track || null; }
  snapshot() {
    const n = this.now, t = this.track;
    let seconds = n?.position || 0;
    // Between polls, advance the clock locally (the server says when it read the position).
    if (n?.state === 'playing' && n.sampled_at) seconds += Math.max(0, this.clock() - n.sampled_at);
    if (t) seconds = Math.min(seconds, t.duration);
    return {currentId: t?.id || null, provider: 'apple_music', seconds, duration: t?.duration || 0,
            playing: n?.state === 'playing' && !!t, loading: this.active && !n && !this.error, track: t};
  }
  async toggle() {
    if (!this.now?.running || !this.track) throw Error('Open the Music app and start the song there.');
    this.apply(await this.sendControl({action: 'toggle'}));
    this.changed();
  }
  seek(seconds) {
    if (!this.track || !Number.isFinite(seconds)) return;
    const position = Math.max(0, Math.min(this.track.duration, seconds));
    this.now = {...this.now, position, sampled_at: this.clock()};  // show it right away
    this.changed();
    this.sendControl({action: 'seek', position}).then(n => { this.apply(n); this.changed(); },
                                                       e => { this.error = e.message; this.changed(); });
  }
  clear() {
    this.active = false; this.timers.clearTimeout(this.timer);
    this.now = null; this.track = null; this.error = null;
    this.changed();
  }
}
