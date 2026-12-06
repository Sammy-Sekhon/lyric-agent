// Plays a DJ set in the browser: the user's own files (untouched) and the server-rendered
// transition windows, scheduled back to back with the Web Audio clock so seams land on the
// sample. Same interface as the other players (snapshot / toggle / seek / clear) plus
// load(set) and seekTrack(index, seconds) for clicking a lyric line.

const interp = (x, xs, ys) => {
  if (x <= xs[0]) return ys[0] + (x - xs[0]);          // before the map: same speed as the track
  if (x >= xs.at(-1)) return ys.at(-1) + (x - xs.at(-1));
  let i = 0;
  while (xs[i + 1] < x) i++;
  return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]);
};

// Which track the listener is hearing at set time t, and where in that track's own time.
// Inside a transition the lyrics follow A until the handoff (A's vocal fade, B's first vocal
// or the echo drop), then B.
export function locate(set, t) {
  for (const tr of set.transitions) {
    if (t >= tr.start && t < tr.end) {
      return t < tr.handoff ? {track: tr.index, seconds: interp(t, tr.a_map.set, tr.a_map.track), transition: tr.index}
        : {track: tr.index + 1, seconds: interp(t, tr.b_map.set, tr.b_map.track), transition: tr.index};
    }
  }
  let best = set.spans[0];
  for (const span of set.spans) if (span.at <= t) best = span;
  return {track: best.track, seconds: best.from + (t - best.at), transition: null};
}

// Everything the scheduler plays, in set time.
export function pieces(set) {
  const out = set.spans.map(s => ({key: `track:${s.track}`, track: s.track, at: s.at, offset: s.from,
    duration: s.to - s.from, fadeIn: s.fade_in, fadeOut: s.fade_out, gain: 10 ** ((set.tracks[s.track].gain_db || 0) / 20)}));
  for (const tr of set.transitions) {
    out.push({key: `t:${tr.index}`, transition: tr.index, at: tr.start, offset: 0, duration: tr.end - tr.start,
      fadeIn: false, fadeOut: false, gain: 1, url: tr.audio});
  }
  return out.sort((a, b) => a.at - b.at);
}

// The part of a piece still to be heard when playback starts at set time `from`.
export function startPoint(piece, from) {
  const skip = Math.max(0, from - piece.at);
  return {skip, offset: piece.offset + skip, duration: piece.duration - skip, fadeIn: piece.fadeIn && skip === 0};
}

// Set time at which a track plays untouched at its own `seconds` (for clicking a lyric line).
export function setTimeFor(set, track, seconds) {
  const spans = set.spans.filter(s => s.track === track);
  for (const s of spans) if (seconds >= s.from && seconds <= s.to) return s.at + (seconds - s.from);
  const near = spans.reduce((a, s) => Math.abs(s.from - seconds) < Math.abs(a.from - seconds) ? s : a, spans[0]);
  return near ? near.at + Math.min(Math.max(seconds, near.from), near.to) - near.from : 0;
}

const LOOKAHEAD = 25;   // seconds scheduled in advance
const PREFETCH = 60;    // seconds decoded in advance
const MASTER_DB = -1;   // headroom: decoded MP3s can peak above full scale

export class SetPlayer {
  constructor(onChange = () => {}, {context = () => new AudioContext({latencyHint: 'playback'}),
                                    loadTrack, loadTransition, timers = globalThis} = {}) {
    Object.assign(this, {onChange, makeContext: context, loadTrack, loadTransition, timers});
    this.set = null; this.track = null; this.ctx = null; this.playing = false; this.loading = false;
    this.position = 0; this.buffers = new Map(); this.decoding = new Map(); this.sources = []; this.scheduled = new Set();
    this.run = 0;
  }

  load(set) {
    this.clear();
    this.set = set; this.list = pieces(set); this.position = 0;
    this.track = {id: set.id, provider: 'dj_set', title: set.title, duration: set.length};
    this.onChange(this.snapshot());
  }

  context() {
    if (!this.ctx) {
      this.ctx = this.makeContext();
      this.master = this.ctx.createGain();
      this.master.gain.value = 10 ** (MASTER_DB / 20);
      this.master.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  buffer(piece) {
    if (this.buffers.has(piece.key)) return Promise.resolve(this.buffers.get(piece.key));
    if (!this.decoding.has(piece.key)) {
      const ctx = this.context();
      const bytes = piece.url ? this.loadTransition(piece.url) : this.loadTrack(this.set.tracks[piece.track]);
      this.decoding.set(piece.key, Promise.resolve(bytes).then(b => ctx.decodeAudioData(b)).then(buf => {
        this.buffers.set(piece.key, buf); this.decoding.delete(piece.key); return buf;
      }, e => { this.decoding.delete(piece.key); throw e; }));
    }
    return this.decoding.get(piece.key);
  }

  now() {
    return this.playing && this.ctx ? this.startSet + (this.ctx.currentTime - this.startCtx) : this.position;
  }

  snapshot() {
    if (!this.set) return {currentId: null, provider: 'local_audio', seconds: 0, duration: 0, playing: false, loading: false, track: null};
    const t = Math.min(this.now(), this.set.length);
    const where = locate(this.set, t);
    const track = this.set.tracks[where.track];
    return {currentId: track.sha256, provider: 'local_audio', seconds: Math.max(0, where.seconds), duration: track.duration,
      playing: this.playing, loading: this.loading, track: this.track,
      set: {seconds: t, length: this.set.length, index: where.track, transition: where.transition}};
  }

  async toggle() { return this.playing ? this.pause() : this.play(); }

  async play() {
    if (!this.set) return;
    if (this.position >= this.set.length - 0.05) this.position = 0;
    const ctx = this.context();
    const run = ++this.run;
    this.loading = true; this.onChange(this.snapshot());
    try {
      await ctx.resume?.();
      // Decode what starts the playback before the clock starts.
      const first = this.list.filter(p => p.at <= this.position + 1 && p.at + p.duration > this.position);
      await Promise.all(first.map(p => this.buffer(p)));
    } catch (e) {
      this.loading = false; this.onChange(this.snapshot()); throw e;
    }
    if (run !== this.run) return;
    this.loading = false; this.playing = true;
    this.startSet = this.position; this.startCtx = ctx.currentTime + 0.12;
    this.scheduled = new Set();
    this.pump(run);
    this.onChange(this.snapshot());
  }

  // Schedule pieces starting within the look-ahead, decode further ahead, free old buffers.
  pump(run) {
    if (run !== this.run || !this.playing) return;
    const t = this.now();
    if (t >= this.set.length) { this.pause(); this.position = this.set.length; this.onChange(this.snapshot()); return; }
    for (const p of this.list) {
      const ends = p.at + p.duration;
      if (ends <= t || p.at > t + PREFETCH) continue;
      this.buffer(p).then(buf => { if (p.at <= this.now() + LOOKAHEAD) this.schedule(p, buf, run); }).catch(() => {});
    }
    for (const key of this.buffers.keys()) {
      const p = this.list.find(x => x.key === key && x.at + x.duration > t - 5 && x.at < t + PREFETCH);
      if (!p) this.buffers.delete(key);
    }
    this.timer = this.timers.setTimeout(() => this.pump(run), 1000);
  }

  schedule(piece, buf, run) {
    if (run !== this.run || !this.playing || this.scheduled.has(piece.key)) return;
    const ctx = this.ctx;
    const startAt = this.startSet + Math.max(0, ctx.currentTime + 0.02 - this.startCtx);  // earliest set time we can still hit
    const part = startPoint(piece, Math.max(this.startSet, startAt));
    if (part.duration <= 0.01) return;
    this.scheduled.add(piece.key);
    const when = this.startCtx + (piece.at + part.skip - this.startSet);
    const fade = this.set.xfade || 0.03;
    const src = ctx.createBufferSource(); src.buffer = buf;
    const g = ctx.createGain();
    if (part.fadeIn) { g.gain.setValueAtTime(0, when); g.gain.linearRampToValueAtTime(piece.gain, when + fade); }
    else g.gain.setValueAtTime(piece.gain, when);
    if (piece.fadeOut) {
      g.gain.setValueAtTime(piece.gain, when + part.duration - fade);
      g.gain.linearRampToValueAtTime(0, when + part.duration);
    }
    src.connect(g).connect(this.master);
    src.start(when, part.offset, part.duration);
    this.sources.push(src);
    src.onended = () => { this.sources = this.sources.filter(s => s !== src); };
  }

  stopSources() {
    this.timers.clearTimeout(this.timer);
    for (const s of this.sources) { try { s.stop(); } catch {} }
    this.sources = []; this.scheduled = new Set();
  }

  pause() {
    this.run++;
    if (this.playing) this.position = Math.min(this.now(), this.set?.length || 0);
    this.playing = false; this.loading = false; this.stopSources();
    this.onChange(this.snapshot());
  }

  seek(t) {
    if (!this.set) return;
    const wasPlaying = this.playing;
    if (wasPlaying) { this.run++; this.playing = false; this.stopSources(); }
    this.position = Math.min(Math.max(0, t), this.set.length);
    if (wasPlaying) this.play(); else this.onChange(this.snapshot());
  }

  seekTrack(index, seconds) { if (this.set) this.seek(setTimeFor(this.set, index, seconds)); }

  clear() {
    this.run++; this.playing = false; this.loading = false; this.stopSources();
    this.buffers.clear(); this.decoding.clear(); this.set = null; this.track = null; this.position = 0;
  }
}
