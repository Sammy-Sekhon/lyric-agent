import test from 'node:test';
import assert from 'node:assert/strict';
import {SetPlayer, locate, pieces, setTimeFor, startPoint} from '../static/set-player.mjs';

// Two songs: A untouched 0-100, a beatmatched window 100-120 (B's own 10-30 s), then B from 30 s.
const SET = {
  id: 'abc', title: 'Test set', length: 200, xfade: 0.03,
  tracks: [{sha256: 'a'.repeat(64), duration: 130, gain_db: 0, file: 'a.mp3'},
           {sha256: 'b'.repeat(64), duration: 120, gain_db: -6, file: 'b.mp3'}],
  spans: [{track: 0, from: 0, to: 100.03, at: 0, fade_in: false, fade_out: true},
          {track: 1, from: 29.97, to: 120, at: 99.97 + 20, fade_in: true, fade_out: false}],
  transitions: [{index: 0, start: 100, end: 120, handoff: 112, strategy: 'bass_swap', audio: '/t0.wav',
                 a_map: {set: [100, 110, 120], track: [100, 109, 118]}, b_map: {set: [100, 110, 120], track: [10, 20, 30]}}],
};

test('locate follows A until the handoff, then B, and plain spans elsewhere', () => {
  assert.deepEqual(locate(SET, 50), {track: 0, seconds: 50, transition: null});
  assert.deepEqual(locate(SET, 105), {track: 0, seconds: 104.5, transition: 0});
  assert.deepEqual(locate(SET, 115), {track: 1, seconds: 25, transition: 0});
  const after = locate(SET, 150);
  assert.equal(after.track, 1);
  assert.ok(Math.abs(after.seconds - 60) < 1e-9);  // B at its own 30 s plays at set time 120
});

test('pieces, start points and seeking to a lyric line', () => {
  const list = pieces(SET);
  assert.deepEqual(list.map(p => p.key), ['track:0', 't:0', 'track:1']);
  assert.ok(Math.abs(list[2].gain - 0.501) < 0.001);
  assert.deepEqual(startPoint(list[0], 40), {skip: 40, offset: 40, duration: 60.03, fadeIn: false});
  assert.equal(startPoint(list[1], 0).fadeIn, false);
  assert.equal(setTimeFor(SET, 1, 60), 150);   // B's own 60 s
  assert.equal(setTimeFor(SET, 0, 20), 20);
  assert.equal(setTimeFor(SET, 1, 5), 119.97); // before B's untouched part: its first sample
});

class FakeContext {
  constructor() { this.currentTime = 10; this.started = []; this.destination = {}; }
  async resume() {}
  createGain() { const g = {gain: {value: 1, calls: [], setValueAtTime: (v, t) => g.gain.calls.push(['set', v, t]),
    linearRampToValueAtTime: (v, t) => g.gain.calls.push(['ramp', v, t])}, connect: x => x}; return g; }
  createBufferSource() {
    const src = {connect: g => g, start: (when, offset, duration) => this.started.push({key: src.buffer.key, when, offset, duration, src}),
      stop() {}};
    return src;
  }
  async decodeAudioData(bytes) { return {key: bytes}; }
}

test('playback schedules the right pieces at the right clock times', async () => {
  const ctx = new FakeContext();
  const timers = {setTimeout: () => 1, clearTimeout: () => {}};
  const loaded = [];
  const player = new SetPlayer(() => {}, {context: () => ctx, timers,
    loadTrack: async t => { loaded.push(t.file); return `track:${t.file}`; }, loadTransition: async url => `t:${url}`});
  player.load(SET);
  assert.equal(player.snapshot().set.index, 0);
  player.seek(90);
  await player.play();
  await new Promise(r => setTimeout(r, 0));
  const start = player.startCtx;
  assert.ok(!ctx.started.some(s => s.key === 'track:b.mp3'), 'B starts beyond the 25 s look-ahead');
  ctx.currentTime += 10;
  player.pump(player.run);  // the scheduler's next tick
  await new Promise(r => setTimeout(r, 0));
  ctx.currentTime -= 10;
  const byKey = Object.fromEntries(ctx.started.map(s => [s.key, s]));
  assert.ok(byKey['track:a.mp3'], 'A scheduled');
  assert.equal(byKey['track:a.mp3'].offset, 90);              // resumes inside A
  assert.ok(Math.abs(byKey['t:/t0.wav'].when - (start + 10)) < 1e-9);   // the window 10 s later
  assert.equal(byKey['t:/t0.wav'].offset, 0);
  assert.ok(Math.abs(byKey['track:b.mp3'].when - (start + 29.97)) < 1e-9);  // B's span after it
  assert.equal(byKey['track:b.mp3'].offset, 29.97);
  ctx.currentTime += 23;  // set time 112.88: past the 112 s handoff, so in B
  const snap = player.snapshot();
  assert.equal(snap.set.index, 1);
  assert.equal(snap.currentId, 'b'.repeat(64));
  player.pause();
  assert.equal(player.playing, false);
  assert.ok(Math.abs(player.position - (90 + 23 - 0.12)) < 1e-6);
  player.clear();
  assert.equal(player.snapshot().currentId, null);
});

test('a missing file surfaces as an error instead of silence', async () => {
  const ctx = new FakeContext();
  const player = new SetPlayer(() => {}, {context: () => ctx, timers: {setTimeout: () => 1, clearTimeout: () => {}},
    loadTrack: async () => { throw new Error('Add “a.mp3” in the DJ tab to play this set.'); }, loadTransition: async u => u});
  player.load(SET);
  await assert.rejects(player.play(), /Add “a.mp3”/);
  assert.equal(player.playing, false);
});
