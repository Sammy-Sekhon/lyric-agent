import test from 'node:test';
import assert from 'node:assert/strict';
import {MusicAppPlayer, sameSong} from '../static/music-app-player.mjs';
import {activeLineId} from '../static/music-player.mjs';

const track = {provider: 'apple_music', id: 'AAA', title: 'Ashke', artist: 'Karan Aujla', duration: 218};
const timers = {setTimeout: () => 1, clearTimeout: () => {}};

test('same song by id, or by title and length within 2 s', () => {
  assert.ok(sameSong(track, {...track}));
  assert.ok(sameSong(track, {...track, id: 'BBB', title: 'ASHKE', duration: 219.5}));
  assert.ok(!sameSong(track, {...track, id: 'BBB', duration: 225}));
  assert.ok(!sameSong(track, {...track, id: 'BBB', title: 'Other'}));
  assert.ok(!sameSong(track, null));
});

test('the clock advances between polls while playing, and not while paused', async () => {
  let now = 1000;
  const reply = {running: true, state: 'playing', track, position: 30, sampled_at: 999};
  const player = new MusicAppPlayer(async () => reply, async () => reply, () => {}, {clock: () => now, timers});
  player.start(); await player.poll();
  assert.equal(player.snapshot().seconds, 31);
  now = 1002.5;
  assert.equal(player.snapshot().seconds, 33.5);
  assert.equal(player.snapshot().playing, true);
  reply.state = 'paused'; await player.poll();
  assert.equal(player.snapshot().seconds, 30);
  now = 2000; reply.state = 'playing'; await player.poll();
  assert.equal(player.snapshot().seconds, 218);  // never beyond the track's end
});

test('seek and toggle go through the server; errors are kept for display', async () => {
  const sent = [];
  let reply = {running: true, state: 'paused', track, position: 0, sampled_at: 0};
  const player = new MusicAppPlayer(async () => reply, async body => { sent.push(body); return reply; }, () => {}, {clock: () => 0, timers});
  player.start(); await player.poll();
  player.seek(500); await Promise.resolve();
  assert.deepEqual(sent[0], {action: 'seek', position: 218});
  await player.toggle();
  assert.deepEqual(sent[1], {action: 'toggle'});
  const failing = new MusicAppPlayer(async () => { throw Error('permission needed'); }, async () => reply, () => {}, {timers});
  failing.start(); await failing.poll();
  assert.equal(failing.error, 'permission needed');
  assert.equal(failing.snapshot().loading, false);
  await assert.rejects(failing.toggle(), /Open the Music app/);
  player.clear();
  assert.equal(player.track, null);
});

test('timed lines follow Music app playback', () => {
  const lines = [{id: 'L001', start: 1, end: 5}];
  assert.equal(activeLineId(lines, 2, track, 'AAA', 'apple_music'), 'L001');
  assert.equal(activeLineId(lines, 2, track, 'AAA', 'youtube'), null);
});
