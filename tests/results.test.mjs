import test from 'node:test';
import assert from 'node:assert/strict';
import {groupLyricResults, selectionMessage} from '../static/results.mjs';

const r = (id, compatible, has_timestamps, extra = {}) => ({id, trackName: `T${id}`, compatible, has_timestamps, has_lyrics: true, ...extra});

test('results are grouped synced first, then other versions, then untimed, keeping server order', () => {
  const groups = groupLyricResults([r(1, false, false), r(2, true, true), r(3, false, true), r(4, true, true), r(5, true, false)]);
  assert.deepEqual(groups.map(g => [g.key, g.items.map(i => i.id)]),
    [['synced', [2, 4]], ['other-version', [3]], ['unsynced', [1, 5]]]);
});
test('instrumental and lyric-less records are dropped, and empty groups are omitted', () => {
  const groups = groupLyricResults([r(1, true, true), r(2, true, true, {instrumental: true}), r(3, false, false, {has_lyrics: false})]);
  assert.deepEqual(groups.map(g => g.key), ['synced']);
  assert.deepEqual(groupLyricResults([]), []);
});
test('labels and messages depend on whether the agent can listen to the file', () => {
  const listening = groupLyricResults([r(1, false, false)], true)[0];
  const reading = groupLyricResults([r(1, false, false)], false)[0];
  assert.equal(listening.label, 'Will auto-sync');
  assert.equal(reading.label, 'Reading only');
  assert.match(selectionMessage(r(1, true, true)), /synced to your file/);
  assert.match(selectionMessage(r(1, false, true), true), /time it by listening/);
  assert.match(selectionMessage(r(1, false, true), false), /won’t follow the music/);
});
