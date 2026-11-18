import test from 'node:test';
import assert from 'node:assert/strict';
import {parseId3, guessFromName} from '../static/tags.mjs';

function frame(id, text, enc = 3, version = 3) {
  const body = enc === 1 ? [1, 0xff, 0xfe, ...[...text].flatMap(c => [c.charCodeAt(0) & 0xff, c.charCodeAt(0) >> 8])]
    : [enc, ...new TextEncoder().encode(text)];
  const n = body.length;
  const size = version === 4 ? [(n >> 21) & 0x7f, (n >> 14) & 0x7f, (n >> 7) & 0x7f, n & 0x7f] : [n >> 24, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff];
  return [...new TextEncoder().encode(id), ...size, 0, 0, ...body];
}
function tag(frames, version = 3) {
  const body = frames.flat().concat(new Array(32).fill(0));  // padding
  const n = body.length;
  return new Uint8Array([0x49, 0x44, 0x33, version, 0, 0, (n >> 21) & 0x7f, (n >> 14) & 0x7f, (n >> 7) & 0x7f, n & 0x7f, ...body]);
}

test('reads title and artist from ID3v2.3 and v2.4 tags, including Gurmukhi', () => {
  assert.deepEqual(parseId3(tag([frame('TIT2', 'ਅਸ਼ਕੇ'), frame('TPE1', 'Karan Aujla')])), {title: 'ਅਸ਼ਕੇ', artist: 'Karan Aujla'});
  assert.deepEqual(parseId3(tag([frame('TPE1', 'GIMS', 3, 4), frame('TIT2', 'Seya', 3, 4)], 4)), {title: 'Seya', artist: 'GIMS'});
});
test('decodes UTF-16 frames and ignores other frames', () => {
  assert.deepEqual(parseId3(tag([frame('TALB', 'Album'), frame('TIT2', 'Tití Me Preguntó', 1)])), {title: 'Tití Me Preguntó', artist: ''});
});
test('files without ID3 give empty fields', () => {
  assert.deepEqual(parseId3(new Uint8Array([0xff, 0xfb, 0x90, 0x64, 0, 0, 0, 0, 0, 0, 0])), {title: '', artist: ''});
});
test('filenames like "Artist - Title (Official Audio)" are split and cleaned', () => {
  assert.deepEqual(guessFromName('Karan Aujla - Ashke (Official Audio).mp3'), {artist: 'Karan Aujla', title: 'Ashke'});
  assert.deepEqual(guessFromName('The_Weeknd_-_Blinding_Lights_[Lyrics].m4a'), {artist: 'The Weeknd', title: 'Blinding Lights'});
  assert.deepEqual(guessFromName('295.mp3'), {artist: '', title: '295'});
});
