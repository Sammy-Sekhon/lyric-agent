// Title/artist for a chosen audio file: embedded ID3v2 tags first, then the filename.
const DECORATIONS = /\s*[\[(](?:official|lyrics?|lyric video|audio|video|visuali[sz]er|hd|hq|4k|explicit|clean|full song)[^\])]*[\])]/gi;

// Parse ID3v2.2–2.4 text frames from the start of an MP3. Returns {title, artist} (either may be '').
export function parseId3(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (b.length < 10 || b[0] !== 0x49 || b[1] !== 0x44 || b[2] !== 0x33) return {title: '', artist: ''};  // "ID3"
  const version = b[3], flags = b[5];
  const syncsafe = (i) => ((b[i] & 0x7f) << 21) | ((b[i + 1] & 0x7f) << 14) | ((b[i + 2] & 0x7f) << 7) | (b[i + 3] & 0x7f);
  const end = Math.min(b.length, 10 + syncsafe(6));
  let pos = 10;
  if (flags & 0x40 && version >= 3) pos += version === 4 ? syncsafe(10) : ((b[10] << 24) | (b[11] << 16) | (b[12] << 8) | b[13]) + 4;  // extended header
  const wanted = version === 2 ? {TT2: 'title', TP1: 'artist'} : {TIT2: 'title', TPE1: 'artist'};
  const idLen = version === 2 ? 3 : 4, headLen = version === 2 ? 6 : 10;
  const out = {title: '', artist: ''};
  while (pos + headLen <= end) {
    const id = String.fromCharCode(...b.subarray(pos, pos + idLen));
    if (!/^[A-Z0-9]+$/.test(id)) break;  // padding
    const size = version === 2 ? (b[pos + 3] << 16) | (b[pos + 4] << 8) | b[pos + 5]
      : version === 4 ? syncsafe(pos + 4) : ((b[pos + 4] << 24) | (b[pos + 5] << 16) | (b[pos + 6] << 8) | b[pos + 7]) >>> 0;
    const body = b.subarray(pos + headLen, Math.min(end, pos + headLen + size));
    if (wanted[id] && body.length > 1) out[wanted[id]] = decodeText(body);
    pos += headLen + size;
  }
  return out;
}

function decodeText(body) {
  const enc = body[0];
  let data = body.subarray(1);
  let text;
  if (enc === 1 || enc === 2) {  // UTF-16 with BOM / UTF-16BE
    let label = enc === 2 ? 'utf-16be' : 'utf-16le';
    if (data[0] === 0xfe && data[1] === 0xff) { label = 'utf-16be'; data = data.subarray(2); }
    else if (data[0] === 0xff && data[1] === 0xfe) { label = 'utf-16le'; data = data.subarray(2); }
    text = new TextDecoder(label).decode(data);
  } else {
    text = new TextDecoder(enc === 3 ? 'utf-8' : 'latin1').decode(data);
  }
  return text.split('\u0000')[0].trim().slice(0, 200);  // first value of multi-value frames
}

// "Karan Aujla - Ashke (Official Audio).mp3" -> {artist: 'Karan Aujla', title: 'Ashke'}
export function guessFromName(filename) {
  let name = String(filename || '').replace(/\.[a-z0-9]{2,5}$/i, '').replace(/_/g, ' ');
  name = name.replace(DECORATIONS, '').replace(/\s+/g, ' ').trim();
  const parts = name.split(/\s+[-–—|]\s+/);
  if (parts.length >= 2 && parts[0] && parts[1]) return {artist: parts[0].trim(), title: parts.slice(1).join(' - ').trim()};
  return {artist: '', title: name};
}

export async function songInfo(file) {
  const fromName = guessFromName(file?.name);
  let tags = {title: '', artist: ''};
  try { tags = parseId3(new Uint8Array(await file.slice(0, 512 * 1024).arrayBuffer())); } catch {}
  return {title: tags.title || fromName.title, artist: tags.artist || fromName.artist,
          source: tags.title || tags.artist ? 'tags' : 'filename'};
}
