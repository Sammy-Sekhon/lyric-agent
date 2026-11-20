"""Stem separation with Demucs (htdemucs, 4 stems), cached per audio fingerprint.

Optional dependency (requirements-dj.txt). Stems are written as 24-bit FLAC at 44.1 kHz
stereo under the ignored data directory, so a song is separated once.
"""
import hashlib
import json
import os
from pathlib import Path

SAMPLE_RATE = 44100
STEMS = ('drums', 'bass', 'other', 'vocals')
MODEL = 'htdemucs'
CACHE_DIR = Path(os.getenv('LYRIC_AGENT_DJ_CACHE', Path(__file__).resolve().parents[2] / 'data' / 'dj'))


def fingerprint(path):
    """SHA-256 of the file bytes, the same identity the app uses for local audio."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def song_dir(sha, cache_dir=None):
    folder = Path(cache_dir or CACHE_DIR) / sha
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def device():
    import torch
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_audio(path):
    """float32 array shaped (2, samples) at 44.1 kHz. Mono files are duplicated to stereo."""
    import librosa
    import numpy as np
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=False)
    audio = np.atleast_2d(audio).astype('float32')
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    return audio[:2]


def stem_paths(sha, cache_dir=None):
    folder = song_dir(sha, cache_dir) / 'stems'
    return {name: folder / f'{name}.flac' for name in STEMS}


def separate(path, sha=None, audio=None, cache_dir=None, progress=lambda message: None):
    """Paths of the four stems for `path`, running Demucs only if they are not cached."""
    import numpy as np
    import soundfile
    sha = sha or fingerprint(path)
    paths = stem_paths(sha, cache_dir)
    meta = paths['vocals'].parent / 'stems.json'
    if all(p.exists() for p in paths.values()) and meta.exists():
        return paths
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    audio = load_audio(path) if audio is None else audio
    model = get_model(MODEL)
    model.eval()
    where = device()
    progress(f'Separating stems with {MODEL} on {where}')
    mix = torch.from_numpy(np.ascontiguousarray(audio))[None]
    # Demucs expects the mix normalised; undo it afterwards so stems sum back to the mix.
    ref = mix.mean(1)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, (mix - mean) / std, device=where, progress=False)[0]
    out = (out * std + mean).cpu().numpy()
    paths['vocals'].parent.mkdir(parents=True, exist_ok=True)
    for name in STEMS:
        stem = out[model.sources.index(name)]
        if stem.shape[-1] != audio.shape[-1]:
            raise RuntimeError(f'{name} stem has {stem.shape[-1]} samples, expected {audio.shape[-1]}.')
        soundfile.write(paths[name], stem.T, SAMPLE_RATE, subtype='PCM_24')
    meta.write_text(json.dumps({'model': MODEL, 'sample_rate': SAMPLE_RATE, 'samples': int(audio.shape[-1]),
                                'device': where}))
    return paths


def load_stems(paths):
    """{name: float32 (2, samples)}; verifies every stem has the same length."""
    import soundfile
    stems = {}
    for name, path in paths.items():
        data, rate = soundfile.read(path, dtype='float32', always_2d=True)
        if rate != SAMPLE_RATE:
            raise RuntimeError(f'{name} stem is {rate} Hz, expected {SAMPLE_RATE}.')
        stems[name] = data.T
    lengths = {s.shape[-1] for s in stems.values()}
    if len(lengths) != 1:
        raise RuntimeError(f'Stem lengths differ: {sorted(lengths)}.')
    return stems
