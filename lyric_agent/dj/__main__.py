"""Command line: analyze tracks and check how two of them would mix.

  .venv/bin/python -m lyric_agent.dj analyze SONG.mp3 [--lyrics SONG.lrc|lines.json|ARTIFACT_ID]
  .venv/bin/python -m lyric_agent.dj check A.mp3 B.mp3 [--lyrics-a ...] [--lyrics-b ...]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from . import theory


def load_lyrics(spec, duration):
    """Timed lines from an .lrc file, a JSON list [{start, end, text}], or a saved
    translation's id in the app's library. Returns [] for untimed lyrics."""
    if not spec:
        return []
    from ..core import parse_lyrics
    path = Path(spec)
    if path.suffix.lower() == '.lrc':
        lines, kind = parse_lyrics({'duration': duration, 'syncedLyrics': path.read_text(encoding='utf-8')})
        return lines if kind == 'timed' else []
    if path.suffix.lower() == '.json':
        rows = json.loads(path.read_text(encoding='utf-8'))
        return [{'start': float(r['start']), 'end': r.get('end')} for r in rows if r.get('start') is not None]
    if re.fullmatch(r'[a-f0-9]{24}', spec):
        from ..core import Store
        root = Path(__file__).resolve().parents[2]
        artifact = Store(os.getenv('LYRIC_AGENT_DB') or root / 'data' / 'lyrics.sqlite3').get(spec)
        if artifact is None:
            raise SystemExit(f'No saved translation {spec}.')
        return [l for l in artifact['lines'] if l.get('start') is not None] if artifact.get('timing') == 'timed' else []
    raise SystemExit(f'Lyrics must be .lrc, .json or a library id: {spec}')


def fmt(seconds):
    return f'{int(seconds // 60)}:{seconds % 60:04.1f}'


def summary(a):
    v, k = a['vocals'], a['key']
    first, last = (v['mask'][0][0], v['mask'][-1][1]) if v['mask'] else (None, None)
    print(f"\n{a['file']}")
    print(f"  length    {fmt(a['duration'])}   BPM {a['bpm']} ({a['beat_tracker']})   "
          f"{len(a['downbeats'])} bars")
    print(f"  key       {k['name']} = {k['camelot']}   (confidence {k['confidence']})   loudness {a['lufs']} LUFS")
    print(f"  vocals    {v['seconds']:.0f} s sung in the stem ({v['mask_source']})"
          + (f", first at {fmt(first)}, last ends {fmt(last)}" if first is not None else ', none detected'))
    print(f"  phrases   " + ' '.join(f"{p['label'][0].upper()}{p['bars']}" for p in a['phrases'])
          + '   (I intro · V vocal · B break · O outro, number = bars)')
    print(f"  timings   {a['timings']}")


def compatibility(a, b):
    tempo = theory.tempo_relation(a['bpm'], b['bpm'])
    key = theory.best_shift((a['key']['tonic'], a['key']['mode']), (b['key']['tonic'], b['key']['mode']))
    outro = [p for p in a['phrases'] if p['label'] == 'outro']
    intro = [p for p in b['phrases'] if p['label'] == 'intro']
    tail = a['duration'] - (a['vocals']['mask'][-1][1] if a['vocals']['mask'] else 0)
    head = b['vocals']['mask'][0][0] if b['vocals']['mask'] else b['duration']
    return {
        'tempo': tempo, 'strategy': theory.choose_strategy(tempo['delta'], vocals_overlap=False),
        'key': key, 'camelot': [a['key']['camelot'], b['key']['camelot']],
        'gain_b_db': round(a['lufs'] - b['lufs'], 2) if a['lufs'] is not None and b['lufs'] is not None else None,
        'a_instrumental_tail_s': round(tail, 1), 'b_instrumental_head_s': round(head, 1),
        'a_outro_bars': sum(p['bars'] for p in outro), 'b_intro_bars': sum(p['bars'] for p in intro),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m lyric_agent.dj')
    sub = parser.add_subparsers(dest='command', required=True)
    one = sub.add_parser('analyze', help='analyze one track')
    one.add_argument('track')
    one.add_argument('--lyrics')
    one.add_argument('--refresh', action='store_true')
    one.add_argument('--json', action='store_true', help='print the full analysis as JSON')
    two = sub.add_parser('check', help='how two tracks would mix')
    two.add_argument('track_a')
    two.add_argument('track_b')
    two.add_argument('--lyrics-a')
    two.add_argument('--lyrics-b')
    args = parser.parse_args(argv)
    from .analysis import analyze, with_lyrics
    log = lambda message: print(f'  … {message}', file=sys.stderr)

    def run(track, lyrics, refresh=False):
        result = analyze(track, refresh=refresh, progress=log)
        return with_lyrics(result, load_lyrics(lyrics, result['duration']))

    if args.command == 'analyze':
        result = run(args.track, args.lyrics, args.refresh)
        if args.json:
            print(json.dumps(result, indent=1))
        else:
            summary(result)
        return
    a, b = run(args.track_a, args.lyrics_a), run(args.track_b, args.lyrics_b)
    summary(a)
    summary(b)
    c = compatibility(a, b)
    t, k = c['tempo'], c['key']
    print(f"\nA → B")
    print(f"  tempo     B counted ×{t['factor']} = {t['effective_bpm']} BPM vs {a['bpm']} "
          f"({t['delta']:+.1%}) → {c['strategy']}")
    print(f"  key       {c['camelot'][0]} → {c['camelot'][1]}; best shift {k['shift']:+d} st → {k['camelot']} "
          f"({'compatible' if k['compatible'] else 'clash'}, distance {k['distance']})")
    print(f"  gain      B {c['gain_b_db']:+.1f} dB to match A" if c['gain_b_db'] is not None else '  gain      unknown')
    print(f"  room      A ends with {c['a_instrumental_tail_s']} s without vocals ({c['a_outro_bars']} outro bars); "
          f"B starts with {c['b_instrumental_head_s']} s ({c['b_intro_bars']} intro bars)")


if __name__ == '__main__':
    main()
