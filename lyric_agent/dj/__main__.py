"""Command line: analyze tracks and check how two of them would mix.

  .venv/bin/python -m lyric_agent.dj analyze SONG.mp3 [--lyrics SONG.lrc|lines.json|ARTIFACT_ID]
  .venv/bin/python -m lyric_agent.dj check A.mp3 B.mp3 [--lyrics-a ...] [--lyrics-b ...]
  .venv/bin/python -m lyric_agent.dj mix A.mp3 B.mp3 [--lyrics-a ...] [--lyrics-b ...]
        [--strategy auto|bass_swap|stem_swap|echo_out] [--out DIR] [--full-mix]
  .venv/bin/python -m lyric_agent.dj set SONG.mp3 SONG2.mp3 ... [--brief TEXT] [--model azure|local]
        [--render] [--compare]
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
    grid = a.get('grid') or {}
    steady = (f"steady grid, {len(grid['runs'])} run(s), ±{grid['median_residual_ms']} ms" if grid.get('steady')
              else 'raw tracker beats')
    print(f"  length    {fmt(a['duration'])}   BPM {a['bpm']} (start {a.get('bpm_start')}, end {a.get('bpm_end')}; "
          f"{a['beat_tracker']}, {steady})   {len(a['downbeats'])} bars")
    print(f"  key       {k['name']} = {k['camelot']}   (confidence {k['confidence']})   loudness {a['lufs']} LUFS")
    print(f"  vocals    {v['seconds']:.0f} s sung in the stem ({v['mask_source']})"
          + (f", first at {fmt(first)}, last ends {fmt(last)}" if first is not None else ', none detected'))
    print(f"  phrases   " + ' '.join(f"{p['label'][0].upper()}{p['bars']}" for p in a['phrases'])
          + '   (I intro · V vocal · B break · O outro, number = bars)')
    print(f"  timings   {a['timings']}")


def compatibility(a, b):
    tempo = theory.tempo_relation(a.get('bpm_end', a['bpm']), b.get('bpm_start', b['bpm']))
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


def mix_command(a, b, args):
    import time
    import soundfile
    from .mixer import render
    from .planner import plan as make_plan
    a['_path'], b['_path'] = args.track_a, args.track_b
    started = time.monotonic()
    plan = make_plan(a, b, args.strategy)
    print('  … Rendering', file=sys.stderr)
    audio, report = render(plan, a, b, full=args.full_mix)
    plan['render'] = report
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / 'transition_plan.json'
    wav_path = out / ('full_mix.wav' if args.full_mix else 'transition_preview.wav')
    plan_path.write_text(json.dumps(plan, indent=1))
    soundfile.write(wav_path, audio.T, 44100, subtype='PCM_24')
    cues, v, t, k = plan['cues'], plan['vocals'], plan['tempo'], plan['key']
    w0 = report['window'][0]
    print(f"\nA  {a['file']}: {a.get('bpm_end', a['bpm'])} BPM at its end, {a['key']['camelot']}, {a['lufs']} LUFS")
    print(f"B  {b['file']}: {b.get('bpm_start', b['bpm'])} BPM at its start, {b['key']['camelot']}, {b['lufs']} LUFS")
    print(f"strategy   {plan['strategy']}" + (f"  ({'; '.join(plan['reasons'])})" if plan['reasons'] else ''))
    print(f"tempo      B ×{t['factor']} = {t['effective_bpm']} vs {a.get('bpm_end', a['bpm'])} ({t['delta']:+.1%})")
    print(f"key        {k['camelot'][0]} → {k['camelot'][1]} ({'compatible' if k['compatible'] else 'clash'})")
    print(f"cues       A out at {fmt(cues['mix_out_a'])}, B in from {fmt(cues['mix_in_b'])}; "
          f"transition {fmt(cues['mix_start'])}–{fmt(cues['mix_end'])} in mix time "
          f"(preview {fmt(cues['mix_start'] - w0)}–{fmt(cues['mix_end'] - w0)})")
    if 'overlap' in plan:
        print(f"overlap    {plan['overlap']['bars']} bars, {plan['overlap']['seconds']} s; "
              f"worst stretched-bar length error {max(map(abs, report['stretch_drift_ms'].values()), default=0):.1f} ms")
    if v.get('a_vocal_fade_at') is not None:
        print(f"vocals     A's vocal fades at {fmt(v['a_vocal_fade_at'])} ({v['a_vocal_seconds_muted']} s muted)")
    print(f"vocal clash planned {v['planned_overlap_seconds']} s, rendered {report['rendered_vocal_overlap_seconds']} s → "
          f"{'PASS' if v['pass'] and report['rendered_pass'] else 'FAIL'}")
    print(f"B gain     {report['b_gain_db_applied']:+.1f} dB; peak before limiter {report['peak_before_limiter']}")
    print(f"files      {plan_path}\n           {wav_path}   ({time.monotonic() - started:.1f} s)")


def load_env():
    root = Path(__file__).resolve().parents[2]
    file = root / '.env'
    if file.exists():
        for line in file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def set_command(args, analyze, with_lyrics, log):
    from ..core import Store
    from ..providers import AzureModel, OllamaModel
    from . import setagent
    load_env()
    root = Path(__file__).resolve().parents[2]
    store = Store(os.getenv('LYRIC_AGENT_DB') or root / 'data' / 'lyrics.sqlite3')
    analyses = []
    for path in args.tracks:
        result = analyze(path, progress=log)
        result['_path'] = path
        analyses.append(result)
    links = setagent.link_library(store, analyses)
    for k, (result, link) in enumerate(zip(analyses, links)):
        lines = setagent.timed_lines(link)
        if lines:
            analyses[k] = dict(with_lyrics(result, lines), _path=result['_path'])
    model = AzureModel() if args.model == 'azure' else OllamaModel(os.getenv('LOCAL_MODEL', 'gemma4:12b'),
                                                                     os.getenv('LOCAL_MODEL_LABEL', 'Gemma 4 12B'))
    if args.model == 'azure' and not model.configured:
        raise SystemExit('Azure is not configured in .env.')

    def show(event):
        if event['kind'] == 'tool':
            shown = ', '.join(f'{k}={v}' for k, v in (event.get('args') or {}).items() if k != 'reason')
            print(f'  → {event["message"]}({shown})', file=sys.stderr)
        elif event['kind'] == 'tool_result' and not event['ok']:
            print(f'    ✗ {event["message"]}', file=sys.stderr)

    print(f'Planning a set of {len(analyses)} tracks with {args.model} …', file=sys.stderr)
    agent = setagent.SetAgent(model, analyses, links, emit=show)
    result = agent.run(args.brief)
    path = setagent.save(result, args.out)
    titles = {t['id']: t['title'] for t in result['tracks']}
    print(f"\n{result['title']}\n{result['description']}\n")
    for k, t in enumerate(result['tracks']):
        print(f"  {k + 1}. {t['id']} {t['title']}")
        if k < len(result['transitions']):
            tr = result['transitions'][k]
            p = tr['plan']
            print(f"       ↓ {p['strategy']}: out {fmt(p['cues']['mix_out_a'])}, in {fmt(p['cues']['mix_in_b'])}"
                  f" · {tr['reason']}")
    m = result['metrics']
    print(f"\nmetrics   {m}")
    print(f"agent     {result['tokens']} tokens, {result['seconds']} s, model {result['model']}")
    print(f"saved     {path}")
    if args.compare:
        by_id = {t['id']: a for t, a in zip([{'id': f'T{k + 1}'} for k in range(len(analyses))], analyses)}
        base = setagent.baseline_orders(analyses, twins=agent.twins)
        print('\ncompare   (best option per pair; None = breaks a set rule: no own time, or one song twice in a row)')
        print(f"  agent         {result['order']} {m}")
        for name in ('tempo_sorted', 'greedy'):
            print(f"  {name:<13} {base[name]} {setagent.evaluate_order(base[name], by_id, twins=agent.twins)}")
        scored = [setagent.evaluate_order(o, by_id, twins=agent.twins) for o in base['random']]
        valid = [x for x in scored if x]
        if valid:
            avg = {k: round(sum(x[k] for x in valid) / len(valid), 2) for k in valid[0] if k != 'transitions'}
            print(f"  random x{len(scored):<4}  {len(valid)} playable; mean {avg}")
    if args.render:
        import soundfile
        from .mixer import render_set
        ordered = [analyses[int(t[1:]) - 1] for t in result['order']]
        audio, timeline, reports = render_set([tr['plan'] for tr in result['transitions']], ordered)
        wav = path.with_suffix('.wav')
        soundfile.write(wav, audio.T, 44100, subtype='PCM_24')
        checks = ['PASS' if r['rendered_pass'] else 'FAIL' for r in reports]
        print(f"rendered  {wav} ({fmt(timeline['length'])}); vocal checks {checks}; level {timeline['target_lufs']} LUFS, "
              f"track gains {timeline['gains_db']} dB, peak before master limiter {timeline['peak_before_master']}")
        for k, tr in enumerate(timeline['transitions']):
            print(f"          transition {k + 1} at {fmt(tr['start'])}–{fmt(tr['end'])}")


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
    mix = sub.add_parser('mix', help='plan and render a transition from A to B')
    mix.add_argument('track_a')
    mix.add_argument('track_b')
    mix.add_argument('--lyrics-a')
    mix.add_argument('--lyrics-b')
    mix.add_argument('--strategy', default='auto', choices=['auto', 'bass_swap', 'stem_swap', 'echo_out'])
    mix.add_argument('--out', default='data/dj/out')
    mix.add_argument('--full-mix', action='store_true', help='render the whole mix, not just the transition')
    sets = sub.add_parser('set', help='let the DJ agent order a set and choose its transitions')
    sets.add_argument('tracks', nargs='+')
    sets.add_argument('--brief', default='', help='what the set should feel like')
    sets.add_argument('--model', default='azure', choices=['azure', 'local'])
    sets.add_argument('--render', action='store_true', help='render the whole set to a WAV')
    sets.add_argument('--compare', action='store_true', help='compare with non-AI orderings')
    sets.add_argument('--out', default='data/dj/sets')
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
    if args.command == 'set':
        return set_command(args, analyze, with_lyrics, log)
    a, b = run(args.track_a, args.lyrics_a), run(args.track_b, args.lyrics_b)
    if args.command == 'mix':
        return mix_command(a, b, args)
    summary(a)
    summary(b)
    c = compatibility(a, b)
    t, k = c['tempo'], c['key']
    print(f"\nA → B")
    print(f"  tempo     B counted ×{t['factor']} = {t['effective_bpm']} BPM vs {a.get('bpm_end', a['bpm'])} "
          f"({t['delta']:+.1%}) → {c['strategy']}")
    print(f"  key       {c['camelot'][0]} → {c['camelot'][1]}; best shift {k['shift']:+d} st → {k['camelot']} "
          f"({'compatible' if k['compatible'] else 'clash'}, distance {k['distance']})")
    print(f"  gain      B {c['gain_b_db']:+.1f} dB to match A" if c['gain_b_db'] is not None else '  gain      unknown')
    print(f"  room      A ends with {c['a_instrumental_tail_s']} s without vocals ({c['a_outro_bars']} outro bars); "
          f"B starts with {c['b_instrumental_head_s']} s ({c['b_intro_bars']} intro bars)")


if __name__ == '__main__':
    main()
