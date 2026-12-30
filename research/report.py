"""Regenerate the benchmark figure. No third-party packages required."""
from pathlib import Path
from statistics import median
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1] / 'docs'
DATA = ROOT / 'data'
rows = [json.loads(line) for line in (DATA / 'engine.ndjson').read_text(encoding='utf8').splitlines()]
matrix = [json.loads(line) for line in (DATA / 'matrix.ndjson').read_text(encoding='utf8').splitlines()]
assert len(matrix) == 1431
assert len({r['series'] for r in matrix}) == 33
assert all(math.isclose(r['tokens']/r['segundos'], r['tps'], rel_tol=0.0003) for r in rows if 'modo' in r)


def get(series, mode):
    trials = [r for r in rows if r['series'] == series and r.get('modo') == mode]
    assert trials and not sum(r['divergentes'] for r in trials)
    result = median(r['tps'] for r in trials)
    print(series, mode, 'n =', len(trials), 'median =', round(result, 3))
    return result


a = get('abba-v08', 'grupos_serie')
b = get('abba-solo', 'grupos_serie')
c = get('abba-duo', 'inteiro_serie')
d = get('abba-duo', 'inteiro_pipeline')
e = get('abba-duo', 'grupos_pipeline')
print('Local change (%)', round((b/a-1)*100, 1))
print('Matrices:', len(matrix), 'records')
print('Output mismatches vs. within-run control:', sum(r.get('divergentes',0) for r in rows if 'modo' in r))
bars = [
    ('Trio IA 0.8   /   8 + single tails', a, '#96acc6'),
    ('SOMAR 0.9   /   adaptive widths', b, '#55e2c7'),
    ('Serial   /   control', c, '#96acc6'),
    ('Overlapped   /   control', d, '#82baff'),
    ('Overlapped   /   adaptive', e, '#55e2c7')
]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="560" viewBox="0 0 1120 560" role="img">',
       '<title>Local and distributed CPU inference experiments</title>',
       '<rect width="1120" height="560" rx="22" fill="#091829"/>',
       '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#f8fafc">']


def label(x, y, s, size=20, color='#f1f6fb', weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')


label(44, 48, 'SOMAR   /   CPU LAB     +     QWEN2.5  0.5B   ·   Q4_K_M', 16, '#55e2c7', 700)
label(44, 94, 'How fast did two short requests finish?', 32, weight=700)
label(44, 129, 'Median output tokens/s including prompt processing   ·   higher is better', 19, '#b8cadc')
label(44, 182, 'ONE PC     /     Windows     ·     10 rounds per version', 16, '#a7cfff', 700)
label(44, 339, 'TWO PCs     /     Linux + Windows over SSH     ·     5 rounds per strategy', 16, '#a7cfff', 700)
scale = 565 / max(r[1] for r in bars)
for i, (name, value, color) in enumerate(bars):
    y = 225 + i * 49 + (60 if i >= 2 else 0)
    label(44, y, name, 19)
    svg.append(f'<rect x="403" y="{y-19}" width="{value*scale:.1f}" height="22" rx="5" fill="{color}"/>')
    label(988, y, f'{value:.2f}', 21, color, 700)
label(44, 527, '6 output tokens per request   ·   excludes startup and external verification   ·   no dedicated GPU', 17, '#b8cadc')
svg.append('</g></svg>')
file = ROOT / 'figures' / 'benchmarks.svg'
text = '\n'.join(svg)+'\n'
if '--check' in sys.argv:
    assert file.read_text(encoding='utf8') == text
else:
    file.write_text(text, encoding='utf8')
