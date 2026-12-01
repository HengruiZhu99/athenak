"""Replay of N24-ang7 vs the original run: history rows at matching times.
usage: compare_replay.py ORIGINAL_RUN_DIR REPLAY_DIR
Prints, for every replay row, whether the z4c and scri history rows equal the original bitwise,
and otherwise the largest relative difference and the scri defects (clock, reg-Lam, reg-A) of both."""
import sys, glob
from pathlib import Path
import numpy as np

M0 = 1/3


def table(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith('#')]
    w = max(map(len, rows))
    return np.array([r for r in rows if len(r) == w], dtype=float)


def series(run, name):
    out = None
    for seg in sorted(Path(run).glob('seg-*')):
        f = seg/name
        if not f.exists() or f.stat().st_size == 0: continue
        a = table(f)
        out = a if out is None else np.vstack((out[out[:, 0] < a[0, 0]], a))
    return out


orig, rep = sys.argv[1:3]
for name in ('headon.z4c_hyperboloidal.hst', 'headon.scri.hst'):
    o = series(orig, name); r = table(Path(rep)/name)
    print(f'== {name}: replay rows {len(r)}, t/M0 {r[0, 0]/M0:.3f}..{r[-1, 0]/M0:.3f}')
    for row in r:
        i = np.argmin(abs(o[:, 0] - row[0]))
        if abs(o[i, 0] - row[0]) > 1e-9: print(f'  t {row[0]/M0:8.3f} no original row'); continue
        same = np.array_equal(o[i], row)
        rel = np.max(abs(o[i] - row)/np.maximum(abs(o[i]), 1e-300))
        extra = ''
        if name.endswith('scri.hst'):
            extra = '  orig clock/regLam/regA %.2e %.2e %.2e | replay %.2e %.2e %.2e' % (o[i, 3], o[i, 11], o[i, 12], row[3], row[11], row[12])
        else:
            h = lambda a: np.sqrt(a[7])*a[8]/9
            extra = '  orig H %.4e | replay H %.4e' % (h(o[i]), h(row))
        print(f'  t {row[0]/M0:8.3f} {"bitwise" if same else f"max rel diff {rel:.1e}"}{extra}')
