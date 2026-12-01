"""Block-wise difference of two restart checkpoints of the same run at the same cycle.
usage: compare_rst.py A.rst B.rst
Prints the cycle, the number of blocks that differ, and the blocks with the largest max |A-B| over
interior cells (any of the 39 variables), with chart (0 Cartesian, 1-6 shell patches), radial
block index, level, the variable and the cell (k, j, i) of the maximum."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from toolkit_histories import header, dims, NVAR
a, b = map(Path, sys.argv[1:3])
ha, hb = header(a), header(b)
assert ha["cycle"] == hb["cycle"] and np.array_equal(ha["loc"], hb["loc"]) and ha["stride"] == hb["stride"], "different layout"
n, o, rad, endpoint = dims(ha); s = n + 2*o
print("cycle", ha["cycle"], "t/M0", ha["t"], "blocks", len(ha["loc"]), "n", n, "ghost", o, flush=True)
A = np.memmap(a, mode="r", dtype="=f8", offset=ha["offset"], shape=(len(ha["loc"]), ha["stride"]//(NVAR*8), NVAR))
B = np.memmap(b, mode="r", dtype="=f8", offset=hb["offset"], shape=(len(hb["loc"]), hb["stride"]//(NVAR*8), NVAR))
rows = []
for gid, loc in enumerate(ha["loc"]):
    x = np.asarray(A[gid, :s**3]).reshape(s, s, s, NVAR)[o:o+n, o:o+n, o:o+n]
    y = np.asarray(B[gid, :s**3]).reshape(s, s, s, NVAR)[o:o+n, o:o+n, o:o+n]
    d = np.abs(x - y)
    if not d.any(): continue
    k, j, i, v = np.unravel_index(np.argmax(d), d.shape)
    rows.append((float(d.max()), gid, loc.tolist(), int(v), (int(k), int(j), int(i)), int((d.max(axis=3) > 1e-3*d.max()).sum())))
rows.sort(key=lambda r: -r[0])
print("blocks that differ:", len(rows), "of", len(ha["loc"]))
for r in rows[:25]:
    print(f"  {r[0]:.2e} gid {r[1]:5d} loc(i,j,k,level,chart) {r[2]} var {r[3]:2d} cell(k,j,i) {r[4]} cells>1e-3max {r[5]}")
charts = {}
for r in rows: charts.setdefault(r[2][4], []).append(r[0])
for c, v in sorted(charts.items()): print(f"  chart {c}: {len(v)} blocks differ, max {max(v):.2e}, median {np.median(v):.2e}")
