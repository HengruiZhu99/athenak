"""Point-wise difference of scri shards (original vs replay) at given cycles.
usage: compare_points.py REPLAY_DIR ORIG_SEG_DIR CYCLE [CYCLE ...]
For each cycle prints, over the ranks that hold scri data, the largest |original - replay| in the
surface, edge and bulk sample states, with field name, block gid, indices, owner rank and position."""
import sys, struct
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"toolkit/scri_source"))
import scri_reader as R
def cycle(p):
    b = p.read_bytes()[:400]; k = b.index(b"record") + 6
    return struct.unpack_from("<q", b, k)[0]
def index_map(d, ranks=(12,)):
    out = {}
    for p in Path(d).glob("headon.scri.o20.*.r00000012.scri"):
        if "epoch" in p.name: continue
        out[cycle(p)] = int(p.name.split(".")[3])
    return out
rep, org = Path(sys.argv[1]), Path(sys.argv[2])
ri, oi = index_map(rep), index_map(org)
fields = None
for c in map(int, sys.argv[3:]):
    rows = []
    for rank in range(12, 18):
        a, ea = R.load(rep/f"headon.scri.o20.{ri[c]:08d}.r{rank:08d}.scri")
        b, eb = R.load(org/f"headon.scri.o20.{oi[c]:08d}.r{rank:08d}.scri")
        if fields is None: fields = [l for l in ea["fields"].split("\n") if l.strip()]
        for kind in ("surface", "edge", "bulk"):
            d = np.abs(b[kind+"_state"] - a[kind+"_state"])
            if not d.any(): continue
            p, f = np.unravel_index(np.argmax(d), d.shape)
            ids = ea[kind+"_ids"][p].astype(int).tolist(); g = ea[kind+"_geometry"][p]
            pos = g[0:3] if kind == "surface" else g[3:6]
            rows.append((d.max(), kind, rank, fields[f] if f < len(fields) else f, ids, np.round(pos, 3).tolist(), int((d > 1e-3*d.max()).any(axis=1).sum()), len(d)))
    rows.sort(key=lambda r: -r[0])
    print(f"== cycle {c}: {len(rows)} (rank, kind) groups differ")
    for r in rows[:8]:
        print(f"   {r[0]:.2e} {r[1]:7s} file-rank {r[2]} field {r[3]:>14s} ids(block,i,j,k,owner) {r[4]} pos {r[5]}  points>1e-3max: {r[6]}/{r[7]}")
