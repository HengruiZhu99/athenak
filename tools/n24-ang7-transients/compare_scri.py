"""Bitwise comparison of scri output shards between the original run and a replay, matched by record cycle.
usage: compare_scri.py REPLAY_DIR CYCLE_MIN CYCLE_MAX ORIGINAL_SEG_DIR [...]
Shard header: b"record" followed by the int64 cycle; the epoch file name (bytes 80-134) and the
trailing preparation_seconds double (last 16 bytes) differ between runs and are masked."""
import sys, struct
from pathlib import Path
def cycle(p):
    b = p.read_bytes()[:400]; k = b.index(b"record") + 6
    return struct.unpack_from("<q", b, k)[0]
def index_map(d, lo, hi):
    out = {}
    for p in Path(d).glob("headon.scri.o20.*.r00000000.scri"):
        if "epoch" in p.name: continue
        c = cycle(p)
        if lo <= c <= hi: out[c] = int(p.name.split(".")[3])
    return out
def payload(p):
    b = bytearray(p.read_bytes()); b[80:135] = bytes(55); b[-16:] = bytes(16); return bytes(b)
rep_dir = Path(sys.argv[1]); lo, hi = int(sys.argv[2]), int(sys.argv[3])
rep = index_map(rep_dir, lo, hi); orig = {}
for d in sys.argv[4:]:
    for c, i in index_map(d, lo, hi).items(): orig[c] = (Path(d), i)
for c in sorted(rep):
    if c not in orig: print(f"cycle {c}: no original"); continue
    od, oi = orig[c]; ri = rep[c]; diff = []
    for r in range(96):
        a = rep_dir/f"headon.scri.o20.{ri:08d}.r{r:08d}.scri"; b = od/f"headon.scri.o20.{oi:08d}.r{r:08d}.scri"
        if payload(a) != payload(b): diff.append(r)
    print(f"cycle {c} (t/M0 {c*0.0009384384384384384*3:.3f}): {96-len(diff)} identical, {len(diff)} differ" + (f"  ranks {diff}" if diff else ""), flush=True)
