# N24 seven-point transients: replay and localisation tools

Run: Aurora `evolve-all-components-20261127/binary/N24-ang7` (executable `athena-69ecd2c3b`,
96 ranks, `angular_stencil_points = 7`). Two transients in the scri defects and constraint norms,
at history rows t = 15.0 M0 (cycle 5328) and 28.75 M0 (cycle 10212), plus one abort
("Invalid native hyperboloidal bulk RHS", cycle 22782, rank 29).

## Scripts (run on Aurora next to the toolkit)

| File | Purpose |
|---|---|
| `replay.pbs` | 16-node job: two 8-node replays of the production run from the checkpoints before each event (cycles 4440 and 9768), same executable, separate directories |
| `replay-checksum.pbs` | 8-node replay of the cycle-9768 window with the diagnostic build of this branch and `ATHENA_MULTIRATE_CHECKSUM=1` |
| `compare_replay.py` | history rows (`.hst`) of a replay against the original run, bitwise, matched by time |
| `compare_scri.py` | scri output shards, bitwise per rank, matched by record cycle; masks the epoch file name (bytes 80-134) and the trailing `preparation_seconds` (last 16 bytes), which differ between runs |
| `compare_points.py` | point-wise difference of the scri shards (surface, edge and bulk samples): largest difference with field, block gid, indices, owner rank and position |
| `compare_rst.py` | block-wise difference of two restart checkpoints at the same cycle (chart 0 = Cartesian, 1-6 = shell patches) |

`compare_rst.py` imports `toolkit_histories.py`, a copy of `toolkit/histories.py` of the
convergence toolkit; `compare_points.py` uses `toolkit/scri_source/scri_reader.py`.

## Findings (2026-12-01)

- Replays from the preceding checkpoints are bitwise deterministic (history rows and scri shards
  identical to the original) up to the event window, and do not reproduce either event.
- The original run's evolved state was disturbed (not only its output): rows after the event
  differ from the clean replay (constraint norm 1.6e-5 relative at B), and the difference decays
  (~2x per 74 cycles; scri data 6.8e-5 -> 9.5e-6 over 300 cycles).
- Event B: shards identical through cycle 10104, roundoff-level (1e-12) differences everywhere at
  10116, localised difference from 10128 (6e-8, growing to 6.8e-5 at 10164). Checkpoints at cycle
  10656: the 1036 Cartesian blocks are bitwise identical; the shell difference peaks at 6.1e-5 at the
  interface of radial blocks 10/11 (r = 0.94) of the +x patch, angular cell (k, j) = (2, 19), with
  smaller values in the -z and adjacent patches.
- Event A: shards identical through 5280, localised from 5316, 1.2e-2 at 5328. Checkpoints at cycle
  5328: peak 4.8e-2 at the interface of radial blocks 9/10 (r = 0.91) of the +x patch, angular
  cell (20, 9); 1e-5 across the seam in +z; roundoff elsewhere.
- The three incidents ran on disjoint node sets (x4004*, x4502*, x4113*/x4107*).
- Code reading at 69ecd2c3b found no ordering race in the record exchange, the mapped seam halo,
  the host scri path or the tracker buffers. Planned record packets carry no header or checksum
  (`multirate_exchange.cpp` `header = p.planned ? 0 : kHeader`), so a corrupted packet is accepted
  silently. Both disturbances are centred on an interface between two radial blocks, whose ghost
  data arrive as such packets.

## Checksum validation (job 9146516, 8 nodes)

`athena-6b4d5deec` (this branch) with `ATHENA_MULTIRATE_CHECKSUM=1`, replayed from the cycle-9768
checkpoint to cycle 10624: history rows bitwise identical to the clean replay (the diagnostic does
not perturb the solution), wall time per cycle unchanged within noise, 199,250,280 planned packets
verified on 96 ranks with 0 mismatches. At the observed incident rate (3 in 42624 cycles) a
window of this length is expected to contain ~0.05 incidents, so this validates the detector but
does not test the transport hypothesis. To test it, run the remaining production-length segments
(or a repeat of the N24 seven-point run) with the variable set and look for
`MULTIRATE_CHECKSUM_MISMATCH` in `run.log`.
