# Gauge blend placement for the quasi-circular binary (N12, 2026-12-04)

## Problem

With the default blend between the outer hyperboloidal gauge and the inner telegrapher gauge
(`gauge_begin_fraction = .35`, `gauge_end_fraction = .65`, compact radius 0.766 to 0.874) a lapse
front is launched at t = 0 near radius 0.82. The reference slice has K different from zero there
(K switches on between 0.78 and 0.87), and the stationary gauge source cancels only the outer part
of the blended right-hand side, so the inner part acts on the reference state. The front reaches the
inner boundary of the transition (0.64) at about 9.5 M0 and the punctures at 17 to 20 M0, where the
coordinate separation dips from 0.216 to 0.188 and the orbital frequency doubles. A single hole on
exact reference data shows the same front, so it is a property of the scheme, not of the binary data.

## Change

Place the blend where K of the reference slice is close to zero:

    <z4c_hyperboloidal>
    gauge_begin_fraction = .26     # 0.734
    gauge_end_fraction   = .50     # 0.820

The fractions are runtime parameters since a0bb41bb3. The compiled defaults are unchanged, so
existing runs and checkpoints keep their gauge. `gauge_begin_fraction` must stay above
`omega_fraction` (.25).

## Evidence (N12 only)

Runs on the same mesh (fixed refinement band, f0edecb16) and the same initial data:

| run | blend | reached | outcome |
|---|---|---|---|
| G12-base | 0.766 to 0.874 (default) | 27.9 M0 | stable, front present |
| G12A | 0.737 to 0.777 (.27/.38) | 23.9 M0, stopped | no front, but unstable: clock defect at scri and exterior constraints grow about 7x per 3 M0 from 6 M0. About 6 radial cells across the blend. Do not use. |
| G12C | 0.734 to 0.820 (.26/.50) | 45.6 M0 | stable, no front |

G12C against G12-base:

- lapse change at radius 0.63 below 4e-3 throughout, against 6e-2 to 8e-2;
- separation and orbital frequency smooth through 15 to 25 M0 (`trajectory_old_new.png`);
- exterior constraints flat from 6 to 45 M0: H 1.1e-3 to 1.3e-3, M 2.7e-4 to 3.6e-4,
  Theta 1.6e-5 to 1.9e-5 (default blend at 22 M0: 2.7e-3, 2.7e-3, 7.7e-4);
- scri compatibility defects lower by 3 to 20 (`scri_old_new.png`);
- the outer zone (radius 0.9 to 1) moves away from the reference until about 24 M0 (conformal
  factor near scri off by 1.3e-2), reverses, and is stationary from about 40 M0.

## Not shown

- N16 and N24, and anything beyond 45.6 M0.
- The coordinate separation rises from 0.215 to 0.2315 over the run; not attributed.
- One history row in G12A and one in G12C has a non-finite exterior volume (and therefore exterior
  norms); neighbouring rows are finite. Cause not found. It does not occur in G12-base.
- G12A and G12C ran with the series driver's transient ratio test effectively off
  (`rogue_ratio = 1e9`), because the ratio fires spuriously when scri defects start near zero.

## Files

- `N12-old-blend.athinput`, `N12-new-blend.athinput`: decks of G12-base and G12C.
- `executables.sha256`: executables used (a0bb41bb3 for G12A and G12C, 9c75e2b50 then 65bef574e for G12-base; these differ only in the diagnostic).
- `data/<run>.hst.txt`: constraint history; `data/<run>.scri.hst`: scri defects (column names in
  `plot_traj.py`); `data/<run>.co?.txt`: puncture tracks, every tenth step. Time unit is M0/3.
- `plot_traj.py`: makes both figures from `data/`.
