"""Generate matched fixed-grid and cyclic-zoom isolated Kerr MAD controls.

Run both arms with the dynbbh problem and the same MPI rank count. The default disk is the 25M
campaign disk in unchanged total-mass units. --compact selects a separate
short-inflow pilot with an inner edge at 5M and a pressure maximum at 12M.
"""

import argparse
import math
from pathlib import Path

from inputs import read_header, refine_disk, write_blocks


def control_input(reference, zoom, compact, ranks=4):
    initial_blocks = 3992 if compact else 5072
    if not 1 <= ranks <= initial_blocks:
        raise ValueError(f"Expected 1 to {initial_blocks} ranks per arm")
    b = {k: dict(reference[k]) for k in ("mesh", "meshblock", "coord", "mhd")}
    p = reference["problem"]
    disk = (
        "r_edge r_peak tilt_angle vertical_field potential_beta_min potential_r_pow "
        "potential_rho_pow potential_falloff potential_cutoff rho_min rho_pow "
        "pgas_min pgas_pow rho_max pert_amp n_param"
    ).split()
    b["problem"] = {k: p[k] for k in disk}
    b["job"] = {"basename": "isolated_mad"}
    b["problem"].update(
        initial_condition="torus", single_black_hole="true", corotating="false",
        a1=0.7, a2=0, spin_ramp="false", metric_derivative="ad",
        user_hist="true", flux_diagnostics="true", flux_monitor_ct="true",
        flux_modeled_horizons="true", flux_horizon1="true", flux_horizon2="false",
        flux_radius1=5, flux_ks_radius1=5, flux_min_cells_per_radius=3,
        flux_ntheta=64, flux_nphi=128, flux_shell_budget="false",
        flux_rsurf_inner=12 if compact else 60, flux_rsurf_outer=12 if compact else 60,
        flux_dr_surf=1,
    )
    # Match the production excision at the same fraction of the component mass.
    b["coord"].update(a=0.7, excise_1_rad=0.9, excise_2_rad=0,
                      excise_to_horizon="false", excise_shrink_to_horizon="false")
    b["mhd"]["calculate_tmunu"] = "false"
    b["adm"] = {"dynamic": "false"}
    b["time"] = dict(evolution="dynamic", integrator="rk2", cfl_number=0.4,
                     nlim=-1, tlim=5000 if compact else 100000, ndiag=200)
    b["output1"] = dict(file_type="hst", dt=1 if compact else 2, data_format="%24.16e")
    b["output2"] = dict(file_type="rst", dt=1000 if compact else 10000)
    for d in (1, 2, 3):
        b["mesh"][f"nx{d}"] = 64
    b["meshblock"].update(nx1=16 if compact else 32, nx2=16 if compact else 32, nx3=8)
    if compact:
        b["problem"].update(r_edge=5, r_peak=12)
        # Keep the outer disk and the pressure maximum resolved on the coarse
        # visit. The finest extra level around the hole can then change the CFL.
        boxes = [
            (1, 1024, 512), (2, 512, 256), (3, 256, 128), (4, 128, 64),
            (5, 64, 32), (6, 48, 16), (7, 40, 12), (8, 32, 8),
            (9, 24, 4), (10, 16, 2), (11, 2, 2),
        ]
    else:
        boxes = [
            (1, 2048, 1024), (2, 1024, 512), (3, 640, 320), (4, 384, 192),
            (5, 256, 128), (6, 96, 48), (7, 20, 20), (8, 9, 9),
            (9, 5, 5), (10, 3, 3),
        ]
    for level, xy, z in boxes:
        b[f"refined_region{level}"] = dict(level=level, x1min=-xy, x1max=xy,
                                           x2min=-xy, x2max=xy, x3min=-z, x3max=z)
    if not compact:
        # Same midplane refinement rows as the 25M production large-block grid.
        for ring in ((4, 480, 768, 64), (5, 256, 672, 48), (6, 304, 480, 16),
                     (6, 0, 352, 48), (7, 48, 288, 16), (8, 80, 152, 8)):
            refine_disk(b, *ring)
    b["mesh_refinement"] = {"refinement": "static"}
    if zoom:
        capacity = math.ceil(initial_blocks / ranks) + 32
        b["mesh_refinement"].update(
            refinement="adaptive", num_levels=boxes[-1][0] + 1, max_nmb_per_rank=capacity,
            ncycle_check=1, refinement_interval=1,
        )
        # Frozen radii are 2M and 4M. The primary dwell matches the binary 25M
        # comparison. The compact pilot visits the horizon at least once per
        # orbital period at the pressure maximum (P_K=265.6M).
        binary_period = 2 * math.pi * 25**1.5
        finest, bridge, outer = (80, 12, 128) if compact else (0.6 * binary_period, 12, 4 * binary_period)
        b["amr_criterion1"] = dict(
            method="cyclic_zoom", nlevels=3, ncenters=1, r_0=1, f_ref=8,
            r_ref_max=6 if compact else 32, f_exc=0, add_emf="true",
            trun_pow=0, trun_fac_0=finest, trun_fac_1=bridge, trun_fac_2=outer,
        )
        # These hierarchies have 128 finest children in the first capture.
        # The next capture includes every sibling of a coarsening parent and
        # reaches 320 compact or 128 primary children. Their later MPI owners
        # can change. Host storage distributes both visits round-robin.
        second_capture = 320 if compact else 128
        b["cyclic_zoom"] = dict(verbose="false", restart_reset_finest_dwell="false",
                                max_nzmb_per_dvce=min(capacity, second_capture),
                                max_nzmb_per_host=math.ceil((128 + second_capture) / ranks))
    return b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compact", action="store_true", help="use the supplemental 5M/12M torus")
    parser.add_argument("--ranks", type=int, default=4, help="number of MPI ranks per arm")
    args = parser.parse_args()
    reference = read_header(Path(__file__).with_name("aligned_reference.par"))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, zoom in (("fixed", False), ("zoom", True)):
        deck = control_input(reference, zoom, args.compact, args.ranks)
        (args.output / f"{name}.athinput").write_text(write_blocks(deck))
