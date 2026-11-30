"""Compare M=1, chi=+0.7 fixed and cyclic single-hole MAD control histories.

Examples
--------
python3 isolated_comparison.py fixed.user.hst cyclic.user.hst --settle-time 48 --plot horizon.png

All times refer to the isolated hole's GM/c^3. Set --late-start to the start
of an independently justified candidate equilibrium window to split it from
the initial transient. Crossing a single-hole reference value does not
establish saturation.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vis/python"))
from athena_read import hst


FLUX = "phiB_BH1_Kerr"
MDOT = "M0_net_in_moving_BH1_Kerr"
VALID = "valid_BH1_Kerr"
KS5_FLUX = "phiB_BH1_KS5"
KS5_VALID = "valid_BH1_KS5"
GAUSSIAN = math.sqrt(4 * math.pi)
PHI_ROUNDOFF = 64 * np.finfo(float).eps * 62.1
REFERENCES = {
    "Narayan2022_ideal": {"phi": 62.1, "window_M": [50000, 100000], "url": "https://doi.org/10.1093/mnras/stac285"},
    "Chael2025_ideal": {"phi": 60.5, "window_M": [15000, 20000], "url": "https://doi.org/10.1093/mnras/staf200"},
    "Chael2025_radiative": {"phi": 57.8, "window_M": [15000, 20000], "url": "https://doi.org/10.1093/mnras/staf200"},
}


def load_series(history, cyclic):
    """Return sampled values; keep rejected endpoints explicit for both channels."""
    t = np.asarray(history["time"], dtype=float)
    if t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Each branch needs at least two finite increasing history times")
    if any(key.endswith("_BH2_Kerr") for key in history):
        raise ValueError("A paired isolated control must contain only the primary horizon")
    flux, rate = history[FLUX], history[MDOT]
    good = (history[VALID] == 1) & np.isfinite(flux) & (flux >= 0) & np.isfinite(rate)
    phi = np.full(t.size, np.nan)
    pos = good & (rate > 0)
    phi[pos] = GAUSSIAN * flux[pos] / np.sqrt(rate[pos])  # M_BH = 1
    if cyclic:
        zone, event = history["zoom_zone"], history["zoom_event"]
    else:
        zone = history.get("zoom_zone", np.zeros_like(t))
        event = history.get("zoom_event", np.zeros_like(t))
        if np.any(np.isfinite(zone) & (zone != 0)) or np.any(np.isfinite(event) & (event != 0)):
            raise ValueError("Fixed branch contains zoom events or coarse zones")
    # An absent schema segment is unavailable, even if its neighbors are qualified.
    valid_event = np.isfinite(event) & (event >= 0) & (event == np.floor(event))
    valid_zone = np.isfinite(zone) & (zone >= 0) & (zone == np.floor(zone))
    if np.any(np.diff(event[valid_event]) < 0):
        raise ValueError("Zoom event counter decreased in the retained history branch")
    ct = {k: history[k] for k in ("ct_nonfinite", "ct_divB_relative", "ct_face_B_max")
          if k in history}
    series = {"t": t, "ct": ct, "flux": flux, "rate": rate, "phi": phi, "good": good,
              "zone": zone, "event": event, "known": valid_event & valid_zone}
    if KS5_FLUX in history and KS5_VALID in history:
        kflux = history[KS5_FLUX]
        series["ks5"] = np.where((history[KS5_VALID] == 1) & (kflux >= 0), kflux, np.nan)
    return series


def bracket(series, knots, max_gap):
    """Piecewise-linear values at interval midpoints; no extrapolation or gap filling."""
    t = series["t"]
    mid = knots[:-1] + np.diff(knots) * 0.5
    idx = np.searchsorted(t, mid, side="right") - 1
    idx = np.clip(idx, 0, len(t) - 2)
    width = t[idx + 1] - t[idx]
    represented = ((knots[:-1] >= t[idx]) & (knots[1:] <= t[idx + 1]) & (width <= max_gap)
                   & series["known"][idx] & series["known"][idx + 1]
                   & (series["zone"][idx] == series["zone"][idx + 1])
                   & (series["event"][idx] == series["event"][idx + 1]))
    good = represented & series["good"][idx] & series["good"][idx + 1]
    frac = (mid - t[idx]) / width
    values = {}
    for key in ("flux", "rate", "phi", "ks5"):
        if key not in series:
            continue
        # Interpolate the per-snapshot ratio itself to integrate the literature statistic.
        x, y = series[key][idx], series[key][idx + 1]
        val = np.full(len(idx), np.nan)
        ok = good & np.isfinite(x) & np.isfinite(y)
        val[ok] = (1 - frac[ok])*x[ok] + frac[ok]*y[ok]
        values[key] = val
    return values, good, idx


def statistics(vals, dt, raw, normalized, selection=slice(None)):
    dt = dt[selection]
    def avg(key, mask):
        if not np.any(mask):
            return None
        return float(np.average(vals[key][selection][mask], weights=dt[mask]))

    flux, rate = avg("flux", raw), avg("rate", raw)
    return {
        "raw_exposure_M": float(dt[raw].sum()),
        "positive_rate_exposure_M": float(dt[normalized].sum()),
        "mean_half_unsigned_flux_HL": flux,
        "mean_net_horizon_mdot": rate,
        "mean_instantaneous_phi": avg("phi", normalized),
        "phi_from_mean_flux_and_rate": GAUSSIAN*flux/math.sqrt(rate) if rate is not None and rate > 0 else None,
    }


def fixed_onsets(fixed, end, max_gap, hold=12.0):
    """Observable onset from qualified fixed samples, confirmed without look-ahead."""
    t = fixed["t"]
    good = fixed["good"] & fixed["known"] & (fixed["zone"] == 0) & (t <= end)
    adjacent = good[:-1] & good[1:] & (np.diff(t) <= max_gap)
    baseline = fixed["rate"][0] if t[0] == 0 and good[0] and fixed["rate"][0] > 0 else None

    def first_run(above):
        intervals = adjacent & above[:-1] & above[1:]
        starts = np.flatnonzero(intervals & ~np.r_[False, intervals[:-1]])
        ends = np.flatnonzero(intervals & ~np.r_[intervals[1:], False]) + 1
        for left, right in zip(starts, ends):
            if t[right] - t[left] >= hold:
                confirm = np.searchsorted(t, t[left] + hold)
                return float(t[left]), float(t[confirm])
        return None, None

    onsets = {}
    for threshold in (0.5, 1.0, 2.0):
        start, confirmed = first_run(fixed["phi"] >= threshold)
        onsets[f"fixed_phi_ge_{threshold:g}"] = {
            "threshold": threshold, "first_sample_M": start, "confirmed_M": confirmed,
        }
    threshold = None if baseline is None else float(10*baseline)
    start, confirmed = first_run(fixed["rate"] > threshold) if threshold is not None else (None, None)
    onsets["fixed_mdot_gt_10x_initial"] = {
        "initial_net_mdot_at_t0": None if baseline is None else float(baseline),
        "threshold": threshold, "first_sample_M": start, "confirmed_M": confirmed,
    }
    start, confirmed = (first_run((fixed["phi"] >= 1) & (fixed["rate"] > threshold))
                        if threshold is not None else (None, None))
    onsets["fixed_phi_ge_1_and_mdot_gt_10x_initial"] = {
        "phi_threshold": 1.0, "net_mdot_threshold": threshold,
        "first_sample_M": start, "confirmed_M": confirmed,
    }
    return onsets


def compare(fixed, cyclic, start=None, end=None, settle=0.0, max_gap=3.0, late_start=None,
            reporting_windows=()):
    """Use the union of both time grids, windows and settling cuts for exact common exposure."""
    tf, tc = fixed["t"], cyclic["t"]
    lo, hi = max(tf[0], tc[0]), min(tf[-1], tc[-1])
    start = lo if start is None else start
    end = hi if end is None else end
    if not (lo <= start < end <= hi):
        raise ValueError(f"Choose an interval in the common history range [{lo}, {hi}]")
    if not (math.isfinite(settle) and settle >= 0 and math.isfinite(max_gap) and max_gap > 0):
        raise ValueError("Settling time must be nonnegative and maximum allowed gap positive")
    if late_start is not None and not math.isfinite(late_start):
        raise ValueError("Candidate late start must be finite")
    for lower, upper in reporting_windows:
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError("Reporting windows need finite, increasing bounds")

    z, e = cyclic["zone"], cyclic["event"]
    # A return time is bracketed by two consecutive telemetry samples. Use the later
    # one, so the settling cut never starts before a known finest state. If a gap
    # hides the start of a visit, do not assign an early/relaxed phase to it.
    adjacent = (cyclic["known"][:-1] & cyclic["known"][1:] & (np.diff(tc) <= max_gap)
                & (np.diff(e) == 1))
    enters = np.flatnonzero(adjacent & (z[1:] == 0) & (z[:-1] > 0)) + 1
    leaves = np.flatnonzero(adjacent & (z[:-1] == 0) & (z[1:] > 0))
    onsets = fixed_onsets(fixed, end, max_gap)
    extra_knots = [start, end, (start + end) / 2]
    extra_knots.extend(cut for span in reporting_windows for cut in span)
    extra_knots.extend(row["confirmed_M"] for row in onsets.values() if row["confirmed_M"] is not None)
    if late_start is not None and start < late_start < end:
        extra_knots += [late_start, (late_start + end) / 2]
    knots = np.unique(np.concatenate((tf, tc, extra_knots, tc[enters] + settle)))
    knots = knots[(knots >= start) & (knots <= end)]
    dt = np.diff(knots)
    mid = knots[:-1] + dt/2
    vf, gf, _ = bracket(fixed, knots, max_gap)
    vc, gc, ic = bracket(cyclic, knots, max_gap)
    paired = gf & gc & (z[ic] == 0)
    ppos = paired & np.isfinite(vf["phi"]) & np.isfinite(vc["phi"])
    latest = np.searchsorted(enters, ic, side="right") - 1
    enter_t = np.full_like(mid, np.nan)
    if len(enters):
        entry = enters[np.maximum(latest, 0)]
        observed = (latest >= 0) & (e[entry] == e[ic])
        enter_t[observed] = tc[entry[observed]]
    early = mid < enter_t + settle
    relaxed = mid >= enter_t + settle
    after_event = e[ic] > 0

    def matched(mask, selection=slice(None)):
        summary = {name: statistics(v, dt, mask & paired[selection], mask & ppos[selection],
                                    selection)
                   for name, v in (("fixed", vf), ("cyclic", vc))}
        # Report signed differences as well; a relative difference is undefined
        # during the unmagnetized startup when the reference flux vanishes.
        summary["cyclic_minus_fixed"] = {}
        ref_phi = summary["fixed"]["mean_instantaneous_phi"]
        for key in ("mean_net_horizon_mdot", "mean_half_unsigned_flux_HL", "mean_instantaneous_phi"):
            ref, value = summary["fixed"][key], summary["cyclic"][key]
            difference = value - ref if ref is not None and value is not None else None
            reliable_scale = key == "mean_net_horizon_mdot" or (ref_phi is not None and ref_phi > PHI_ROUNDOFF)
            summary["cyclic_minus_fixed"][key] = {
                "difference": difference,
                "fraction_of_fixed": difference/abs(ref) if difference is not None and ref and reliable_scale else None,
            }
        if "ks5" in vf and "ks5" in vc:
            base = mask & ppos[selection]
            use = base & np.isfinite(vf["ks5"][selection]) & np.isfinite(vc["ks5"][selection])
            weights = dt[selection][use]
            support = {"common_exposure_M": float(weights.sum()),
                       "omitted_horizon_exposure_M": float(dt[selection][base & ~use].sum())}
            for label, values in (("fixed", vf), ("cyclic", vc)):
                support[label] = {
                    name: float(np.average(values[key][selection][use], weights=weights))
                    if len(weights) else None
                    for key, name in (("flux", "horizon_half_unsigned_HL"),
                                      ("ks5", "KS5_half_unsigned_HL"))
                }
            summary["ks_radius_5_M_and_horizon"] = support
        return summary

    def window(a, b):
        inside = (mid >= a) & (mid < b)
        data = {
            "window_M": [float(a), float(b)],
            "fixed_all": statistics(vf, dt, inside & gf, inside & gf & np.isfinite(vf["phi"])),
            "matched_all_finest": matched(inside),
            "matched_post_return": matched(inside & after_event),
            "matched_early_after_return": matched(inside & early),
            "matched_relaxed_after_return": matched(inside & relaxed),
        }
        full_phi = data["fixed_all"]["mean_instantaneous_phi"]
        sampling_shift = {}
        for name in ("matched_all_finest", "matched_relaxed_after_return"):
            selected_phi = data[name]["fixed"]["mean_instantaneous_phi"]
            sampling_shift[name] = (selected_phi - full_phi
                                    if selected_phi is not None and full_phi is not None else None)
        data["fixed_sampling_shift_in_mean_phi"] = sampling_shift
        return data

    result = {
        "mass": 1.0, "spin": 0.7, "surface": "BH1_Kerr", "settle_M": settle,
        "max_gap_M": max_gap, "literature_horizon_phi": REFERENCES,
        "normalization": "sqrt(4*pi)*half_unsigned_flux_HL/(M_BH*sqrt(net_horizon_mdot))",
        "minimum_fixed_phi_for_fractional_flux_difference": PHI_ROUNDOFF,
        "candidate_late_start_M": late_start, "whole": window(start, end),
        "input_coverage_M": {label: [float(s["t"][0]), float(s["t"][-1])]
                             for label, s in (("fixed", fixed), ("cyclic", cyclic))},
        "fixed_onset_hold_M": 12.0, "fixed_onsets": onsets, "visits": [],
    }
    for label, s in (("fixed", fixed), ("cyclic", cyclic)):
        inside = (s["t"] >= start) & (s["t"] <= end)
        monitor = {}
        for name, x in s["ct"].items():
            use = inside & np.isfinite(x)
            monitor[name] = {"maximum": None, "time_M": None,
                             "nonfinite_samples": int(np.sum(inside & ~use))}
            if np.any(use):
                idx = np.flatnonzero(use)[np.argmax(x[use])]
                monitor[name].update(maximum=float(x[idx]), time_M=float(s["t"][idx]))
        result.setdefault("magnetic_monitors", {})[label] = monitor
    if late_start is not None:
        if late_start > start:
            result["transient"] = window(start, min(late_start, end))
        if late_start < end:
            late = max(start, late_start)
            middle = 0.5*(late + end)
            result["late_candidate"] = window(late, end)
            result["late_halves"] = [window(late, middle), window(middle, end)]

    # Finest visits may be temporally correlated. Keep their chronology and flag
    # incomplete visits separately from intervals rejected inside a complete visit.
    change = np.flatnonzero(np.diff(e) != 0)
    for i in enters:
        leave = np.searchsorted(leaves, i)
        finished = leave < len(leaves) and e[leaves[leave]] == e[i]
        stop = np.searchsorted(change, i)
        last = tc[change[stop]] if stop < len(change) else tc[-1]
        if tc[i] >= end or last <= start:
            continue
        left, right = np.searchsorted(mid, [tc[i], last])
        visit = slice(left, right)
        relaxed_values = matched(relaxed[visit], visit)
        duration = max(0.0, min(last, end) - max(tc[i] + settle, start))
        exposure = relaxed_values["fixed"]["positive_rate_exposure_M"]
        result["visits"].append({
            "event": int(e[i]), "first_observed_M": float(tc[i]), "last_observed_M": float(last),
            "complete_in_window": bool(finished and tc[i] >= start and last <= end),
            "relaxed_duration_in_window_M": float(duration),
            "relaxed_positive_coverage_fraction": float(exposure/duration) if duration > 0 else None,
            "early": matched(early[visit], visit), "relaxed": relaxed_values,
        })
    def visit_effects(visits):
        # Difference of paired residuals subtracts fixed-run evolution over the
        # same two windows. Equal visit weights describe the transition response.
        offsets, changes, full_offsets, full_fractional = [], [], [], []
        for visit in visits:
            if visit["complete_in_window"]:
                early_offset = visit["early"]["cyclic_minus_fixed"]["mean_instantaneous_phi"]["difference"]
                late_offset = visit["relaxed"]["cyclic_minus_fixed"]["mean_instantaneous_phi"]["difference"]
                if late_offset is not None:
                    offsets.append(late_offset)
                    coverage = visit["relaxed_positive_coverage_fraction"]
                    if coverage is not None and math.isclose(coverage, 1.0, abs_tol=1.e-10):
                        full_offsets.append(late_offset)
                        frac = visit["relaxed"]["cyclic_minus_fixed"]["mean_instantaneous_phi"]["fraction_of_fixed"]
                        if frac is not None:
                            full_fractional.append(frac)
                    if early_offset is not None:
                        changes.append(early_offset - late_offset)

        def distribution(values):
            if not values:
                return {"visits": 0, "mean": None, "range": None, "sample_std": None}
            return {"visits": len(values), "mean": float(np.mean(values)),
                    "range": [min(values), max(values)],
                    "sample_std": float(np.std(values, ddof=1)) if len(values) >= 2 else None}

        return {"phi_relaxed_cyclic_minus_fixed": distribution(offsets),
                "phi_relaxed_cyclic_minus_fixed_full_coverage": distribution(full_offsets),
                "phi_relaxed_fraction_of_fixed_full_coverage": distribution(full_fractional),
                "phi_early_minus_relaxed_after_subtracting_fixed": distribution(changes)}

    for row in onsets.values():
        confirmed = row["confirmed_M"]
        row["after_confirmation"] = None
        if confirmed is not None and confirmed < end:
            since = max(start, confirmed)
            row["after_confirmation"] = window(since, end)
            row["after_confirmation"]["completed_return_effects"] = visit_effects(
                [v for v in result["visits"] if v["first_observed_M"] >= since]
            )
    result["completed_return_effects"] = visit_effects(result["visits"])
    if late_start is not None:
        result["late_completed_return_effects"] = visit_effects(
            [v for v in result["visits"] if v["first_observed_M"] >= late_start]
        )
    result["preregistered_windows"] = []
    for lower, upper in reporting_windows:
        lo, hi = max(start, lower), min(end, upper)
        entry = {"requested_M": [lower, upper], "common_window_complete": bool(lo == lower and hi == upper),
                 "observed": None}
        if lo < hi:
            entry["observed"] = window(lo, hi)
            entry["observed"]["completed_return_effects"] = visit_effects(
                [v for v in result["visits"] if v["first_observed_M"] >= lo and v["last_observed_M"] <= hi]
            )
        result["preregistered_windows"].append(entry)
    return result


def plot_series(fixed, cyclic, result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    start, end = result["whole"]["window_M"]
    peak = 0.0
    for s in (fixed, cyclic):
        use = ((s["t"] >= start) & (s["t"] <= end) & (s["zone"] == 0)
               & np.isfinite(s["phi"]))
        if np.any(use):
            peak = max(peak, np.max(s["phi"][use]))
    # The startup signal can be many orders of magnitude below the published means.
    # Give those means their own reference strip until both scales fit legibly.
    separate_refs = peak < 30.0
    heights = [2, 2, 0.8, 2.4, 0.8] if separate_refs else [2, 2, 2.6, 0.8]
    fig, panels = plt.subplots(len(heights), 1, figsize=(10, 8), sharex=True,
                               constrained_layout=True, gridspec_kw={"height_ratios": heights})
    axes = list(panels)
    ref_ax = axes.pop(2) if separate_refs else axes[2]
    for name, s, color in (("Fixed finest", fixed, "#075885"), ("Cyclic finest", cyclic, "#c65116")):
        t = s["t"]
        segment = (s["known"][1:] & s["known"][:-1] & (np.diff(s["event"]) == 0)
                   & (np.diff(s["zone"]) == 0) & (np.diff(t) <= result["max_gap_M"])
                   & (t[1:] >= start) & (t[:-1] <= end))
        for ax, key in zip(axes, ("flux", "rate", "phi")):
            x = s[key]
            ok = s["good"] & np.isfinite(x) & (s["zone"] == 0)
            visible = segment & ok[:-1] & ok[1:]
            xy = np.column_stack((t, x))
            first = np.flatnonzero(visible & ~np.r_[False, visible[:-1]])
            last = np.flatnonzero(visible & ~np.r_[visible[1:], False])
            lines = [xy[i:j+2] for i, j in zip(first, last)]
            ax.add_collection(LineCollection(lines, colors=color, label=name,
                                             linewidths=2.0 if s is fixed else 1.3,
                                             linestyles="solid" if s is fixed else "dashed"))
            point = ok & (t >= start) & (t <= end)
            ax.scatter(t[point], x[point], s=3, color=color, linewidths=0)
            ax.autoscale_view()
    axes[0].legend(loc="best", ncol=2, frameon=False)
    axes[0].set_ylabel(r"$\Phi_{H,\rm HL}$")
    axes[1].set_ylabel(r"$\dot M_H$ (net inward)")
    axes[2].set_ylabel(r"$\phi_H$ (instantaneous)")
    refs = [ref_ax.axhline(62.1, color="#543149", lw=1.2, ls="-",
                           label="Narayan et al. (2022), ideal  62.1"),
            ref_ax.axhline(60.5, color="#316351", lw=1.2, ls="--",
                           label="Chael (2025), ideal  60.5"),
            ref_ax.axhline(57.8, color="#67717b", lw=1.2, ls=":",
                           label="Chael (2025), radiative  57.8")]
    if separate_refs:
        ref_ax.set_ylim(55.5, 64.6)
        ref_ax.set_ylabel(r"MAD mean $\phi_H$")
        ref_ax.set_yticks([58, 62])
        ref_ax.legend(handles=refs, loc="lower left", bbox_to_anchor=(0, 1), ncol=3,
                      fontsize=8, borderaxespad=0, frameon=False)
    else:
        ref_ax.legend(handles=refs, loc="best", frameon=False, fontsize=8)
    t = cyclic["t"]
    z = cyclic["zone"]
    # Do not infer transition times between snapshots or join across telemetry gaps.
    good = (cyclic["known"][:-1] & cyclic["known"][1:] & (np.diff(z) == 0)
            & (np.diff(cyclic["event"]) == 0) & (np.diff(t) <= result["max_gap_M"]))
    axes[3].hlines(z[:-1][good], t[:-1][good], t[1:][good], lw=2, color="#c65116")
    visible_zones = np.unique(z[cyclic["known"] & (t >= start) & (t <= end)])
    if visible_zones.size:
        axes[3].set_ylim(visible_zones[0]-0.35, visible_zones[-1]+0.35)
        axes[3].set_yticks(visible_zones)
    axes[3].set_ylabel("Zoom zone")
    axes[3].set_xlabel(r"Isolated-hole time $t\,c^3/(GM)$")
    axes[3].set_xlim(start, end)
    late = result["candidate_late_start_M"]
    if late is not None and start < late < end:
        for ax in axes:
            ax.axvline(late, color="#64723c", linewidth=1, linestyle="--")
    title = "Isolated Kerr horizon  ·  aligned spin +0.7"
    if "torus_radii_M" in result:
        edge, peak = result["torus_radii_M"]
        title += f"  ·  torus inner edge {edge:g}M, pressure maximum {peak:g}M"
    fig.suptitle(title, fontsize=12)
    for ax in panels:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d4d9db", lw=0.6, alpha=0.6)
    fig.savefig(output, dpi=170, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fixed", type=Path)
    p.add_argument("cyclic", type=Path)
    p.add_argument("--start", type=float, help="Physical start time in M")
    p.add_argument("--end", type=float, help="Physical end time in M")
    p.add_argument("--late-start", type=float, help="First time in a candidate settled analysis window (M)")
    p.add_argument("--window", type=float, nargs=2, metavar=("START", "END"), action="append",
                   default=[], help="Prespecified physical reporting interval in M (repeatable)")
    p.add_argument("--max-gap", type=float, default=3, help="Largest accepted HST interval (M; default 3)")
    p.add_argument("--settle-time", type=float, required=True, help="Time to exclude after a recorded finest return (M)")
    p.add_argument("--torus-radii", type=float, nargs=2, metavar=("INNER", "PEAK"),
                   help="Label the plot and report with these initial torus radii (M)")
    p.add_argument("--extract-dir", type=Path,
                   help="Save compact native-format copies of the input horizon histories")
    p.add_argument("--json", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    if a.torus_radii:
        edge, peak = a.torus_radii
        if not 0 < edge < peak < math.inf:
            p.error("Torus radii must be positive, finite and ordered inner < peak")
    series = []
    for label, path in (("fixed", a.fixed), ("cyclic", a.cyclic)):
        data = hst(path)
        series.append(load_series(data, label == "cyclic"))
        if a.extract_dir:
            a.extract_dir.mkdir(parents=True, exist_ok=True)
            dest = a.extract_dir / (label + ".user.hst")
            if dest.resolve() in (a.fixed.resolve(), a.cyclic.resolve()):
                p.error("Use a separate directory for compact extracts")
            fields = [k for k in data if k in ("time", "dt", "zoom_zone", "zoom_event",
                                                FLUX, MDOT, VALID, "reason_BH1_Kerr",
                                                KS5_FLUX, KS5_VALID, "reason_BH1_KS5")
                      or k.startswith("ct_")]
            with dest.open("w") as stream:
                stream.write("# Athena++ history data\n")
                stream.write("# " + " ".join(f"[{i+1}]={k}" for i, k in enumerate(fields)) + "\n")
                np.savetxt(stream, np.column_stack([data[k] for k in fields]), fmt="%.17g")
        del data
    fixed, cyclic = series
    result = compare(fixed, cyclic, a.start, a.end, a.settle_time, a.max_gap, a.late_start, a.window)
    if a.torus_radii:
        result["torus_radii_M"] = a.torus_radii
    out = json.dumps(result, indent=2, allow_nan=False)
    if a.json:
        a.json.write_text(out + "\n")
    else:
        print(out)
    if a.plot:
        plot_series(fixed, cyclic, result, a.plot)


if __name__ == "__main__":
    main()
