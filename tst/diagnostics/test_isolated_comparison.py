"""Regression cases for sparse, asynchronous isolated Kerr horizon histories."""

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/circumbinary_mad"))
from isolated_comparison import FLUX, GAUSSIAN, MDOT, VALID, compare, load_series


def series(t, flux, rate, event=None, zone=None, valid=None):
    t = np.asarray(t, dtype=float)
    h = {"time": t, FLUX: np.broadcast_to(flux, t.shape), MDOT: np.broadcast_to(rate, t.shape),
         VALID: np.broadcast_to(1 if valid is None else valid, t.shape)}
    if event is not None:
        h.update(zoom_event=np.asarray(event), zoom_zone=np.asarray(zone))
    return load_series(h, cyclic=event is not None)


class IsolatedComparisonTest(unittest.TestCase):
    def test_asynchronous_windows_and_return(self):
        t = np.arange(12.)
        tc = t + 0.25
        event = np.array([0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4])
        zoom = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0])
        f = series(t, 2*t+1, 4)
        c = series(tc, 2*tc+1, 4, event, zoom)
        r = compare(f, c, start=1.0, end=10.9, settle=1.5, late_start=6.5)
        self.assertAlmostEqual(r["whole"]["fixed_all"]["raw_exposure_M"], 9.9)
        p = r["whole"]["matched_relaxed_after_return"]
        self.assertAlmostEqual(p["fixed"]["raw_exposure_M"], 1.5)
        self.assertAlmostEqual(p["fixed"]["mean_half_unsigned_flux_HL"], 14.0)
        self.assertAlmostEqual(p["cyclic_minus_fixed"]["mean_instantaneous_phi"]["difference"], 0)
        self.assertTrue(r["visits"][0]["complete_in_window"])
        self.assertFalse(r["visits"][1]["complete_in_window"])
        late = r["late_candidate"]["matched_relaxed_after_return"]["fixed"]
        self.assertAlmostEqual(late["raw_exposure_M"], 0.75)

    def test_instantaneous_rate_differs_from_mean_rate(self):
        t = np.arange(3.)
        f = series(t, 1, [1, 4, 9])
        c = series(t, 1, [1, 4, 9], [0, 0, 0], [0, 0, 0])
        p = compare(f, c)["whole"]["matched_all_finest"]["cyclic"]
        self.assertAlmostEqual(p["mean_instantaneous_phi"], math.sqrt(4*math.pi)*7/12)
        self.assertAlmostEqual(p["phi_from_mean_flux_and_rate"], math.sqrt(4*math.pi/4.5))

    def test_fractional_offset_undefined_in_unmagnetized_startup(self):
        t = np.arange(3.)
        f = series(t, 1.e-80, 1)
        c = series(t, 2.e-80, 1, [0, 0, 0], [0, 0, 0])
        delta = compare(f, c)["whole"]["matched_all_finest"]["cyclic_minus_fixed"]
        self.assertGreater(delta["mean_half_unsigned_flux_HL"]["difference"], 0)
        self.assertIsNone(delta["mean_instantaneous_phi"]["fraction_of_fixed"])

    def test_fixed_onsets_have_a_common_causal_cut(self):
        t = np.arange(32.)
        rate = np.where(t >= 4, 11., 1.)
        phi = np.where(t >= 2, 1.5, 0.)
        valid = t != 7
        fixed = series(t, phi*np.sqrt(rate)/GAUSSIAN, rate, valid=valid)
        # The cyclic arm has a much higher flux throughout, but cannot set the cut.
        cyclic = series(t, 100, 1, [0]*len(t), [0]*len(t))
        result = compare(fixed, cyclic)
        field = result["fixed_onsets"]["fixed_phi_ge_1"]
        self.assertEqual(field["first_sample_M"], 8.)
        self.assertEqual(field["confirmed_M"], 20.)
        self.assertEqual(field["after_confirmation"]["window_M"], [20., 31.])
        self.assertEqual(result["fixed_onsets"]["fixed_mdot_gt_10x_initial"]["confirmed_M"], 20.)
        self.assertEqual(result["fixed_onsets"]["fixed_phi_ge_1_and_mdot_gt_10x_initial"]["confirmed_M"], 20.)
        self.assertIsNone(result["fixed_onsets"]["fixed_phi_ge_2"]["confirmed_M"])
        self.assertIsNone(compare(fixed, cyclic, end=19)["fixed_onsets"]["fixed_phi_ge_1"]["confirmed_M"])

    def test_ks5_has_own_common_qualification(self):
        t = np.arange(4.)
        f = series(t, 2*t, 1)
        c = series(t, 2*t, 1, [0]*4, [0]*4)
        f["ks5"] = np.array([5, 6, np.nan, 8])
        c["ks5"] = np.array([12, 14, 16, 18])
        p = compare(f, c)["whole"]["matched_all_finest"]["ks_radius_5_M_and_horizon"]
        self.assertEqual((p["common_exposure_M"], p["omitted_horizon_exposure_M"]), (1., 2.))
        self.assertEqual(p["fixed"]["KS5_half_unsigned_HL"], 5.5)
        self.assertEqual(p["cyclic"]["KS5_half_unsigned_HL"], 13.)
        self.assertEqual(p["fixed"]["horizon_half_unsigned_HL"], 1.)

    def test_gaps_flags_and_nonpositive_rates(self):
        t = np.array([0, 1, 2, 3, 10, 11, 12.])
        f = series(t, 1, 4, valid=[1, 1, 0, 1, 1, 1, 1])
        c = series(t, 1, [4, -1, 4, 4, 4, 4, 4], [0]*7, [0]*7)
        data = compare(f, c, max_gap=1.2)["whole"]
        p = data["matched_all_finest"]
        self.assertAlmostEqual(p["fixed"]["raw_exposure_M"], 3.)
        self.assertAlmostEqual(p["cyclic"]["positive_rate_exposure_M"], 2.)
        self.assertAlmostEqual(p["fixed"]["positive_rate_exposure_M"], 2.)
        self.assertAlmostEqual(data["fixed_all"]["positive_rate_exposure_M"], 3.)

    def test_complete_visits_with_partial_exposure_and_correlated_scatter(self):
        t = np.arange(18.)
        event = np.array([0, 1, 1, 2, 2, 2, 2, 3, 4, 4, 4, 4, 5, 6, 6, 6, 6, 7])
        fixed = series(t, 1, 1, valid=t != 14)
        cyclic = series(t, 1+event, 1, event, event % 2)
        result = compare(fixed, cyclic, settle=0)
        a, b, c = result["visits"]
        self.assertTrue(all(v["complete_in_window"] for v in (a, b, c)))
        self.assertEqual(a["relaxed_positive_coverage_fraction"], 1)
        self.assertAlmostEqual(c["relaxed_positive_coverage_fraction"], 1/3)
        effects = result["completed_return_effects"]
        self.assertEqual(effects["phi_relaxed_cyclic_minus_fixed"]["visits"], 3)
        fully = effects["phi_relaxed_cyclic_minus_fixed_full_coverage"]
        self.assertEqual(fully["visits"], 2)
        self.assertAlmostEqual(fully["sample_std"], GAUSSIAN*math.sqrt(2))

    def test_future_and_partly_observed_preregistered_windows(self):
        t = np.arange(10.)
        fixed = series(t, t, 1)
        cyclic = series(t, t, 1, [0]*len(t), [0]*len(t))
        result = compare(fixed, cyclic, reporting_windows=[(2.5, 5.5), (5.5, 12), (12, 15)])
        json.dumps(result, allow_nan=False)
        full, partial, pending = result["preregistered_windows"]
        self.assertTrue(full["common_window_complete"])
        self.assertEqual(full["observed"]["fixed_all"]["mean_half_unsigned_flux_HL"], 4.)
        self.assertFalse(partial["common_window_complete"])
        self.assertEqual(partial["observed"]["window_M"], [5.5, 9.])
        self.assertIsNone(pending["observed"])


if __name__ == "__main__":
    unittest.main()
