"""Offline checks of the v2 scoring metric and correction formulas; no AISim."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'studies')]
from agent_index import corrections
from agent_index.current_native import Methodology
from log400_release import HIGH, LOW, combined_area, throughput_area


def point(speed, capacity):
    return dict(speed=speed, capacity=capacity)


class ThroughputAreaTest(unittest.TestCase):
    def test_single_point_decode_only(self):
        area = throughput_area([point(400, 2.)], prefill=1e6, ratio=0)
        self.assertAlmostEqual(area, 800 * math.log(HIGH / LOW))

    def test_credits_speed_above_the_floor(self):
        slow, fast = [point(100, 2.)], [point(200, 2.)]
        floor = math.log(100 / LOW)
        self.assertAlmostEqual(combined_area(fast, 1e6, 0) / combined_area(slow, 1e6, 0),
                               math.log(200 / LOW) / floor)
        self.assertAlmostEqual(throughput_area(fast, 1e6, 0) / throughput_area(slow, 1e6, 0),
                               2 * math.log(200 / LOW) / floor)

    def test_best_point_at_each_floor(self):
        points = [point(100, 6.), point(300, 1.)]
        expected = 600 * math.log(100 / LOW) + 300 * math.log(300 / 100)
        self.assertAlmostEqual(throughput_area(points, 1e6, 0), expected)

    def test_prefill_provisioned_at_actual_speed(self):
        area = throughput_area([point(400, 2.)], prefill=1600., ratio=1.)
        self.assertAlmostEqual(area, 800 / (1 + 800 / 1600) * math.log(HIGH / LOW))
        self.assertEqual(throughput_area([point(400, 2.)], prefill=0., ratio=1.), 0.)

    def test_below_band_scores_zero(self):
        self.assertEqual(throughput_area([point(40, 9.)], 1e6, 0), 0.)


class CorrectionFormulaTest(unittest.TestCase):
    def test_all_to_all_fraction(self):
        dispatch = dict(attention_dp_size=8, moe_ep_size=64, topk=8, pre_dispatch=False)
        hit = 1 - (63 / 64) ** 8
        self.assertAlmostEqual(corrections.get_all_to_all_fraction(dispatch), 8 / 7 * hit)
        fp8 = corrections.get_all_to_all_fraction(dispatch | dict(pre_dispatch=True))
        self.assertAlmostEqual(fp8, 8 / 7 * hit * 0.515625)

    def test_all_to_all_never_exceeds_all_gather(self):
        dispatch = dict(attention_dp_size=2, moe_ep_size=2, topk=8, pre_dispatch=False)
        self.assertEqual(corrections.get_all_to_all_fraction(dispatch), 1.)

    def test_dense_attention_reads_cache_once(self):
        roofline = dict(math_ms=1., memory_ms=12.)
        self.assertEqual(corrections.get_dense_attention_ms(roofline, 'generation_attention', 1.), 3.)
        self.assertEqual(corrections.get_dense_attention_ms(roofline, 'draft_attention', 1.), 4.)
        self.assertEqual(corrections.get_dense_attention_ms(roofline, 'generation_attention', 4.), 4.)

    def test_methodology_rejects_unknown_values(self):
        for arguments in (('v3',), ('v2', 'fp4')):
            with self.assertRaises(ValueError):
                Methodology(*arguments)
        self.assertFalse(Methodology().is_v2)


if __name__ == '__main__':
    unittest.main()
