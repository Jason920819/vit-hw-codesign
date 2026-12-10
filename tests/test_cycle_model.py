import unittest

from fc1_cycle_model import selector_cost, workload_cycles


class TestCycleModel(unittest.TestCase):
    def test_notebook_reference_cases(self):
        self.assertEqual(workload_cycles(1.0, 16, False, False), 2_934_864)
        self.assertEqual(workload_cycles(1.0, 16, True, True), 1_712_016)
        self.assertEqual(workload_cycles(0.75, 16, True, True), 1_501_580)
        self.assertEqual(workload_cycles(0.50, 16, True, True), 1_224_124)

    def test_selector_is_charged_once(self):
        from fc1_cycle_model import simulate_fc1

        full, _ = simulate_fc1(197, 16, True, True)
        short, _ = simulate_fc1(148, 16, True, True)
        self.assertEqual(workload_cycles(0.75, 16, True, True) - 4 * full - 8 * short,
                         selector_cost(148)["total"])

    def test_invalid_parameters(self):
        for ratio, bandwidth in ((0, 16), (1.01, 16), (0.75, 0)):
            with self.subTest(ratio=ratio, bandwidth=bandwidth):
                with self.assertRaises(ValueError):
                    workload_cycles(ratio, bandwidth, True, True)
