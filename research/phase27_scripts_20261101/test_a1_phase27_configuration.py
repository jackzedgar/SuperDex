import copy
import json
from pathlib import Path
import unittest
from a1_phase27_configuration import validate_configuration, validate_pair

ROOT = Path(__file__).resolve().parents[1]


class Phase27ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.a = json.loads((ROOT / 'configs/a1_phase27_remaining_20261101.json').read_text())
        self.b = json.loads((ROOT / 'configs/a1_phase27_masked_20261101.json').read_text())

    def test_matched_pair_accepts_only_time_mode_difference(self):
        self.assertTrue(validate_pair(self.a, self.b))
        b = copy.deepcopy(self.b)
        b['parent_selection'] += ' unpaired'
        with self.assertRaises(AssertionError):
            validate_pair(self.a, b)

    def test_rejects_probe_parent_noise_change_and_short_endpoint(self):
        for key, value in [('parent_sha256', 'probe'), ('initial_noise_sigma', .2), ('updates', 5), ('development_replays', 1), ('quality_passports_allowed', True), ('action_seed', 282100)]:
            c = copy.deepcopy(self.a)
            c[key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                validate_configuration(c)

    def test_rejects_unpaired_reset_schedule(self):
        c = copy.deepcopy(self.a)
        c['training_reset_protocol']['mixture_seed'] = 1
        with self.assertRaises(AssertionError):
            validate_configuration(c)


if __name__ == '__main__':
    unittest.main()
