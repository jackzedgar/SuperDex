"""Synthetic authorization tests; fixtures never become passports or real results."""
import copy
import unittest
from types import SimpleNamespace
from a1_collection_v4_contract import (INTERFACE, FROZEN_COLLECTION_PROTOCOL, checkpoint_metadata,
    evaluate_replays, attestation_from_candidate, passport_from_attestation, verify_formal_records)


def fixture(mode='remaining'):
    protocol = dict(algorithm='full40_reference_mixture_v1', reset_mode='phase0_reference_mixture', phase0_probability=.5,
                    original_memory_at_phase0=False, nonzero_phase_memory='velocity_consistent', mixture_seed=283102)
    c = dict(policy_interface=INTERFACE, time_mode=mode, goal_dim=1001, value_dim=1666, smoke=False, quality_passports_allowed=False,
             manifest_sha256='1' * 64, parent_sha256='2' * 64, development_seeds=[280046, 280047, 280048, 280049],
             development_milestones=[0, 120, 240], development_replays=2, reset_mode='phase0_reference_mixture',
             phase0_probability=.5, original_memory_at_phase0=False, mixture_seed=283102,
             training_reset_protocol=protocol, parent_controls=3202219, parent_iteration=1564)
    cp = dict(configuration=c, policy_interface=INTERFACE, time_mode=mode, formal=True, smoke=False,
              training_parent_eligible=True, quality_passports_allowed=False, manifest_sha256='1' * 64,
              parent_checkpoint_sha256='2' * 64, new_updates=120, new_controls=245760,
              controls=3447979, iteration=1684, policy_sha256='3' * 64,
              policy={'encoder.0.weight': SimpleNamespace(shape=(2048, 1001)), 'critic.0.weight': SimpleNamespace(shape=(256, 1666))})
    manifest = {'tasks': [{'task_id': 'synthetic_%d' % i} for i in range(40)]}
    rows = [dict(task=t['task_id'], seed=s, controls=10, regular_success=i < 32, strict_success=False)
            for i, (t, s) in enumerate((t, s) for t in manifest['tasks'] for s in c['development_seeds'])]
    evaluation = dict(n=160, all_conditions=rows, policy_sha256=cp['policy_sha256'], updates=120, controls=cp['controls'],
                      regular_success_rate=.2, strict_success_rate=0.)
    return cp, manifest, [copy.deepcopy(evaluation), copy.deepcopy(evaluation)]


def candidate_fixture():
    cp, manifest, replays = fixture()
    d = checkpoint_metadata(cp, 'remaining')
    d.update(status='COLLECTION_V4_CANDIDATE_CPU_VERIFIED', independently_verified=True,
             checkpoint='SYNTHETIC_ONLY/checkpoint.pt', checkpoint_sha256='a' * 64,
             policy_sha256=cp['policy_sha256'], manifest='SYNTHETIC_ONLY/manifest.json', manifest_sha256='1' * 64,
             terminal_audit={'report': {'file': 'SYNTHETIC_ONLY/audit.json', 'sha256': 'b' * 64}},
             evaluation_evidence=[{'file': 'SYNTHETIC_ONLY/evaluation.json', 'sha256': 'c' * 64}],
             qualification=evaluate_replays(cp, manifest, replays))
    return d


class CollectionV4ContractTests(unittest.TestCase):
    def test_checkpoint_mode_and_dimensions_are_explicit(self):
        for mode in ['remaining', 'masked']:
            cp, _, _ = fixture(mode)
            self.assertEqual(checkpoint_metadata(cp, mode)['time_mode'], mode)
            with self.assertRaises(ValueError):
                checkpoint_metadata(cp, 'masked' if mode == 'remaining' else 'remaining')
        for name, shape in [('encoder.0.weight', (2048, 1000)), ('critic.0.weight', (256, 1665))]:
            cp, _, _ = fixture()
            cp['policy'][name].shape = shape
            with self.assertRaises(ValueError):
                checkpoint_metadata(cp, 'remaining')

    def test_probe_smoke_legacy_and_uneligible_training_are_rejected(self):
        for key, value in [('engineering_only', True), ('smoke', True), ('formal', False), ('training_parent_eligible', False), ('policy_interface', 'legacy')]:
            cp, _, _ = fixture()
            cp[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                checkpoint_metadata(cp, 'remaining')

    def test_two_complete_replays_must_both_reach_original_band(self):
        cp, mf, replays = fixture()
        self.assertEqual(evaluate_replays(cp, mf, replays)['eligible_qualities'], ['20'])
        for row in replays[1]['all_conditions']:
            row['regular_success'] = False
        replays[1]['regular_success_rate'] = 0.
        self.assertEqual(evaluate_replays(cp, mf, replays)['eligible_qualities'], [])

    def test_duplicate_conditions_and_different_policy_are_rejected(self):
        for defect in ['duplicate', 'policy', 'summary', 'boolean']:
            cp, mf, replays = fixture()
            if defect == 'duplicate':
                replays[0]['all_conditions'][1] = replays[0]['all_conditions'][0]
            elif defect == 'policy':
                replays[0]['policy_sha256'] = 'wrong'
            elif defect == 'summary':
                replays[0]['regular_success_rate'] = .8
            else:
                replays[0]['all_conditions'][0]['regular_success'] = 1
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                evaluate_replays(cp, mf, replays)

    def test_trainer_false_needs_independent_attestation_and_cannot_self_qualify(self):
        candidate = candidate_fixture()
        self.assertFalse(candidate['trainer_quality_passports_allowed'])
        self.assertTrue(attestation_from_candidate(candidate, '20')['independently_verified'])
        for key, value in [('independently_verified', False), ('terminal_audit', None), ('training_updates', 0)]:
            bad = copy.deepcopy(candidate)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                attestation_from_candidate(bad, '20')
        with self.assertRaises(ValueError):
            attestation_from_candidate(candidate, '80')

    def test_formal_record_binding_rejects_schema3_mode_hash_or_noise_changes(self):
        c = candidate_fixture()
        a = attestation_from_candidate(c, '20')
        ref = {'file': 'SYNTHETIC_ONLY/attestation.json', 'sha256': 'f' * 64}
        p = passport_from_attestation(a, ref)
        self.assertTrue(verify_formal_records(c, a, p, ref, '20', 'synthetic_0'))
        for key, value in [('schema_version', 3), ('time_mode', 'masked'), ('checkpoint_sha256', 'wrong'), ('collection_protocol', dict(FROZEN_COLLECTION_PROTOCOL, policy_noise_sigma=.2))]:
            bad = copy.deepcopy(p)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_formal_records(c, a, bad, ref, '20', 'synthetic_0')
        with self.assertRaises(ValueError):
            verify_formal_records(c, a, p, ref, '20', 'not_a_frozen_task')


if __name__ == '__main__':
    unittest.main()
