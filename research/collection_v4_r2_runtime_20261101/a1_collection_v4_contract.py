"""Schema-4 collection authorization for the native remaining-time policy interface.

Training may forbid trainer-issued passports while an independently checked
qualification attestation later authorizes the unchanged checkpoint. This module
does not run physics, write passports, or change scientific quality bands.
"""
import copy
import hashlib
import json

INTERFACE = 'goal_remaining_steps_v2_matched_mask'
FROZEN_COLLECTION_PROTOCOL = {'reset_mode': 'uniform_reference', 'reset_memory_mode': 'original', 'policy_noise_sigma': .1}
QUALITY_BANDS = {'20': (.15, .30), '50': (.40, .60), '80': (.70, .90)}
DEVELOPMENT_SEEDS = [280046, 280047, 280048, 280049]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def checkpoint_metadata(checkpoint, expected_mode):
    c = checkpoint['configuration']
    require(expected_mode in ('remaining', 'masked'), 'Explicit remaining or masked mode required')
    require(checkpoint.get('policy_interface') == c.get('policy_interface') == INTERFACE, 'Wrong or legacy policy interface')
    require(checkpoint.get('time_mode') == c.get('time_mode') == expected_mode, 'Time mode mismatch')
    require(c.get('goal_dim') == 1001 and c.get('value_dim') == 1666, 'Wrong policy dimensions')
    require(checkpoint.get('formal') is True and checkpoint.get('smoke') is False and c.get('smoke') is False, 'Only real formal training checkpoints are candidates')
    require(checkpoint.get('engineering_only', False) is False and checkpoint.get('training_parent_eligible') is True, 'Engineering probes cannot qualify')
    require(type(checkpoint.get('quality_passports_allowed')) is bool and checkpoint['quality_passports_allowed'] is c.get('quality_passports_allowed'), 'Trainer passport provenance mismatch')
    require(checkpoint.get('manifest_sha256') == c.get('manifest_sha256'), 'Manifest binding missing')
    require(checkpoint.get('parent_checkpoint_sha256') == c.get('parent_sha256'), 'Training parent binding missing')
    require(c.get('development_seeds') == DEVELOPMENT_SEEDS, 'Development seeds changed')
    require(c.get('development_milestones') == [0, 120, 240] and c.get('development_replays') == 2, 'Unregistered development schedule')
    require(c.get('reset_mode') == 'phase0_reference_mixture' and c.get('phase0_probability') == .5 and c.get('original_memory_at_phase0') is False, 'Unregistered training reset provenance')
    protocol = c.get('training_reset_protocol', {})
    require(protocol == dict(algorithm='full40_reference_mixture_v1', reset_mode='phase0_reference_mixture', phase0_probability=.5, original_memory_at_phase0=False, nonzero_phase_memory='velocity_consistent', mixture_seed=c['mixture_seed']), 'Training reset protocol mismatch')
    updates = checkpoint['new_updates']
    require(type(updates) is int and updates in [0, 120, 240], 'Only declared milestone checkpoints supported')
    require(checkpoint['new_controls'] == updates * 2048, 'Control count mismatch')
    require(checkpoint['controls'] == c['parent_controls'] + updates * 2048 and checkpoint['iteration'] == c['parent_iteration'] + updates, 'Parent-relative counters mismatch')
    state = checkpoint['policy']
    require(len(state['encoder.0.weight'].shape) == 2 and state['encoder.0.weight'].shape[1] == 1001, 'Legacy or corrupt actor weights')
    require(len(state['critic.0.weight'].shape) == 2 and state['critic.0.weight'].shape[1] == 1666, 'Legacy or corrupt critic weights')
    require('policy_sha256' in checkpoint, 'Missing policy digest')
    return dict(policy_interface=INTERFACE, time_mode=expected_mode, goal_dim=1001, value_dim=1666,
                time_scalar='max(task_length-1-phase,0)/1000; masked arm supplies zero',
                time_scale=1000., actor_time_column=1000, critic_time_column=1337,
                training_reset_mode=c['reset_mode'], training_reset_protocol=copy.deepcopy(protocol),
                training_configuration_sha256=canonical_sha(c), training_updates=updates,
                trainer_quality_passports_allowed=checkpoint.get('quality_passports_allowed'),
                collection_protocol=copy.deepcopy(FROZEN_COLLECTION_PROTOCOL))


def evaluate_replays(checkpoint, manifest, evaluations):
    tasks = [r['task_id'] for r in manifest['tasks']]
    require(len(tasks) == len(set(tasks)) == 40 and len(evaluations) == 2, 'Need frozen forty tasks and two replays')
    expected = {(t, s) for t in tasks for s in DEVELOPMENT_SEEDS}
    rates, strict_rates, counts = [], [], []
    for d in evaluations:
        require(d['policy_sha256'] == checkpoint['policy_sha256'] and d['updates'] == checkpoint['new_updates'] and d['controls'] == checkpoint['controls'], 'Replay does not evaluate this checkpoint')
        rows = d['all_conditions']
        keys = [(r['task'], r['seed']) for r in rows]
        require(len(keys) == len(set(keys)) == 160 and set(keys) == expected, 'Replay coverage or uniqueness failed')
        require(all(type(r['regular_success']) is bool and type(r['strict_success']) is bool for r in rows), 'Success flags must be real booleans')
        require(all(not r['strict_success'] or r['regular_success'] for r in rows), 'Strict success contradicts regular success')
        require(all(type(r['controls']) is int and r['controls'] > 0 for r in rows), 'Missing physical episode controls')
        regular = sum(r['regular_success'] for r in rows)
        strict = sum(r['strict_success'] for r in rows)
        require(d['n'] == 160 and d['regular_success_rate'] == regular / 160 and d['strict_success_rate'] == strict / 160, 'Summary disagrees with original rows')
        counts.append({'regular': regular, 'strict': strict})
        rates.append(regular / 160)
        strict_rates.append(strict / 160)
    eligible = [q for q, (lo, hi) in QUALITY_BANDS.items() if all(lo <= v <= hi for v in rates)]
    return dict(task_ids=tasks, development_seeds=DEVELOPMENT_SEEDS[:], unique_task_seed_combinations=160,
                physical_replays_each=2, physical_episodes=320, regular_replay_rates=rates,
                strict_replay_rates=strict_rates, replay_counts=counts, eligible_qualities=eligible)


def attestation_from_candidate(candidate, quality):
    require(candidate.get('status') == 'COLLECTION_V4_CANDIDATE_CPU_VERIFIED', 'Candidate evidence has not passed CPU checks')
    require(candidate.get('independently_verified') is True and candidate.get('terminal_audit') is not None, 'Independent complete-training audit required')
    require(candidate['training_updates'] in [120, 240], 'Initial or probe checkpoints cannot be signed')
    require(quality in QUALITY_BANDS and quality in candidate['qualification']['eligible_qualities'], 'Checkpoint is outside the original quality band')
    fields = ['checkpoint', 'checkpoint_sha256', 'policy_sha256', 'manifest', 'manifest_sha256',
              'policy_interface', 'time_mode', 'goal_dim', 'value_dim', 'training_configuration_sha256',
              'training_updates', 'training_reset_mode', 'training_reset_protocol', 'collection_protocol',
              'terminal_audit', 'evaluation_evidence', 'qualification']
    result = {key: copy.deepcopy(candidate[key]) for key in fields}
    result.update(schema_version=1, status='COLLECTION_V4_QUALIFICATION_ATTESTED', quality=quality,
                  independently_verified=True, original_checkpoint_unchanged=True,
                  candidate_report_sha256=canonical_sha(candidate), quality_band=list(QUALITY_BANDS[quality]))
    return result


def passport_from_attestation(attestation, attestation_reference):
    require(attestation.get('status') == 'COLLECTION_V4_QUALIFICATION_ATTESTED' and attestation.get('independently_verified') is True, 'No verified qualification attestation')
    return dict(schema_version=4, status='DEVELOPMENT_BAND_REACHED', quality=attestation['quality'],
                checkpoint=attestation['checkpoint'], checkpoint_sha256=attestation['checkpoint_sha256'],
                policy_sha256=attestation['policy_sha256'], policy_interface=attestation['policy_interface'],
                time_mode=attestation['time_mode'], goal_dim=1001, value_dim=1666,
                manifest_sha256=attestation['manifest_sha256'], formal=True, probe40_frozen=True,
                task_ids=copy.deepcopy(attestation['qualification']['task_ids']),
                collection_protocol=copy.deepcopy(FROZEN_COLLECTION_PROTOCOL), reset_mode='uniform_reference',
                training_reset_mode=attestation['training_reset_mode'],
                training_reset_protocol=copy.deepcopy(attestation['training_reset_protocol']),
                qualification_attestation=copy.deepcopy(attestation_reference))


def verify_formal_records(candidate, attestation, passport, attestation_reference, quality, task):
    expected = attestation_from_candidate(candidate, quality)
    require(attestation == expected, 'Attestation differs from independently recomputed evidence')
    require(passport == passport_from_attestation(expected, attestation_reference), 'Schema-4 passport metadata mismatch')
    require(passport['quality'] == quality and task in passport['task_ids'], 'Wrong quality or task')
    return True
