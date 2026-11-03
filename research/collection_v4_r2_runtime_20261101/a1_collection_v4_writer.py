"""Preserve interface/time-mode provenance in isolated v4 shards and episodes."""
from a1_episode_data import EpisodeWriter as OriginalEpisodeWriter
from a1_collection_v4_contract import INTERFACE, FROZEN_COLLECTION_PROTOCOL, require


def episode_metadata(record, metadata):
    require(record.get('policy_interface') == INTERFACE and record.get('time_mode') in ('remaining', 'masked'), 'Missing native policy provenance')
    require(record.get('goal_dim') == 1001 and record.get('value_dim') == 1666, 'Wrong checkpoint record dimensions')
    require(record.get('collection_protocol') == FROZEN_COLLECTION_PROTOCOL, 'Collection protocol changed')
    result = dict(metadata or {})
    require(type(result.get('formal')) is bool, 'Every episode must carry an explicit boolean formal flag')
    if result.get('formal') is True:
        require(record.get('formal_eligible') is True and 'qualification_attestation' in record and 'passport' in record, 'Candidate or engineering data cannot be marked formal')
    expected = dict(policy_interface=INTERFACE, time_mode=record['time_mode'], policy_checkpoint_sha256=record['sha256'],
                    collection_policy_sha256=record['collection_policy_sha256'], policy_noise_sigma=.1,
                    reset_mode='uniform_reference', collection_reset_memory_mode='original')
    for key, value in expected.items():
        require(key not in result or result[key] == value, 'Episode provenance override: ' + key)
        result[key] = value
    return result


class EpisodeWriter(OriginalEpisodeWriter):
    def __init__(self, path, task, quality, policy_checkpoint, source_family):
        episode_metadata(policy_checkpoint, {'formal': False})
        if policy_checkpoint.get('formal_eligible'):
            require(policy_checkpoint['quality'] == quality and policy_checkpoint['task_id'] == task.meta['task_id'], 'Wrong qualified shard quality or task')
        self.collection_v4_record = dict(policy_checkpoint)
        super().__init__(path, task, quality, policy_checkpoint, source_family)

    def append(self, arrays, seed, phase_start, termination, metadata=None):
        return super().append(arrays, seed, phase_start, termination,
                              metadata=episode_metadata(self.collection_v4_record, metadata))
