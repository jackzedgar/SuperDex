"""Frozen engineering pilot: four strata, native collection, no qualification."""
PHASE = 'revision28_collection_time_interface_pilot'
RUNTIME = 'collection_v4_r2_runtime_20261101'


def validate(c, manifest):
    assert c['phase'] == PHASE and c['runtime_directory'] == RUNTIME
    assert c['formal'] is False and c['quality'] == 'hardware_smoke_only'
    assert c['worlds'] == 8 and c['controls_per_task'] == 256
    assert c['internal_limit_seconds'] == 275 and c['supervisor_limit_seconds'] == 300
    assert c['mode'] in ['remaining', 'masked']
    assert c['run'] == 'phase28_collection_' + c['mode'] + '_pilot_20261101_001'
    assert c['checkpoint'].endswith('phase27_goal_time_' + c['mode'] + '_20261101_001/checkpoint_initial.pt')
    strata = sorted(manifest['strata'])
    expected = [next(r for r in manifest['tasks'] if r['stratum'] == s) for s in strata]
    assert len(expected) == len(c['tasks']) == 4
    for i, (a, b) in enumerate(zip(c['tasks'], expected)):
        assert all(a[k] == b[k] for k in ['task_id', 'task_path', 'stratum'])
        assert a['seed'] == 283400 + i * 1009
    assert c['requested_window_horizons'] == [8, 32]
    return True
