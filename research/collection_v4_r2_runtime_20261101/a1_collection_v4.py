"""CPU checkpoint loading and independently evidenced schema-4 qualification.

No simulator is created here. A candidate report never authorizes data writes.
The optional issuer is gated by a completed, independently audited real training
run, two original development replays, and the unchanged quality bands.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import torch
from a1_collection_v4_contract import (INTERFACE, checkpoint_metadata, evaluate_replays, require,
    canonical_sha, attestation_from_candidate, passport_from_attestation, verify_formal_records)

QUALIFICATION_AUDITOR_SHA256 = 'c266aad507d409538e56e528f05ff6e1457193fd3033d3006d6419a5bf6bb775'


def bounded(root, path):
    root = Path(root).resolve()
    path = Path(path)
    result = (root / path).resolve() if not path.is_absolute() else path.resolve()
    require(result.is_relative_to(root), 'Artifact must remain within the project root')
    return result


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def reference(root, path):
    p = bounded(root, path)
    return dict(file=str(p.relative_to(Path(root).resolve())), sha256=file_sha(p))


def read_reference(root, record):
    require(set(record) == {'file', 'sha256'}, 'Evidence reference must contain file and SHA256')
    p = bounded(root, record['file'])
    require(file_sha(p) == record['sha256'], 'Evidence hash mismatch: ' + record['file'])
    return json.loads(p.read_text())


def state_sha(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def read_checkpoint_cpu(root, checkpoint_path, expected_mode):
    require(not torch.cuda.is_initialized(), 'Qualification and loading must run before CUDA initialization')
    p = bounded(root, checkpoint_path)
    digest = file_sha(p)
    checkpoint = torch.load(p, map_location='cpu', weights_only=False)
    require(file_sha(p) == digest, 'Checkpoint changed during read')
    metadata = checkpoint_metadata(checkpoint, expected_mode)
    require(all(v.device.type == 'cpu' and torch.isfinite(v).all() for v in checkpoint['policy'].values()), 'Policy tensors must be finite CPU tensors')
    require(state_sha(checkpoint['policy']) == checkpoint['policy_sha256'], 'Policy tensor digest mismatch')
    c = checkpoint['configuration']
    for path, expected in c['source_hashes'].items():
        require(file_sha(bounded(root, path)) == expected, 'Training source hash mismatch: ' + path)
    for key, hashkey in [('manifest', 'manifest_sha256'), ('parent_checkpoint', 'parent_sha256')]:
        require(file_sha(bounded(root, c[key])) == c[hashkey], 'Training asset hash mismatch: ' + key)
    return checkpoint, dict(metadata, checkpoint=str(p.relative_to(Path(root).resolve())), checkpoint_sha256=digest,
                           policy_sha256=checkpoint['policy_sha256'], manifest=c['manifest'], manifest_sha256=c['manifest_sha256'])


def candidate_report(root, checkpoint_path, expected_mode, terminal_audit=None, terminal_auditor=None):
    cp, record = read_checkpoint_cpu(root, checkpoint_path, expected_mode)
    c = cp['configuration']
    run = bounded(root, 'runs/a1_full_20261028/' + c['run'])
    paths = [run / ('evaluation_%07d_repeat%d.json' % (cp['new_updates'], repeat)) for repeat in range(2)]
    result = dict(record, status='COLLECTION_V4_CANDIDATE_PENDING_EVIDENCE', independently_verified=False,
                  formal_collection_authorized=False, physical_integration_verified=False,
                  terminal_audit=None, evaluation_evidence=[], qualification={'eligible_qualities': []},
                  source_files_verified=len(c['source_hashes']), GPU_started=False)
    if not all(p.is_file() for p in paths):
        result['pending_reason'] = 'Two complete fixed-milestone development replays are not yet available'
        return result
    evidence = [reference(root, p) for p in paths]
    evaluations = [read_reference(root, r) for r in evidence]
    manifest = json.loads(bounded(root, c['manifest']).read_text())
    qualification = evaluate_replays(cp, manifest, evaluations)
    result.update(status='COLLECTION_V4_CANDIDATE_CPU_VERIFIED', evaluation_evidence=evidence, qualification=qualification)
    require((terminal_audit is None) == (terminal_auditor is None), 'Pass both terminal audit and its actual auditor source')
    if terminal_audit is None:
        result['pending_reason'] = 'Independent completed-training terminal audit is still required for qualification'
        return result
    audit_ref = reference(root, terminal_audit)
    audit = read_reference(root, audit_ref)
    auditor_ref = reference(root, terminal_auditor)
    require(audit.get('status') == 'PHASE27_ARM_TERMINAL_CPU_AUDIT_PASS', 'No complete phase27 terminal audit')
    require(audit.get('configuration') == c and audit.get('arm') == audit.get('time_mode') == expected_mode and audit.get('policy_interface') == INTERFACE, 'Terminal audit is for a different run or interface')
    require(audit.get('updates') == 240 and audit.get('final_Adam_steps') == 36080, 'Training endpoint was not independently verified')
    require(audit.get('auditor_sha256') == auditor_ref['sha256'], 'Independent auditor source mismatch')
    require(auditor_ref['sha256'] == QUALIFICATION_AUDITOR_SHA256, 'Only the independently reviewed phase27 v2 terminal auditor can qualify this interface')
    require(audit.get('fixed_G1_heldout_opened') is False, 'Heldout access is outside this qualification contract')
    receipt = audit['receipt']
    require(receipt['status'] == 'finished' and receipt['reason'] == 'completed' and receipt['returncode'] == 0 and receipt['identity_checked_alive'] is False, 'Training must finish successfully before qualification')
    for repeat, (r, counts) in enumerate(zip(evidence, qualification['replay_counts'])):
        verified = audit['evaluations']['%d_repeat%d' % (cp['new_updates'], repeat)]
        require(verified['sha256'] == r['sha256'] and verified['n'] == 160 and all(verified[k] == counts[k] for k in ['regular', 'strict']), 'Terminal audit does not independently verify these exact evaluation files')
    result.update(independently_verified=True, terminal_audit=dict(report=audit_ref, auditor=auditor_ref))
    return result


def load_candidate_policy_cpu(root, checkpoint_path, expected_mode):
    """Load exact native weights on CPU, then apply the frozen collection sigma.

    The returned provenance remains formal_eligible=False. A separate verified
    authorization is required before its writer can accept formal episodes.
    """
    cp, metadata = read_checkpoint_cpu(root, checkpoint_path, expected_mode)
    import a1_policy as P
    require(P.INTERFACE_VERSION == INTERFACE and P.GOAL_DIM == 1001 and P.VALUE_DIM == 1666, 'Wrong runtime module loaded')
    expected_runtime = cp['configuration']['source_hashes']['phase27_scripts_20261101/a1_policy.py']
    require(file_sha(Path(P.__file__)) == expected_runtime, 'Policy runtime differs from trained implementation')
    expected_legacy = cp['configuration']['source_hashes']['phase27_scripts_20261101/a1_policy_legacy.py']
    require(file_sha(Path(P.legacy.__file__)) == expected_legacy, 'Underlying legacy feature/network implementation differs from training')
    P.set_time_mode(expected_mode)
    policy = P.CollectorPolicy(280043)
    policy.load_state_dict(cp['policy'], strict=True)
    require(state_sha(policy.state_dict()) == cp['policy_sha256'], 'Loader changed learned checkpoint weights')
    for param in policy.parameters():
        param.requires_grad_(False)
    with torch.no_grad():
        policy.logstd.fill_(math.log(.1))
    policy.eval()
    require(not torch.cuda.is_initialized(), 'CPU loader initialized CUDA')
    record = dict(path=metadata['checkpoint'], sha256=metadata['checkpoint_sha256'],
                  policy_sha256=metadata['policy_sha256'], policy_interface=INTERFACE, time_mode=expected_mode,
                  goal_dim=1001, value_dim=1666, time_scale=1000., formal_eligible=False,
                  collection_protocol=copy.deepcopy(metadata['collection_protocol']),
                  collection_policy_sha256=state_sha(policy.state_dict()))
    return policy, record


def load_formal_policy_cpu(root, checkpoint_path, expected_mode, passport_path, quality, task):
    """Recompute all authorization evidence before returning a formal-eligible policy."""
    passport_path = bounded(root, passport_path)
    passport = json.loads(passport_path.read_text())
    require(passport.get('schema_version') == 4, 'Legacy passports cannot authorize native time-input policies')
    att_ref = passport['qualification_attestation']
    att = read_reference(root, att_ref)
    audit_refs = att['terminal_audit']
    read_reference(root, audit_refs['report'])
    require(file_sha(bounded(root, audit_refs['auditor']['file'])) == audit_refs['auditor']['sha256'], 'Auditor evidence changed')
    candidate = candidate_report(root, checkpoint_path, expected_mode, audit_refs['report']['file'], audit_refs['auditor']['file'])
    verify_formal_records(candidate, att, passport, att_ref, quality, task)
    policy, record = load_candidate_policy_cpu(root, checkpoint_path, expected_mode)
    record.update(formal_eligible=True, quality=quality, task_id=task,
                  qualification_attestation=att_ref, passport=reference(root, passport_path))
    return policy, record


def issue_qualification(root, candidate, quality, output_directory):
    """Explicit future issuance; all eligibility checks run before any file is created."""
    att = attestation_from_candidate(candidate, quality)
    root = Path(root).resolve()
    out = bounded(root, output_directory)
    require(out.is_relative_to(root / 'reports'), 'Qualifications belong in reports, never a dataset shard')
    att_raw = (json.dumps(att, indent=2) + '\n').encode()
    att_ref = dict(file=str((out / 'attestation.json').relative_to(root)), sha256=hashlib.sha256(att_raw).hexdigest())
    passport = passport_from_attestation(att, att_ref)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'attestation.json').write_bytes(att_raw)
    (out / 'passport.json').write_text(json.dumps(passport, indent=2) + '\n')
    return dict(attestation=att_ref, passport=reference(root, out / 'passport.json'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--time-mode', required=True, choices=['remaining', 'masked'])
    ap.add_argument('--terminal-audit')
    ap.add_argument('--terminal-auditor')
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--issue-directory', help='Explicit gated issuance, omitted for candidate-only engineering preparation')
    ap.add_argument('--quality', choices=['20', '50', '80'])
    args = ap.parse_args()
    torch.set_num_threads(1)
    report = candidate_report(args.root, args.checkpoint, args.time_mode, args.terminal_audit, args.terminal_auditor)
    if args.issue_directory:
        require(args.quality is not None, 'Issuance requires an explicit quality')
        # Recompute immediately; never issue using a caller-supplied candidate JSON.
        report['issued'] = issue_qualification(args.root, report, args.quality, args.issue_directory)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
