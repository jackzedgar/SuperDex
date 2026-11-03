"""Catalog independently audited schema3 quality policies across training runs.

This CPU utility copies original passports and retains original checkpoint paths.
It never trains a policy, changes a quality label, or starts collection. Its
summary is explicitly a catalog, compatible with the existing --collector-run
entry. All three real qualified policies must be present before creating it.
"""
import argparse,collections,getpass,hashlib,json,socket
from pathlib import Path
import numpy as np
import torch
from a1_collection_protocol import FROZEN_COLLECTION_PROTOCOL,formal_collection_reset_mode
from a1_replicated_collector_qualification import qualify_replicated_development

QUALITIES=('20','50','80')
SEEDS=[280046,280047,280048,280049]
AUDIT_STATUSES={'REFERENCE_COMPARISON_ARM_TERMINAL_CPU_AUDIT_PASS','REFERENCE_CONTINUATION_ARM_TERMINAL_CPU_AUDIT_PASS'}

def require(condition,message):
    if not condition:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()

def read(path):return json.loads(path.read_text())

def inside(root,value):
    path=(root/Path(value)).resolve()
    require(path.is_relative_to(root.resolve()),'Input must remain inside the project')
    return path

def policy_digest(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        a=value.detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def validate_episode_rows(rows,tasks,lengths):
    for row in rows:
        task=tasks[row['task']];error=np.asarray(row['mean_errors'],np.float32)
        trace=np.asarray(row['error_trace_m_rad'])
        require(error.shape==(6,) and np.isfinite(error).all(),'Invalid episode errors')
        require(trace.shape==(row['controls'],2) and row['controls']>0 and np.isfinite(trace).all(),'Invalid episode trace')
        require(np.allclose(error[:2],trace.mean(0),rtol=1e-5,atol=1e-7),'Trace and mean errors disagree')
        complete=row['controls']==lengths[row['task']]-1 and row['failure_reason']==0
        hands=all(error[2+i]<=np.float32(.08) and error[4+i]<=np.float32(.06) for i,side in enumerate(['right','left']) if side in task['hands'])
        regular=bool(complete and hands and error[0]<=np.float32(.03) and error[1]<=np.float32(np.pi/6))
        strict=bool(complete and hands and error[0]<=np.float32(.015) and error[1]<=np.float32(np.pi/12))
        require(row['regular_success']==regular and row['strict_success']==strict,'Success flags disagree with original physical criteria')

def verify_quality(root,quality,selection,manifest,manifest_sha):
    passport_path=inside(root,selection['passport']);audit_path=inside(root,selection['terminal_audit'])
    passport_bytes=passport_path.read_bytes();passport=json.loads(passport_bytes);audit=read(audit_path)
    require(passport.get('schema_version')==3 and passport.get('formal') is True and passport.get('probe40_frozen') is True,'Expected formal frozen schema3 passport')
    require(passport.get('quality')==quality and passport.get('status')=='DEVELOPMENT_BAND_REACHED','Requested quality does not match the passport')
    require(passport.get('manifest_sha256')==manifest_sha,'Passport frozen probe differs')
    tasks={r['task_id']:r for r in manifest['tasks']}
    require(len(passport['task_ids'])==40 and set(passport['task_ids'])==set(tasks),'Passport must cover all40 tasks')
    require(passport.get('replicated_qualification') is True and passport.get('unique_task_seed_combinations')==160 and passport.get('physical_replays_each')==2,'Require original160 conditions and both replays')
    require(audit.get('status') in AUDIT_STATUSES,'Terminal audit has not passed')
    require(audit.get('quality_passports',{}).get(quality)==passport,'Terminal audit does not verify this exact passport')
    receipt=audit['receipt']
    require(receipt['status']=='finished' and receipt['reason']=='completed' and receipt['returncode']==0 and receipt['identity_checked_alive'] is False,'Source training has not finished normally')
    checkpoint_path=inside(root,passport['checkpoint'])
    require(checkpoint_path.parent==passport_path.parent,'Passport and original checkpoint must share their source run')
    require(sha(checkpoint_path)==passport['checkpoint_sha256'],'Checkpoint hash differs')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False);cfg=checkpoint['configuration']
    require(checkpoint.get('formal') is True and not checkpoint.get('smoke',False) and checkpoint.get('quality_passports_allowed') is True,'Checkpoint is not formal')
    require(checkpoint['manifest_sha256']==cfg['manifest_sha256']==manifest_sha,'Checkpoint frozen probe differs')
    require(cfg['run']==checkpoint_path.parent.name and receipt['name']==cfg['run'],'Training run identity differs')
    require(checkpoint['new_updates']==passport['updates'] and checkpoint['controls']==passport['controls'],'Passport checkpoint exposure differs')
    band=checkpoint.get('bands',{}).get(quality)
    band_fields={'updates','controls','regular_success_rate','strict_success_rate','regular_replay_rates','strict_replay_rates','evaluation_evidence'}
    require(isinstance(band,dict) and band_fields.issubset(band) and all(passport.get(k)==v for k,v in band.items()),'Checkpoint does not retain this exact quality qualification')
    require(formal_collection_reset_mode(checkpoint,passport)=='uniform_reference','Frozen collection protocol differs')
    require(checkpoint['parent_checkpoint_sha256']==cfg['parent_sha256'] and sha(inside(root,cfg['parent_checkpoint']))==cfg['parent_sha256'],'Training parent provenance differs')
    require(cfg['source_hashes'],'Missing frozen training source hashes')
    for name,expected in cfg['source_hashes'].items():require(sha(inside(root,name))==expected,'Frozen source changed: '+name)
    fingerprint=policy_digest(checkpoint['policy']);require(fingerprint==checkpoint['policy_sha256'],'Policy fingerprint differs')
    lengths={name:len(np.load(inside(root,row['task_path'])/'reference.npz',allow_pickle=False)['qpos']) for name,row in tasks.items()}
    evidence=passport['evaluation_evidence'];require(len(evidence)==2,'Require both development replay files')
    replays=[]
    for repeat,item in enumerate(evidence):
        path=inside(root,item['file']);expected_name=f"evaluation_{passport['updates']:07d}_repeat{repeat}.json"
        require(path.parent==checkpoint_path.parent and path.name==expected_name,'Only original development replay evidence is admissible')
        digest=sha(path);require(digest==item['sha256'],'Development replay hash differs')
        audit_record=audit['evaluations'][f"{passport['updates']}_repeat{repeat}"]
        require(audit_record['sha256']==digest,'Terminal audit refers to another replay')
        replay=read(path);require(replay['policy_sha256']==fingerprint and replay['updates']==passport['updates'] and replay['controls']==passport['controls'],'Replay policy or exposure differs')
        validate_episode_rows(replay['all_conditions'],tasks,lengths)
        require(audit_record['regular']==sum(r['regular_success'] for r in replay['all_conditions']) and audit_record['strict']==sum(r['strict_success'] for r in replay['all_conditions']),'Audit replay totals differ')
        replays.append(replay)
    qualification=qualify_replicated_development(replays,list(tasks),SEEDS)
    require(quality in qualification['eligible_qualities'],'Both replays must enter the unchanged requested band')
    for field in ['regular_success_rate','strict_success_rate','regular_replay_rates','strict_replay_rates','qualification_rule']:
        require(passport[field]==qualification[field],'Passport qualification differs: '+field)
    require(not torch.cuda.is_initialized(),'Bundle creation must remain CPU-only')
    return dict(quality=quality,source_run=cfg['run'],passport=str(passport_path.relative_to(root)),passport_sha256=hashlib.sha256(passport_bytes).hexdigest(),checkpoint=passport['checkpoint'],checkpoint_sha256=passport['checkpoint_sha256'],policy_sha256=fingerprint,terminal_audit=str(audit_path.relative_to(root)),terminal_audit_sha256=sha(audit_path),updates=passport['updates'],controls=passport['controls'],regular_replay_rates=qualification['regular_replay_rates'],strict_replay_rates=qualification['strict_replay_rates'],evaluation_evidence=evidence),passport_bytes

def verify_selection(root,selection):
    root=root.resolve();require(set(selection)==set(QUALITIES),'Exactly20/50/80 qualified policies are required')
    manifest_path=root/'configs/a1_probe40_v1.json';manifest=read(manifest_path);tasks=manifest['tasks']
    require(len(tasks)==40 and len({r['task_id'] for r in tasks})==40,'Frozen probe must contain40 unique tasks')
    require(len({r['object_key'] for r in tasks})==19 and sorted(collections.Counter(r['stratum'] for r in tasks).values())==[10]*4,'Original19 objects and four10-task strata required')
    manifest_sha=sha(manifest_path);verified={};passports={}
    for quality in QUALITIES:verified[quality],passports[quality]=verify_quality(root,quality,selection[quality],manifest,manifest_sha)
    return verified,passports,manifest_sha

def assemble(root,selection,run_name):
    root=root.resolve()
    require(run_name and '/' not in run_name and '\\' not in run_name and '..' not in run_name,'Invalid catalog directory name')
    destination=root/'runs/a1_full_20261028'/run_name
    require(not destination.exists(),'Catalog destination already exists')
    verified,passports,manifest_sha=verify_selection(root,selection)
    destination.mkdir(parents=True,exist_ok=False)
    for quality,data in passports.items():
        with (destination/f'quality_{quality}_passport.json').open('xb') as f:f.write(data)
    catalog=dict(schema_version=1,status='VERIFIED_QUALITY_BUNDLE',execution_type='catalog_only_no_training',formal=True,probe40_frozen=True,manifest_sha256=manifest_sha,collection_protocol=FROZEN_COLLECTION_PROTOCOL,bands=verified,policy_checkpoints_copied=False,original_passports_preserved=True)
    # Commit readiness only after all original passports have been copied.
    temporary=destination/'summary.json.tmp'
    with temporary.open('x') as f:f.write(json.dumps(catalog,indent=2)+'\n')
    temporary.rename(destination/'summary.json')
    return catalog

def main():
    require(socket.gethostname().lower()=='lambda' and getpass.getuser()=='youran','Formal catalog CLI is Lambda-only')
    from a1_data_sources import ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--selection',type=Path,required=True);parser.add_argument('--run');parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    selection=read(args.selection)
    if args.check_only:
        verified,_,manifest_sha=verify_selection(ROOT,selection)
        result=dict(status='ALL_THREE_REAL_QUALITY_INPUTS_VERIFIED',manifest_sha256=manifest_sha,bands=verified,catalog_created=False)
    else:
        require(args.run is not None,'A new catalog directory name is required');result=assemble(ROOT,selection,args.run)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
