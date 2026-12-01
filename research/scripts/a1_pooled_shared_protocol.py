"""Integrity contracts for synchronous three-worker PPO, without physics calls."""
import math
from a1_three_worker_schedule import rollout_controls,group_index

def validate_packet_metadata(packet,iteration,rank,policy_sha256,groups):
 assert packet['iteration']==iteration and packet['rank']==rank
 assert packet['controls']==rollout_controls(iteration,rank)
 assert packet['policy_sha256']==policy_sha256
 assert packet['group']==group_index(iteration,rank)
 assert packet['task_ids']==[r['task_id'] for r in groups[packet['group']]]
 assert packet['behavior_logprob_max_error']<=5e-4
 return True

def summarize_development(rows,tasks,seeds):
 expected={(t,s) for t in tasks for s in seeds};actual=[(r['task'],r['seed']) for r in rows]
 assert len(tasks)==40 and len(set(tasks))==40 and len(seeds)==4 and len(set(seeds))==4
 assert len(rows)==160 and len(set(actual))==160 and set(actual)==expected
 assert all(type(r['regular_success']) is bool and type(r['strict_success']) is bool for r in rows)
 return dict(n=160,regular_success_rate=sum(r['regular_success'] for r in rows)/160,strict_success_rate=sum(r['strict_success'] for r in rows)/160,per_task={t:dict(regular=sum(r['regular_success'] for r in rows if r['task']==t),strict=sum(r['strict_success'] for r in rows if r['task']==t),n=4) for t in tasks},all_conditions=rows,scope='Original40tasks x4development conditions; originalphase0reset, no dataset orlockedtest admission')

def checkpoint_commit_matches(checkpoint,marker,digest):
 return bool(marker and marker['new_updates']==checkpoint['new_updates'] and marker['controls']==checkpoint['controls'] and marker['checkpoint_sha256']==digest)
