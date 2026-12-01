"""Eight or forty heterogeneous tasks, independent original worlds, shared original actor.
Uniform nonterminal reference phases and the existing v5 velocity-consistent
training memory; this is an engineering runner, not a qualified collector.
"""
import copy
import numpy as np
import torch
import warp as wp
from a1_env import A1Env
from a1_original_pool_runner import OriginalPoolRunner
from a1_pool_gae import per_world_gae
from a1_policy_task_batch import PolicyTaskBatch

class MultiTaskOriginalPool(OriginalPoolRunner):
    def __init__(self,task_paths,policy,parent_worker_rng,validate=False):
        self.n=len(task_paths);self.policy=policy;self.validate=validate;assert self.n in (8,40)
        self.envs=[A1Env(path,capture=True,determinism='constraint') for path in task_paths]
        assert all(type(e) is A1Env and e.n==1 and e.determinism=='constraint' for e in self.envs)
        assert len({id(e.m) for e in self.envs})==self.n
        for key in ['qpos','qvel','ctrl','history','servo','context','phase','actions','last_action']:
            assert len({getattr(e,key).data_ptr() for e in self.envs})==self.n
        self.task=PolicyTaskBatch([e.task for e in self.envs]);self.stream=torch.cuda.Stream();torch.cuda.set_stream(self.stream)
        self.mask=self.task.mask.expand(self.n,-1).clone()
        self.state_history=torch.zeros(self.n,3,287,device='cuda');self.action_history=torch.zeros(self.n,3,52,device='cuda')
        self.context=torch.zeros(self.n,276,device='cuda');self.phase=torch.zeros(self.n,dtype=torch.long,device='cuda');self.last_action=torch.zeros(self.n,52,device='cuda')
        root=np.random.default_rng();root.bit_generator.state=copy.deepcopy(parent_worker_rng)
        self.lane_seeds=root.integers(0,2**63-1,size=self.n).tolist();self.rngs=[np.random.default_rng(s) for s in self.lane_seeds]
        self.root_rng_after_derivation=copy.deepcopy(root.bit_generator.state)
        self.real_controls=0;self.warmup_controls=sum(e.physical_controls for e in self.envs);self.episodes=[]
        self.ep_ids=[0]*self.n;self.ep_returns=[0.]*self.n;self.ep_controls=[0]*self.n;self.reset_records=[]
        self.audit=dict(input_checks=0,history_checks=0,reset_isolation_checks=0,max_obs_error=0.,max_goal_error=0.,max_value_input_error=0.)
        for i in range(self.n):self.reset_lane(i)
        with torch.no_grad():
            self.inference();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=self.stream):self.inference()

    @torch.no_grad()
    def rollout(self,n=2048,should_stop=lambda:False):
        assert n>0 and n%self.n==0
        torch.cuda.set_stream(self.stream)
        keys=['obs','goal','value_input','action','old_logprob','old_value','reward','done','mask','phase','episode_id']
        cols={k:[] for k in keys};first_real=self.real_controls
        for tick in range(n//self.n):
            if should_stop():break
            self.graph.replay()
            if self.validate and tick in [0,1,31,127,255]:self.check_inputs()
            for key,value in [('obs',self.obs),('goal',self.goal),('value_input',self.value_input),('action',self.action),('old_logprob',self.logprob),('old_value',self.value),('mask',self.mask),('phase',self.phase)]:cols[key].append(value.clone())
            cols['episode_id'].append(torch.tensor(self.ep_ids,device='cuda'))
            if self.validate:before_sh=self.state_history.clone();before_ah=self.action_history.clone()
            for i,e in enumerate(self.envs):
                e.torch_stream.wait_stream(self.stream)
                with torch.cuda.stream(e.torch_stream):wp.set_stream(e.stream);e.step(self.action[i:i+1])
            for e in self.envs:self.stream.wait_stream(e.torch_stream)
            with torch.cuda.stream(self.stream):
                states=torch.cat([e.current_state for e in self.envs]);last=torch.cat([e.last_action for e in self.envs]);phases=torch.cat([e.phase for e in self.envs])
                reward=torch.cat([e.reward for e in self.envs]);done=torch.cat([e.done for e in self.envs]);cols['reward'].append(reward.clone());cols['done'].append(done.clone())
                self.state_history.copy_(torch.cat([self.state_history[:,1:],states[:,None]],1));self.action_history.copy_(torch.cat([self.action_history[:,1:],last[:,None]],1));self.last_action.copy_(last);self.phase.copy_(phases)
                if self.validate:
                    assert torch.equal(self.state_history[:,:2],before_sh[:,1:]) and torch.equal(self.state_history[:,-1],states)
                    assert torch.equal(self.action_history[:,:2],before_ah[:,1:]) and torch.equal(self.action_history[:,-1],last)
                    assert all(torch.equal(self.action[i],e.actions[0]) for i,e in enumerate(self.envs));self.audit['history_checks']+=self.n
                host=torch.cat([torch.cat([e.reward[:,None],e.done.float()[:,None],e.info['reason'].float()[:,None],e.info['regular_success'].float()[:,None],e.info['strict_success'].float()[:,None],e.info['mean_errors'],e.count[:,None]],-1) for e in self.envs]).cpu().numpy()
            self.real_controls+=self.n
            for i,row in enumerate(host):
                self.ep_returns[i]+=float(row[0]);self.ep_controls[i]+=1
                assert int(row[-1])==self.ep_controls[i]
                if bool(row[1]):
                    e=self.envs[i]
                    self.episodes.append(dict(lane=i,episode_id=self.ep_ids[i],task=e.task.meta['task_id'],reset_mode='uniform_reference',reset_memory_mode='velocity_consistent',bootstrap=False,controls=self.ep_controls[i],start_phase=e.start_phase,seed=e.context_record['seed'],return_sum=self.ep_returns[i],failure_reason=int(row[2]),regular_success=bool(row[3]),strict_success=bool(row[4]),mean_errors=row[5:11].tolist()))
                    self.reset_lane(i)
        if not cols['reward']:return None
        self.graph.replay();bootstrap=self.value.clone()
        time_major={k:torch.stack(v) for k,v in cols.items()}
        advantage,returns=per_world_gae(time_major['reward'],time_major['old_value'],time_major['done'],bootstrap)
        time_major.update(advantage=advantage,**{'return':returns})
        d={k:v.flatten(0,1) for k,v in time_major.items()}
        assert len(d['reward'])==self.real_controls-first_real
        if self.validate:
            ids=time_major['episode_id'];ended=time_major['done']
            assert torch.equal(ids[1:]-ids[:-1],ended[:-1].to(ids.dtype))
        self.last_time_major={k:time_major[k].clone() for k in ['reward','old_value','done','advantage','return','episode_id']};self.last_bootstrap=bootstrap
        return d

