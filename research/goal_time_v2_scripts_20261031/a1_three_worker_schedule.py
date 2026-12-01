"""Three8world workers retain the original2048-control global PPO batch."""
WORKERS=3;WORLDS=8;UPDATES_PER_BLOCK=6;GROUPS=5;UPDATES_PER_CYCLE=30
def rollout_controls(iteration,rank):
 if type(iteration) is not int or iteration<0 or rank not in range(WORKERS):raise ValueError('Nonnegative iteration and rank0..2 required')
 return 688 if rank==iteration%3 else 680
def group_index(iteration,rank):
 if type(iteration) is not int or iteration<0 or rank not in range(WORKERS):raise ValueError('Nonnegative iteration and rank0..2 required')
 return ((iteration//UPDATES_PER_BLOCK)*WORKERS+rank)%GROUPS
def at_block_start(iteration):return iteration%UPDATES_PER_BLOCK==0
def at_cycle_end(completed_updates):return completed_updates>0 and completed_updates%UPDATES_PER_CYCLE==0
