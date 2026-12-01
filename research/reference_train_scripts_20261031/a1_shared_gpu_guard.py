"""Yield this bounded probe when an unrelated workload starts or grows."""
def other_workload_changed(before,current,own_pid,growth_limit_mib=512):
 baseline={p['pid']:p['memory_mib'] for p in before}
 for p in current:
  if p['pid']==own_pid:continue
  if p['pid'] not in baseline:return True
  if p['memory_mib'] is None or baseline[p['pid']] is None:return True
  if p['memory_mib']>baseline[p['pid']]+growth_limit_mib:return True
 return False
