"""Complete only the ten unmeasured tasks after the recorded locale failure."""
import argparse,gc,json,os,sys,time,locale
from pathlib import Path
import torch,warp as wp
from a1_data_sources import ROOT,RUN,write

def main():
 p=argparse.ArgumentParser();p.add_argument('--configuration',type=Path,required=True);a=p.parse_args();c=json.loads(a.configuration.read_text())
 assert sys.flags.utf8_mode==1 and locale.getpreferredencoding(False).lower()=='utf-8'
 assert os.environ['A1_REMOTE_JOB_NAME']==c['run'] and c['formal'] is False
 assert c['limit_seconds']==600 and len(c['tasks'])==10
 cache=ROOT/c['reuse_kernel_cache'];assert cache.is_dir() and cache.resolve().is_relative_to(ROOT)
 wp.config.kernel_cache_dir=str(cache)
 import collect_a1_episodes as collect
 out=RUN/c['run'];out.mkdir(parents=True,exist_ok=False);write(out/'registration.json',c)
 manifest=json.loads((ROOT/'configs/a1_probe40_v1.json').read_text())['tasks']
 assert [r['task'] for r in c['tasks']]==[r['task_id'] for r in manifest[30:]]
 rows=[];started=time.monotonic()
 for row in c['tasks']:
  if collect.stop:break
  target=out/row['task'];sys.argv=['collect_a1_episodes.py','--task',row['task'],'--checkpoint',str(ROOT/c['checkpoint']),
   '--quality','hardware_smoke_only','--controls','256','--output',str(target),'--seed',str(row['seed']),'--smoke']
  before=time.monotonic();collect.main();summary=json.loads((target/'summary.json').read_text());assert not summary['formal']
  rows.append(dict(task=row['task'],wall_seconds_including_environment_build=time.monotonic()-before,**summary))
  write(out/'progress.json',dict(tasks_complete=len(rows),tasks=10,seconds=time.monotonic()-started,rows=rows))
  gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',dict(status='complete' if len(rows)==10 else 'budget_stop',formal=False,tasks_complete=len(rows),tasks=10,rows=rows,
  seconds_including_compile_and_IO=time.monotonic()-started,formal_A1_complete=False,
  limitation='Completes ten tasks missing after recorded locale failure. Uses prior exact-source Warp cache; two process lifetimes and preparation costs must remain visible.'))

if __name__=='__main__':main()
