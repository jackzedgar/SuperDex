"""Preregistered four-task hardware cost comparison; no policy update or formal data."""
import argparse,gc,hashlib,json,os,socket,getpass,sys,time
from pathlib import Path
import torch
from a1_data_sources import ROOT,RUN,write

def main():
 p=argparse.ArgumentParser();p.add_argument('--configuration',type=Path,required=True);a=p.parse_args()
 assert socket.gethostname()=='Lambda' and getpass.getuser()=='youran'
 c=json.loads(a.configuration.read_text());assert c['formal'] is False and c['limit_seconds']==900
 assert c['run']=='hardware_lambda_collection_comparison_20261030_001' and len(c['tasks'])==4
 for relative,expected in c['source_hashes'].items():assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,relative
 assert os.environ['A1_PORTABLE_MODEL_MANIFEST']=='runs/a1_full_20261028/portable_models_20261030_001/manifest.json'
 torch.cuda.set_per_process_memory_fraction(1536/(torch.cuda.get_device_properties(0).total_memory/1024**2))
 import collect_a1_episodes as collect
 out=RUN/c['run'];out.mkdir(parents=True,exist_ok=False);write(out/'registration.json',c)
 rows=[];started=time.monotonic()
 for row in c['tasks']:
  if collect.stop:break
  target=out/row['task'];sys.argv=['collect_a1_episodes.py','--task',row['task'],'--checkpoint',str(ROOT/c['checkpoint']),
    '--quality','hardware_smoke_only','--controls','256','--output',str(target),'--seed',str(row['seed']),'--smoke']
  before=time.monotonic();collect.main();summary=json.loads((target/'summary.json').read_text());assert not summary['formal']
  rows.append(dict(task=row['task'],wall_seconds_including_environment_build=time.monotonic()-before,**summary))
  write(out/'progress.json',dict(tasks_complete=len(rows),tasks=4,seconds=time.monotonic()-started,rows=rows))
  gc.collect();torch.cuda.empty_cache()
 write(out/'summary.json',dict(status='complete' if len(rows)==4 else 'budget_stop',formal=False,tasks_complete=len(rows),tasks=4,rows=rows,
  seconds_including_compile_and_IO=time.monotonic()-started,formal_A1_complete=False,
  limitation='One predetermined task per stratum; same policy/seed/quotas as1202c. Machine, co-tenancy and numerics differ. Not sufficient by itself to extrapolate all40 or high-quality policy costs.'))

if __name__=='__main__':main()
