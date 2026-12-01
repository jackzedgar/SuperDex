"""All40 original-physics collection smoke; never creates quality passports."""
import argparse,gc,json,os,sys,time
from pathlib import Path
import torch
from a1_data_sources import ROOT,RUN,write

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert os.environ['A1_REMOTE_JOB_NAME']==a.run
    import collect_a1_episodes as collect
    out=RUN/a.run;out.mkdir(parents=True,exist_ok=False);rows=json.loads((ROOT/'configs/a1_probe40_v1.json').read_text())['tasks'];assert len(rows)==40
    checkpoint=RUN/'collector_full_v5_reset_memory_001/checkpoint_final.pt';started=time.monotonic();summaries=[]
    write(out/'registration.json',dict(formal=False,tasks=40,requested_controls_per_task=256,physics='original frozen scenes via bitwise-validated MJB',reset='original collection reset',policy='frozen v5 with original collection noise',weights_updated=False,formal_quality_passport=False,fixed_test_opened=False))
    for i,row in enumerate(rows):
        if collect.stop:break
        task=row['task_id'];target=out/task
        sys.argv=['collect_a1_episodes.py','--task',task,'--checkpoint',str(checkpoint),'--quality','hardware_smoke_only','--controls','256','--output',str(target),'--seed',str(1800043000+i),'--smoke']
        before=time.monotonic();collect.main();summary=json.loads((target/'summary.json').read_text());assert not summary['formal']
        summaries.append(dict(task=task,wall_seconds_including_environment_build=time.monotonic()-before,**summary));write(out/'progress.json',dict(tasks_complete=len(summaries),tasks=40,seconds=time.monotonic()-started,rows=summaries))
        gc.collect();torch.cuda.empty_cache()
    controls=sum(r['new_controls_this_process'] for r in summaries);wall=time.monotonic()-started
    write(out/'summary.json',dict(status='complete' if len(summaries)==40 else 'budget_stop',formal=False,tasks_complete=len(summaries),tasks=40,real_controls=controls,seconds_including_compile_and_IO=wall,real_controls_per_process_second=controls/wall,naive_12m_GPUh_extrapolation=12000000*wall/controls/3600 if controls else None,extrapolation_caveat='Short smoke, includes40 cold environment builds; current weak policy episode lengths differ from eventual quality-band policies. Not enough evidence alone to reduce collection budget.',rows=summaries,formal_A1_complete=False))

if __name__=='__main__':main()
