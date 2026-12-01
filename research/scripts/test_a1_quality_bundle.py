"""Synthetic CPU fixtures only; no real quality policy or dataset is produced."""
import copy,importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from a1_quality_bundle import assemble,verify_selection,sha,policy_digest
from a1_collection_protocol import FROZEN_COLLECTION_PROTOCOL
from a1_reference_training_protocol import reset_protocol
from a1_pooled_shared_protocol import summarize_development
from a1_replicated_collector_qualification import qualify_replicated_development

SEEDS=[280046,280047,280048,280049]
COUNTS={'20':32,'50':80,'80':128}

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')

class QualityBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='a1_quality_bundle_SYNTHETIC_')
        self.root=Path(self.temporary.name);self.selection={}
        (self.root/'parent_fixture.pt').write_bytes(b'Synthetic parent hash witness, not a real checkpoint')
        (self.root/'source_fixture.txt').write_text('Synthetic frozen source witness')
        self.tasks=[]
        for i in range(40):
            name=f'synthetic_task_{i:02d}';path='data/fixture_tasks/'+name
            (self.root/path).mkdir(parents=True)
            np.savez(self.root/path/'reference.npz',qpos=np.zeros((3,1),np.float32))
            self.tasks.append(dict(task_id=name,task_path=path,stratum='stratum'+str(i//10),object_key='object'+str(i%19),hands=['right','left']))
        write(self.root/'configs/a1_probe40_v1.json',dict(tasks=self.tasks,SYNTHETIC_TEST_ONLY=True))
        for quality,count in COUNTS.items():self.make_quality(quality,[count,count])

    def tearDown(self):self.temporary.cleanup()

    def make_quality(self,quality,counts):
        run='synthetic_fixture_q'+quality;folder=self.root/'runs/a1_full_20261028'/run;folder.mkdir(parents=True,exist_ok=True)
        cfg=dict(run=run,phase0_probability=.5,original_memory_at_phase0=False,mixture_seed=1,training_reset_protocol=reset_protocol(.5,False,1),reset_mode='phase0_reference_mixture',global_batch=2048,workers=1,development_seeds=SEEDS,smoke=False,updates=240,development_milestones=[0,120,240],development_replays=2,quality_passports_allowed=True,early_learning_stop=False,manifest_sha256=sha(self.root/'configs/a1_probe40_v1.json'),parent_checkpoint='parent_fixture.pt',parent_sha256=sha(self.root/'parent_fixture.pt'),source_hashes={'source_fixture.txt':sha(self.root/'source_fixture.txt')})
        policy={'SYNTHETIC_TEST_PARAMETER':torch.tensor([float(quality)])};fingerprint=policy_digest(policy);replays=[];evidence=[]
        for repeat,count in enumerate(counts):
            rows=[]
            for task in self.tasks:
                for seed in SEEDS:
                    success=len(rows)<count;pos=.01 if success else .05
                    rows.append(dict(task=task['task_id'],seed=seed,controls=2,failure_reason=0,regular_success=success,strict_success=success,mean_errors=[pos,.1,.01,.01,.01,.01],error_trace_m_rad=[[pos,.1],[pos,.1]]))
            replay=dict(summarize_development(rows,[r['task_id'] for r in self.tasks],SEEDS),policy_sha256=fingerprint,updates=120,controls=3447979)
            path=folder/f'evaluation_0000120_repeat{repeat}.json';write(path,replay);replays.append(replay);evidence.append(dict(file=str(path.relative_to(self.root)),sha256=sha(path)))
        qualification=qualify_replicated_development(replays,[r['task_id'] for r in self.tasks],SEEDS)
        band={k:qualification[k] for k in ['updates','controls','regular_success_rate','strict_success_rate','regular_replay_rates','strict_replay_rates']};band['evaluation_evidence']=evidence
        checkpoint=dict(configuration=cfg,policy=policy,policy_sha256=fingerprint,formal=True,smoke=False,quality_passports_allowed=True,manifest_sha256=cfg['manifest_sha256'],parent_checkpoint_sha256=cfg['parent_sha256'],new_updates=120,controls=3447979,bands={quality:band})
        cp_path=folder/f'quality_{quality}.pt';torch.save(checkpoint,cp_path)
        passport=dict(schema_version=3,status='DEVELOPMENT_BAND_REACHED',quality=quality,checkpoint=str(cp_path.relative_to(self.root)),checkpoint_sha256=sha(cp_path),probe40_frozen=True,task_ids=[r['task_id'] for r in self.tasks],manifest_sha256=cfg['manifest_sha256'],formal=True,reset_mode='uniform_reference',collection_protocol=FROZEN_COLLECTION_PROTOCOL,training_reset_mode=cfg['reset_mode'],training_reset_protocol=cfg['training_reset_protocol'],replicated_qualification=True,qualification_rule=qualification['qualification_rule'],unique_task_seed_combinations=160,physical_replays_each=2,**band)
        passport_path=folder/f'quality_{quality}_passport.json';write(passport_path,passport)
        audit=dict(status='REFERENCE_CONTINUATION_ARM_TERMINAL_CPU_AUDIT_PASS',quality_passports={quality:passport},receipt=dict(name=run,status='finished',reason='completed',returncode=0,identity_checked_alive=False),evaluations={f'120_repeat{k}':dict(sha256=evidence[k]['sha256'],regular=counts[k],strict=counts[k]) for k in range(2)},SYNTHETIC_TEST_ONLY=True)
        audit_path=folder/'synthetic_audit.json';write(audit_path,audit)
        self.selection[quality]=dict(passport=str(passport_path.relative_to(self.root)),terminal_audit=str(audit_path.relative_to(self.root)))

    def refresh_evidence(self,quality):
        ppath=self.root/self.selection[quality]['passport'];p=json.loads(ppath.read_text())
        for item in p['evaluation_evidence']:item['sha256']=sha(self.root/item['file'])
        cp_path=self.root/p['checkpoint'];cp=torch.load(cp_path,map_location='cpu',weights_only=False);cp['bands'][quality]['evaluation_evidence']=copy.deepcopy(p['evaluation_evidence']);torch.save(cp,cp_path);p['checkpoint_sha256']=sha(cp_path);write(ppath,p)
        apath=self.root/self.selection[quality]['terminal_audit'];a=json.loads(apath.read_text());a['quality_passports'][quality]=p
        for k,item in enumerate(p['evaluation_evidence']):a['evaluations'][f'120_repeat{k}']['sha256']=item['sha256']
        write(apath,a)

    def test_cross_run_catalog_preserves_original_passports_and_checkpoints(self):
        catalog=assemble(self.root,self.selection,'fixture_catalog')
        self.assertEqual(catalog['status'],'VERIFIED_QUALITY_BUNDLE');self.assertEqual(catalog['execution_type'],'catalog_only_no_training')
        for q,item in self.selection.items():
            target=self.root/'runs/a1_full_20261028/fixture_catalog'/f'quality_{q}_passport.json'
            self.assertEqual(target.read_bytes(),(self.root/item['passport']).read_bytes())
            self.assertIn('synthetic_fixture_q'+q,catalog['bands'][q]['checkpoint'])

    def test_missing_quality_creates_no_catalog(self):
        del self.selection['80']
        with self.assertRaises(ValueError):assemble(self.root,self.selection,'missing')
        self.assertFalse((self.root/'runs/a1_full_20261028/missing').exists())

    def test_one_replay_outside_band_cannot_pass_by_averaging(self):
        self.make_quality('20',[32,22])
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_modified_checkpoint_is_rejected(self):
        p=json.loads((self.root/self.selection['20']['passport']).read_text())
        with (self.root/p['checkpoint']).open('ab') as f:f.write(b'altered')
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_changed_source_is_rejected(self):
        (self.root/'source_fixture.txt').write_text('changed source')
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_missing_checkpoint_band_record_is_rejected(self):
        path=self.root/self.selection['20']['passport'];p=json.loads(path.read_text());cp_path=self.root/p['checkpoint']
        cp=torch.load(cp_path,map_location='cpu',weights_only=False);cp['bands']['20']={};torch.save(cp,cp_path);p['checkpoint_sha256']=sha(cp_path);write(path,p)
        audit_path=self.root/self.selection['20']['terminal_audit'];audit=json.loads(audit_path.read_text());audit['quality_passports']['20']=p;write(audit_path,audit)
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_failed_audit_is_rejected(self):
        path=self.root/self.selection['20']['terminal_audit'];a=json.loads(path.read_text());a['status']='FAILED';write(path,a)
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_inconsistent_physical_success_flags_are_rejected(self):
        p=json.loads((self.root/self.selection['20']['passport']).read_text());path=self.root/p['evaluation_evidence'][0]['file'];d=json.loads(path.read_text())
        d['all_conditions'][0]['mean_errors'][0]=.2;d['all_conditions'][0]['error_trace_m_rad']=[[.2,.1],[.2,.1]];write(path,d);self.refresh_evidence('20')
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_existing_catalog_and_path_escape_are_rejected(self):
        assemble(self.root,self.selection,'existing')
        with self.assertRaises(ValueError):assemble(self.root,self.selection,'existing')
        with self.assertRaises(ValueError):assemble(self.root,self.selection,'../outside')
        self.selection['20']['passport']='../outside/passport.json'
        with self.assertRaises(ValueError):verify_selection(self.root,self.selection)

    def test_current_coordinator_builds_all120_shards_from_cross_run_catalog(self):
        assemble(self.root,self.selection,'fixture_catalog')
        path=Path(__file__).with_name('a1_full_pipeline_storage80_20261031.py')
        spec=importlib.util.spec_from_file_location('quality_bundle_coordinator_fixture',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.ROOT=self.root;module.RUN=self.root/'runs/a1_full_20261028';module.RUNNAME='fixture_catalog';module.status=lambda *a,**k:None;module.write=write;module.idle_gpus=lambda:[0,1,2]
        calls=[]
        def launch(name,gpu,seconds,phase,command):
            self.assertEqual((seconds,phase),(9000,'collection'))
            args={command[i]:command[i+1] for i in range(2,len(command),2)}
            self.assertEqual(args['--controls'],'100000');self.assertEqual(args['--independent-worlds'],'8')
            q=args['--quality'];self.assertIn('synthetic_fixture_q'+q,args['--checkpoint']);self.assertIn('fixture_catalog',args['--passport'])
            write(Path(args['--output'])/'summary.json',dict(status='quota_complete',real_dataset_controls=100000,SYNTHETIC_TEST_ONLY=True));calls.append(args)
            return type('SyntheticProcess',(),{'poll':lambda self:0})()
        module.launch=launch
        with patch('subprocess.Popen',side_effect=AssertionError('GPU subprocess forbidden in fixture')),patch.object(module.time,'sleep',lambda _:None):module.collect()
        self.assertEqual(len(calls),120);self.assertEqual(len({(r['--task'],r['--quality']) for r in calls}),120)
        for i,task in enumerate(self.tasks):self.assertEqual({r['--seed'] for r in calls if r['--task']==task['task_id']},{str(1800043000+i*100000)})
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
