"""Deterministic full-reference finger correction, source wrists/object preserved.

Geometric engineering preprocessing only. It does not alter simulation collision
masks, source assets, the old benchmark, policy weights or success thresholds.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np,mujoco
from scipy.optimize import least_squares
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def repair(row):
 started=time.monotonic();parent=R/row['parent_task_path'];out=R/'data/a1_processed/tasks'/row['task_id'];out.mkdir(exist_ok=False)
 for name,digest in row['parent_hashes'].items():assert sha(parent/name)==digest,name
 with np.load(parent/'reference.npz') as source:a={k:source[k].copy() for k in source.files}
 qualification=json.loads((parent/'qualification.json').read_text());selection=json.loads((parent/'source_selection.json').read_text())
 selection.update(task_id=row['task_id'],parent_task_id=row['parent_task_id'],reference_revision='finger_collision_correction_v3',retarget_version=5)
 selection.update(scene_revision='palm_decomp_v1',registered_candidate_scene_sha256=row['scene_override_sha256']);write(out/'source_selection.json',selection);scene_source=R/row['scene_override'];assert sha(scene_source)==row['scene_override_sha256'];(out/'scene.xml').write_bytes(scene_source.read_bytes())
 m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);sides=qualification['hands'];nu=m.nu
 free=np.concatenate([np.arange(h*26+6,h*26+26) for h in range(len(sides))]);fixed_indices=np.array([i for i in range(m.nq) if i not in set(free)])
 hand=np.flatnonzero(m.geom_contype==1);objects=set(np.flatnonzero(m.geom_contype==2).tolist());hand_index={int(g):i for i,g in enumerate(hand)}
 sites=[m.site(s+'_'+label+'_'+str(i)).id for s in sides for label in ['tip','mid'] for i in range(1,6)]
 weights=np.tile(np.repeat([1.]*5+[.4]*5,3),len(sides))
 def excluded(i,j):
  b1,b2=int(m.geom_bodyid[i]),int(m.geom_bodyid[j]);w1,w2=int(m.body_weldid[b1]),int(m.body_weldid[b2]);p1,p2=int(m.body_weldid[m.body_parentid[w1]]),int(m.body_weldid[m.body_parentid[w2]])
  return w1==w2 or (not int(m.opt.disableflags)&int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT) and w1 and w2 and (w1==p2 or w2==p1)) or ((min(b1,b2)<<16)+max(b1,b2)) in set(int(s) for s in m.exclude_signature)
 pairs=[(int(i),int(j)) for i in hand for j in hand if i<j and not excluded(i,j)]
 pi=np.array([i for i,j in pairs]);pj=np.array([j for i,j in pairs]);bounds=m.geom_rbound[pi]+m.geom_rbound[pj]+.005
 original_q=a['qpos'].copy();qpos=original_q.copy();points=[];errors=[];object_pen=[];self_pen=[];nfevs=[];penalty_used=[];previous=None
 def place(q,frame):d.qpos[:]=original_q[frame];d.qpos[free]=q;mujoco.mj_fwdPosition(m,d)
 def self_value_gradient(i,j):
  endpoints=np.empty(6);dist=float(mujoco.mj_geomDistance(m,d,i,j,.005,endpoints))
  if dist>=-.0005:return dist,np.zeros(len(free))
  normal=(endpoints[3:]-endpoints[:3])/dist;j1=np.zeros((3,m.nv));j2=j1.copy();jr=j1.copy()
  mujoco.mj_jac(m,d,j1,jr,endpoints[:3],int(m.geom_bodyid[i]));mujoco.mj_jac(m,d,j2,jr,endpoints[3:],int(m.geom_bodyid[j]))
  return dist,normal@(j2-j1)[:,free]
 def metrics():
  sp=0.
  for index in np.flatnonzero(np.linalg.norm(d.geom_xpos[pi]-d.geom_xpos[pj],axis=1)<=bounds):sp=max(sp,max(0.,-float(mujoco.mj_geomDistance(m,d,*pairs[index],.005,None))))
  op=max([max(0.,-float(c.dist)) for c in d.contact if int(c.geom1) in objects or int(c.geom2) in objects]+[0.])
  return sp,op
 for frame in range(len(qpos)):
  assert time.monotonic()-started<540,'Registered per-task wall limit'
  target=np.concatenate([a['human_keypoints'][frame,['right','left'].index(s),:10] for s in sides])
  lower,upper=m.jnt_range[free].T;lower=lower.copy()+1e-6;upper=upper.copy()-1e-6
  anchor=original_q[frame,free] if previous is None else previous
  if previous is not None:lower=np.maximum(lower,previous-.4);upper=np.minimum(upper,previous+.4)
  q=np.clip(original_q[frame,free],lower+1e-8,upper-1e-8);total_nfev=0
  for penalty in [5.,10.,20.,40.]:
   cache={}
   def calc(q):
    assert time.monotonic()-started<540
    if 'q' in cache and np.array_equal(q,cache['q']):return cache['r'],cache['j']
    place(q,frame);res=[(d.site_xpos[sites]-target).ravel()*weights,.002*(q-anchor)];joints=[]
    for k,sid in enumerate(sites):
     jp0=np.zeros((3,m.nv));jr0=jp0.copy();mujoco.mj_jacSite(m,d,jp0,jr0,int(sid));joints.append(jp0[:,free]*weights[k*3:(k+1)*3,None])
    jac=[np.concatenate(joints),.002*np.eye(len(free))]
    op=np.zeros(len(hand));oj=np.zeros((len(hand),len(free)))
    for c in d.contact:
     g1,g2=int(c.geom1),int(c.geom2);hg=g1 if g2 in objects else g2 if g1 in objects else -1
     if hg not in hand_index:continue
     k=hand_index[hg];depth=min(float(c.dist)+.0005,0.)
     if depth<op[k]:
      op[k]=depth;jp0=np.zeros((3,m.nv));jr0=jp0.copy();mujoco.mj_jac(m,d,jp0,jr0,c.pos,int(m.geom_bodyid[hg]));oj[k]=(1 if hg==g2 else -1)*c.frame[:3]@jp0[:,free]
    sp=np.zeros(len(pairs));sj=np.zeros((len(pairs),len(free)))
    for k in np.flatnonzero(np.linalg.norm(d.geom_xpos[pi]-d.geom_xpos[pj],axis=1)<=bounds):
     dist,grad=self_value_gradient(*pairs[k]);sp[k]=min(dist+.0005,0.);sj[k]=grad if sp[k]<0 else 0.
    res.extend([penalty*op,penalty*sp]);jac.extend([penalty*oj,penalty*sj])
    cache.update(q=q.copy(),r=np.concatenate(res),j=np.concatenate(jac));return cache['r'],cache['j']
   sol=least_squares(lambda q:calc(q)[0],q,jac=lambda q:calc(q)[1],bounds=(lower,upper),max_nfev=100 if frame==0 else 30,ftol=1e-6,xtol=1e-6,gtol=1e-6)
   q=sol.x;total_nfev+=sol.nfev;place(q,frame);sp,op=metrics()
   if max(sp,op)<=.002:break
  previous=q.copy();qpos[frame,free]=q;points.append(d.site_xpos[sites].copy());errors.append(np.linalg.norm(d.site_xpos[sites]-target,axis=1));object_pen.append(op);self_pen.append(sp);nfevs.append(total_nfev);penalty_used.append(penalty)
  if frame%50==0:
   progress=dict(frame=frame,frames=len(qpos),seconds=time.monotonic()-started,max_object_penetration_mm=1000*max(object_pen),max_self_penetration_mm=1000*max(self_pen))
   write(out/'correction_progress.json',progress);print(json.dumps(progress),flush=True)
 assert np.array_equal(qpos[:,fixed_indices],original_q[:,fixed_indices])
 v=a['qvel'].copy();v[:-1,free]=np.diff(qpos[:,free],axis=0)/.02;v[-1,free]=v[-2,free]
 assert np.max(abs(v[:,free]))<=20+1e-8
 a.update(qpos=qpos,qvel=v,ctrl=qpos[:,:nu],robot_points=np.array(points),errors_m=np.array(errors),penetration_m=np.array(object_pen),self_penetration_m=np.array(self_pen),correction_nfev=np.array(nfevs),correction_penalty=np.array(penalty_used))
 np.savez_compressed(out/'reference.npz',**a)
 tips=np.array(errors).reshape(len(qpos),len(sides),10)[:,:,:5]
 gates=dict(finite=bool(np.isfinite(qpos).all() and np.isfinite(v).all()),tip_p95_le20mm=bool(np.quantile(tips,.95)<=.02),initial_penetration_le3mm=bool(object_pen[0]<=.003),max_penetration_le5mm=bool(max(object_pen)<=.005),joint_speed_le25rad_s=bool(np.max(abs(v[:,free]))<=25),duration_ge0p8s=bool(a['time_s'][-1]>=.8))
 self_gates=dict(initial_self_penetration_le3mm=self_pen[0]<=.003,max_self_penetration_le5mm=max(self_pen)<=.005)
 qualification.update(task_id=row['task_id'],retarget_version=5,reference_revision='finger_collision_correction_v3',parent_task_id=row['parent_task_id'],parent_artifacts=row['parent_hashes'],tip_mean_mm=float(tips.mean()*1000),tip_p95_mm=float(np.quantile(tips,.95)*1000),max_penetration_mm=1000*max(object_pen),initial_penetration_mm=1000*object_pen[0],max_self_penetration_mm=1000*max(self_pen),initial_self_penetration_mm=1000*self_pen[0],gates=gates,self_geometry_gates=self_gates,kinematic_candidate=all(gates.values()),self_geometry_candidate=all(self_gates.values()),physical_qualification='PENDING independent all-frame audit, source support and model-context review',cpu_wall_seconds=time.monotonic()-started)
 write(out/'qualification.json',qualification)
 result=dict(status='FULL_REFERENCE_FINGER_COLLISION_CORRECTION_COMPLETE',task_id=row['task_id'],parent_task_id=row['parent_task_id'],frames=len(qpos),seconds=time.monotonic()-started,source_wrists_objects_preserved=True,scene_bytes_match_registered_candidate=sha(out/'scene.xml')==row['scene_override_sha256'],original_scene_unchanged=sha(parent/'scene.xml')==row['parent_hashes']['scene.xml'],nonfinger_velocities_preserved=bool(np.array_equal(v[:,[i for i in range(m.nv) if i not in set(free)]],np.load(parent/'reference.npz')['qvel'][:,[i for i in range(m.nv) if i not in set(free)]])),max_finger_speed_rad_s=float(np.max(abs(v[:,free]))),penalty_frame_counts={str(w):penalty_used.count(w) for w in [5.,10.,20.,40.]},qualification=qualification,physical_steps=0,GPU_used=False,policy_evaluated=False,formal_qualified=False)
 write(out/'correction_report.json',result);return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True,type=Path);ap.add_argument('--index',required=True,type=int);a=ap.parse_args();c=json.loads(a.config.read_text());print(json.dumps(repair(c['candidates'][a.index])),flush=True)
if __name__=='__main__':main()
