"""Full-A1 causal state contract. World poses; two hand slots, object, presence masks.

Per hand (137): q20,dq20,p3,quat_wxyz4,v_world3,w_world3,
three requested absolute controls26 (oldest first), servo pose6.
Object (13): p3,quat4,v3,w3. Total287; masks and physical context separate.
Commands are complete base+residual targets after limit, BEFORE delay. This
resolves the source document's ambiguity between normalized residual and control.
No future true state/contact labels enter any prediction.
"""
import torch
from world_model_mini import qmatrix,qmul,qconj,qexp,qlog,qnormalize
H=137; STATE=287; DELTA=116; ENCODED=337; DYNAMICS=125; COMMAND_ENCODED=58
Q=slice(0,20);DQ=slice(20,40);P=slice(40,43);R=slice(43,47);V=slice(47,50);W=slice(50,53);HISTORY=slice(53,131);SERVO=slice(131,137)
def euler_matrix(x):
    e=torch.eye(3,dtype=x.dtype,device=x.device)
    r=qmatrix(qexp(x[...,0,None]*e[0]))
    for j in [1,2]:r=r@qmatrix(qexp(x[...,j,None]*e[j]))
    return r
def euler_quaternion(x):
    e=torch.eye(3,dtype=x.dtype,device=x.device)
    return qmul(qmul(qexp(x[...,0,None]*e[0]),qexp(x[...,1,None]*e[1])),qexp(x[...,2,None]*e[2]))
def matrix_euler(r):
    # Intrinsic XYZ, the same convention as MuJoCo's chained x/y/z hinges.
    return torch.stack([torch.atan2(-r[...,1,2],r[...,2,2]),torch.asin(r[...,0,2].clamp(-1+1e-7,1-1e-7)),torch.atan2(-r[...,0,1],r[...,0,0])],-1)
def mat6(r):return r[...,:,:2].reshape(*r.shape[:-2],6)
def yaw_frame(s,mask):
    hands=s[...,:274].reshape(*s.shape[:-1],2,H)
    primary=torch.where((mask[...,0]>0)[...,None],hands[...,0,:],hands[...,1,:])
    r=qmatrix(primary[...,R]);yaw=torch.atan2(r[...,1,0],r[...,0,0])
    c=yaw.cos();sn=yaw.sin();z=torch.zeros_like(c);one=torch.ones_like(c)
    world_from_local=torch.stack([c,-sn,z,sn,c,z,z,z,one],-1).reshape(*c.shape,3,3)
    origin=torch.cat([primary[...,40:42],z[...,None]],-1)
    return world_from_local,origin
def local_vec(v,frame):return (frame.transpose(-1,-2)@v[...,None]).squeeze(-1)
def world_vec(v,frame):return (frame@v[...,None]).squeeze(-1)
def encode_command(u,frame,origin):
    pos=local_vec(u[...,:3]-origin,frame)
    rot=frame.transpose(-1,-2)@euler_matrix(u[...,3:6])
    return torch.cat([pos,mat6(rot),u[...,6:]],-1)
def encode(s,mask):
    frame,origin=yaw_frame(s,mask);hands=s[...,:274].reshape(*s.shape[:-1],2,H);obj=s[...,274:];features=[]
    for h in range(2):
        a=hands[...,h,:];wr=qmatrix(a[...,R])
        dyn=torch.cat([a[...,:40],local_vec(a[...,P]-origin,frame),mat6(frame.transpose(-1,-2)@wr),local_vec(a[...,V],frame),local_vec(a[...,W],frame)],-1)
        hist=a[...,HISTORY].reshape(*s.shape[:-1],3,26)
        controls=torch.cat([encode_command(hist[...,j,:],frame,origin) for j in range(3)],-1)
        servo=encode_command(torch.cat([a[...,SERVO],torch.zeros_like(a[...,:20])],-1),frame,origin)[...,:9]
        features.append(torch.cat([dyn,controls,servo],-1)*mask[...,h,None])
    features.append(torch.cat([local_vec(obj[...,:3]-origin,frame),mat6(frame.transpose(-1,-2)@qmatrix(obj[...,3:7])),local_vec(obj[...,7:10],frame),local_vec(obj[...,10:13],frame)],-1))
    for h in range(2):
        a=hands[...,h,:];wr=qmatrix(a[...,R])
        relative=torch.cat([local_vec(obj[...,:3]-a[...,P],wr),mat6(wr.transpose(-1,-2)@qmatrix(obj[...,3:7]))],-1)
        features.append(relative*mask[...,h,None])
    features.append(mask)
    out=torch.cat(features,-1);assert out.shape[-1]==ENCODED
    return out
def encode_dynamics(s):
    hs=s[...,:274].reshape(*s.shape[:-1],2,H);parts=[]
    for h in range(2):
        a=hs[...,h,:];parts.append(torch.cat([a[...,:43],mat6(qmatrix(a[...,R])),a[...,V],a[...,W]],-1))
    o=s[...,274:];parts.append(torch.cat([o[...,:3],mat6(qmatrix(o[...,3:7])),o[...,7:]],-1))
    out=torch.cat(parts,-1);assert out.shape[-1]==DYNAMICS;return out
def delta_between(s,target,mask):
    frame,_=yaw_frame(s,mask);ha=s[...,:274].reshape(*s.shape[:-1],2,H);hb=target[...,:274].reshape(*s.shape[:-1],2,H);parts=[]
    for h in range(2):
        a,b=ha[...,h,:],hb[...,h,:]
        # Differences use the SAME start-state frame. Never subtract two moving canonical states.
        parts.append(torch.cat([b[...,:40]-a[...,:40],local_vec(b[...,P]-a[...,P],frame),qlog(qmul(qconj(a[...,R]),b[...,R])),local_vec(b[...,V]-a[...,V],frame),local_vec(b[...,W]-a[...,W],frame)],-1)*mask[...,h,None])
    a,b=s[...,274:],target[...,274:]
    parts.append(torch.cat([local_vec(b[...,:3]-a[...,:3],frame),qlog(qmul(qconj(a[...,3:7]),b[...,3:7])),local_vec(b[...,7:10]-a[...,7:10],frame),local_vec(b[...,10:]-a[...,10:],frame)],-1))
    out=torch.cat(parts,-1);assert out.shape[-1]==DELTA;return out
def analytic_control(s,requested,mask,delay,lag_tau,zero_offset,dt=.02):
    """Isotropic position and geodesic SO(3) lag; stored as six pose coordinates.

    delay[...,hand,0] is wrist delay0..3, delay[...,hand,1] finger delay0..3.
    lag_tau[...,hand,6] and zero_offset[...,hand,20] are fixed known episode context.
    This is a declared simulated actuator assumption until measured xArm parameters exist.
    """
    hs=s[...,:274].reshape(*s.shape[:-1],2,H);u=requested.reshape(*s.shape[:-1],2,26);applied=[];servo=[]
    for h in range(2):
        a=hs[...,h,:];hist=a[...,HISTORY].reshape(*s.shape[:-1],3,26)
        queue=torch.cat([hist,u[...,h,None,:]],-2)
        index=(3-delay[...,h,:].long()).clamp(0,3)
        wrist=torch.gather(queue,-2,index[...,0,None,None].expand(*index.shape[:-1],1,26)).squeeze(-2)[...,:6]
        finger=torch.gather(queue,-2,index[...,1,None,None].expand(*index.shape[:-1],1,26)).squeeze(-2)[...,6:]
        alpha=dt/(lag_tau[...,h,:].clamp_min(0)+dt)
        position=a[...,131:134]+alpha[...,:3]*(wrist[...,:3]-a[...,131:134])
        current_q=euler_quaternion(a[...,134:137]);target_q=euler_quaternion(wrist[...,3:6])
        rotation=qmul(current_q,qexp(alpha[...,3,None]*qlog(qmul(qconj(current_q),target_q))))
        pose=torch.cat([position,matrix_euler(qmatrix(rotation))],-1)
        servo.append(pose);applied.append(torch.cat([pose,finger+zero_offset[...,h,:]],-1)*mask[...,h,None])
    return torch.stack(applied,-2),torch.stack(servo,-2)
def compose(s,delta,requested,mask,delay,lag_tau,zero_offset):
    frame,_=yaw_frame(s,mask);hs=s[...,:274].reshape(*s.shape[:-1],2,H);u=requested.reshape(*s.shape[:-1],2,26)
    _,servo=analytic_control(s,requested,mask,delay,lag_tau,zero_offset);parts=[]
    for h in range(2):
        a=hs[...,h,:];d=delta[...,h*52:(h+1)*52]
        dyn=torch.cat([a[...,:40]+d[...,:40],a[...,P]+world_vec(d[...,40:43],frame),qnormalize(qmul(a[...,R],qexp(d[...,43:46]))),a[...,V]+world_vec(d[...,46:49],frame),a[...,W]+world_vec(d[...,49:52],frame)],-1)
        hist=torch.cat([a[...,79:131],u[...,h,:]],-1)
        out=torch.cat([dyn,hist,servo[...,h,:]],-1)
        parts.append(torch.where(mask[...,h,None]>0,out,a))
    a=s[...,274:];d=delta[...,104:]
    parts.append(torch.cat([a[...,:3]+world_vec(d[...,:3],frame),qnormalize(qmul(a[...,3:7],qexp(d[...,3:6]))),a[...,7:10]+world_vec(d[...,6:9],frame),a[...,10:]+world_vec(d[...,9:12],frame)],-1))
    return torch.cat(parts,-1)
def empty_state(batch,device='cpu',dtype=torch.float32):
    s=torch.zeros(batch,STATE,device=device,dtype=dtype)
    s[:,43]=1;s[:,H+43]=1;s[:,277]=1
    return s

# ---- W2 (plan fallback B, Stage 4 G1 round 3): structured object head. -------------------------------------------
# The 12 object outputs become: contact acceleration a_c = F/m (3, yaw frame), contact angular acceleration
# alpha_c = I^-1 tau (3, yaw frame), position residual (3, yaw frame), rotation residual (3, body frame). Velocities
# follow by Newton-Euler about the COM with the episode's mass / COM offset / principal inertia from the context and
# gravity; the pose by integrating those velocities over the 20 ms control step (W2_THETA weighs the start velocity:
# .45 = constant acceleration over MuJoCo's 10 semi-implicit substeps), plus the learned residual, because the
# measured floor of pure velocity integration on PPO-Sim data is not zero (s4_g1_kin.py). Without contact the
# object only falls; hands are exactly W0.
DT=.02;GRAVITY=(0.,0.,-9.81);W2_THETA=.45;W2_MODE='origin'
def object_frames(q,ctx):
    """World-from-principal rotation and the COM offset (world) of object orientation q."""
    rb=qmatrix(q);return rb@qmatrix(qexp(ctx[...,145:148])),world_vec(ctx[...,139:142],rb)
def object_gyro(q,w,ctx):
    """I^-1 (w x I w) in world coordinates (Euler's equations in the principal frame)."""
    rp,_=object_frames(q,ctx);i=ctx[...,142:145].clamp_min(1e-12);x=(rp.transpose(-1,-2)@w[...,None]).squeeze(-1)
    g=torch.stack([(i[...,2]-i[...,1])/i[...,0]*x[...,1]*x[...,2],(i[...,0]-i[...,2])/i[...,1]*x[...,2]*x[...,0],(i[...,1]-i[...,0])/i[...,2]*x[...,0]*x[...,1]],-1)
    return world_vec(g,rp)
def w2_pose(o,v2,w2,ctx):
    """Integrated (residual-free) orientation and origin position after one control step to velocities (v2 origin, w2)."""
    p,q,v,w=o[...,:3],o[...,3:7],o[...,7:10],o[...,10:13]
    q2=qnormalize(qmul(qexp(DT*(W2_THETA*w+(1-W2_THETA)*w2)),q))
    if W2_MODE=='origin':return p+DT*(W2_THETA*v+(1-W2_THETA)*v2),q2
    _,arm=object_frames(q,ctx);_,arm2=object_frames(q2,ctx)
    c=p+arm+DT*(W2_THETA*(v+torch.linalg.cross(w,arm))+(1-W2_THETA)*(v2+torch.linalg.cross(w2,arm2)))
    return c-arm2,q2
def w2_object(o,d,frame,ctx):
    """Next object state (13) from the 12 W2 outputs d."""
    p,q,v,w=o[...,:3],o[...,3:7],o[...,7:10],o[...,10:13];g=torch.tensor(GRAVITY,dtype=o.dtype,device=o.device)
    _,arm=object_frames(q,ctx)
    w2=w+DT*(world_vec(d[...,3:6],frame)-object_gyro(q,w,ctx))
    vc2=v+torch.linalg.cross(w,arm)+DT*(world_vec(d[...,:3],frame)+g)
    # The origin velocity at the new pose needs the new orientation: integrate it first (it uses w2 only).
    q2=qnormalize(qmul(qexp(DT*(W2_THETA*w+(1-W2_THETA)*w2)),q));q2=qnormalize(qmul(q2,qexp(d[...,9:12])))
    _,arm2=object_frames(q2,ctx);v2=vc2-torch.linalg.cross(w2,arm2)
    p2,_=w2_pose(o,v2,w2,ctx)
    return torch.cat([p2+world_vec(d[...,6:9],frame),q2,v2,w2],-1)
def w2_delta_between(s,target,mask,ctx):
    """Exact inverse of w2_object: the 12 W2 object outputs that map s to target (normalization and checks)."""
    frame,_=yaw_frame(s,mask);o,t=s[...,274:],target[...,274:];g=torch.tensor(GRAVITY,dtype=s.dtype,device=s.device)
    q,v,w=o[...,3:7],o[...,7:10],o[...,10:13];q2,v2,w2=t[...,3:7],t[...,7:10],t[...,10:13]
    _,arm=object_frames(q,ctx);_,arm2=object_frames(q2,ctx)
    accel=(v2+torch.linalg.cross(w2,arm2)-v-torch.linalg.cross(w,arm))/DT-g
    alpha=(w2-w)/DT+object_gyro(q,w,ctx)
    qi=qnormalize(qmul(qexp(DT*(W2_THETA*w+(1-W2_THETA)*w2)),q))
    pi,_=w2_pose(o,v2,w2,ctx)
    return torch.cat([local_vec(accel,frame),local_vec(alpha,frame),local_vec(t[...,:3]-pi,frame),qlog(qmul(qconj(qi),q2))],-1)
