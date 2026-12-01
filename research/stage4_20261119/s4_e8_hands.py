"""Stage 4 E8 (plan: cross-hand, Wuji / Inspire / Shadow / Allegro on the same 20 tasks with the same hyperparameters): the
other hands built into the registered hand contract, so every registered module (state, FK, reward, world model, policy,
simulator) runs unchanged.

The contract (scripts/a1_hand_assets.hand_tree, Wuji): per side a mount body `{side}_wrist` with 3 slide + 3 hinge joints
and their position actuators (kp 3000 / 100, kv 100 / 5, +-100 N / +-15 N m); under it the hand with five serial finger
chains `{side}_finger{i}_link{1..4}`, one hinge `{side}_finger{i}_joint{j}` per link (finger 1 = thumb, 2-5 = index to
little), one position actuator per finger joint under the registered simulated actuator assumption (reflected inertia
5e-4 kg m^2, 10 Hz, damping ratio 2: kp 1.974, kv 0.126; armature 5e-4, joint damping 0), sites tip_i / mid_i (link 3
origin) / mcp_i (link 2 origin), collision geoms contype 1 / conaffinity 2 with friction .8, gravity compensation, and the
registered simulator options (timestep 2 ms, implicitfast, Newton 30 / 50, pyramidal cone); kinematics.npz for the torch
FK (a1_geometry.HandKinematics: per finger four links, each relative to the previous kept frame, joint axis and anchor,
tip point, palm point). Torque limits are each hand's own (source model or maker's specification).

Mapping (MuJoCo Menagerie models, Apache-2.0, fetched through hf-mirror to ~/assets/menagerie; Inspire from dex-urdf):
  allegro  fingers 1-4 = thumb thj0-3, index ffj0-3, middle mfj0-3, ring rfj0-3; finger 5 is a placeholder chain at the
           palm (no geoms, 1e-4 kg links, joints held at 0 by their actuators): its keypoints coincide in policy and
           reference, so it contributes nothing to errors or rewards. Torque limit 0.7 N m (Allegro Hand V4 spec).
  shadow   the palm is mounted on the 6-DoF wrist (forearm and WRJ1-2 removed); thumb THJ5, THJ4, THJ2, THJ1 (THJ3,
           +-0.21 rad, locked at 0), index / middle / ring J4-J1, little LFJ4-J1 (LFJ5, the metacarpal cup, locked at 0); the
           J1-J2 tendon couplings are replaced by the contract's independent per-joint position actuators. Torque limits
           from the source actuators (thumb / wrist-side values as given, couplings' limit for J1 and J2).
  inspire  Inspire RH56 (dex-urdf, derived from the maker's STEP): thumb yaw / pitch / intermediate / distal; fingers
           proximal / intermediate plus two locked placeholder links (tip moved under the last); the URDF mimic couplings
           kept as joint equality constraints and the coupled / placeholder joints unactuated (1e-6 N m), so the hand keeps
           its 6 actuated DoF (thumb yaw, thumb pitch, four finger proximals; URDF effort limits).
A locked body's transform is composed into the next kept link, so kinematics.npz reproduces MuJoCo's FK (checked by
check(): tips, link COMs and palm point against MuJoCo, max error printed).
Usage (pro5000-2, CPU): python s4_e8_hands.py [allegro shadow inspire]   -> data/a1_processed/assets/hands_e8/{hand}/{side}/
"""
import copy
import sys
import xml.etree.ElementTree as E
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path.home() / "superdex"
MENAGERIE = Path.home() / "assets/menagerie"
OUT = ROOT / "data/a1_processed/assets/hands_e8"
INERTIA = .0005
OMEGA = 2 * np.pi * 10
KP, KV = INERTIA * OMEGA ** 2, 2 * INERTIA * 2 * OMEGA

SPEC = {
    "allegro": dict(
        file="wonik_allegro/{side}_hand.xml", base="palm",
        fingers=[["th_base", "th_proximal", "th_medial", "th_distal"], ["ff_base", "ff_proximal", "ff_medial", "ff_distal"],
                 ["mf_base", "mf_proximal", "mf_medial", "mf_distal"], ["rf_base", "rf_proximal", "rf_medial", "rf_distal"], None],
        tips=["th_tip", "ff_tip", "mf_tip", "rf_tip", None], locked=[], torque=lambda name: .7),
    "shadow": dict(
        file="shadow_hand/{side}_hand.xml", base="{p}_palm",
        fingers=[["{p}_thbase", "{p}_thproximal", "{p}_thmiddle", "{p}_thdistal"], ["{p}_ffknuckle", "{p}_ffproximal", "{p}_ffmiddle", "{p}_ffdistal"],
                 ["{p}_mfknuckle", "{p}_mfproximal", "{p}_mfmiddle", "{p}_mfdistal"], ["{p}_rfknuckle", "{p}_rfproximal", "{p}_rfmiddle", "{p}_rfdistal"],
                 ["{p}_lfknuckle", "{p}_lfproximal", "{p}_lfmiddle", "{p}_lfdistal"]],
        tips=[None] * 5, locked=["{p}_THJ3", "{p}_LFJ5"],
        torque=lambda name: {"THJ5": 3., "THJ4": 2.}.get(name.split("_")[-1], 1.)),
    "inspire": dict(
        file=str(OUT / "inspire/{side}/source_inspire.xml"), base="hand_base_link", keep_equality=True,
        fingers=[["thumb_proximal_base", "thumb_proximal", "thumb_intermediate", "thumb_distal"]]
        + [[f"{f}_proximal", f"{f}_intermediate", f"{f}_ph3", f"{f}_ph4"] for f in ("index", "middle", "ring", "pinky")],
        tips=["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"], locked=[],
        torque=lambda name: INSPIRE_EFFORT.get(name, 1e-6)),
}
INSPIRE = Path.home() / "assets/dex-urdf/robots/hands/inspire_hand"
INSPIRE_EFFORT = {}  # actuated joints' URDF effort limits (filled by inspire_source); mimic and placeholder joints: 1e-6 N m


def inspire_source(side):
    """Inspire RH56 (dex-urdf, derived from the maker's STEP): URDF -> MJCF with collision meshes only; fingers 2-5 get two
    locked placeholder links after the intermediate link (tip moved under the last), so every finger has four links; the
    URDF mimic couplings become joint equality constraints (6 actuated DoF: thumb yaw / pitch, four finger proximals)."""
    import re
    src = (INSPIRE / f"inspire_hand_{side}.urdf").read_text()
    ext = f'<mujoco><compiler meshdir="{INSPIRE}" strippath="false" fusestatic="false" discardvisual="true" balanceinertia="true"/></mujoco>'
    out = OUT / "inspire" / side
    out.mkdir(parents=True, exist_ok=True)
    (out / "source.urdf").write_text(re.sub(r"(<robot[^>]*>)", lambda mm: mm.group(1) + ext, src, count=1))
    m = mujoco.MjModel.from_xml_path(str(out / "source.urdf"))
    mujoco.mj_saveLastXML(str(out / "source_saved.xml"), m)
    urdf = E.parse(INSPIRE / f"inspire_hand_{side}.urdf").getroot()
    mimic = {}
    for j in urdf.iter("joint"):
        mm = j.find("mimic")
        lim = j.find("limit")
        if mm is not None:
            mimic[j.get("name")] = (mm.get("joint"), float(mm.get("multiplier", 1)), float(mm.get("offset", 0)))
        elif lim is not None and j.get("type") == "revolute":
            INSPIRE_EFFORT[j.get("name")] = float(lim.get("effort", 1))
    tree = E.parse(out / "source_saved.xml")
    root = tree.getroot()
    comp = root.find("compiler")
    comp.set("meshdir", str(INSPIRE))
    bodies = {b.get("name"): b for b in root.iter("body")}
    for f in ("index", "middle", "ring", "pinky"):
        inter, tip = bodies[f"{f}_intermediate"], bodies[f"{f}_tip"]
        axis = inter.find("joint").get("axis", "0 0 1")
        half = 0.5 * np.array([float(x) for x in tip.get("pos", "0 0 0").split()])
        inter.remove(tip)
        cur = inter
        for k in (3, 4):
            b = E.SubElement(cur, "body", name=f"{f}_ph{k}", pos=" ".join(map(str, half)))
            E.SubElement(b, "inertial", pos="0 0 0", mass="1e-4", diaginertia="1e-8 1e-8 1e-8")
            E.SubElement(b, "joint", name=f"{f}_ph{k}_joint", type="hinge", axis=axis, range="-.01 .01")
            cur = b
        tip.set("pos", "0 0 0")
        cur.append(tip)
    have = {c.get("joint1") for eq in root.findall("equality") for c in eq}  # MuJoCo's URDF import already maps <mimic>
    eq = root.find("equality") if root.find("equality") is not None else E.SubElement(root, "equality")
    for j, (j2, a, b) in mimic.items():
        if j not in have:
            E.SubElement(eq, "joint", joint1=j, joint2=j2, polycoef=f"{b} {a} 0 0 0")
    tree.write(out / "source_inspire.xml")
    return out / "source_inspire.xml"


def _local(m, child, ancestor):
    """Pose of body `child` in the frame of its ancestor `ancestor` (locked joints at 0: the bodies' default poses)."""
    p, q = np.zeros(3), np.array([1., 0, 0, 0])
    b = child
    while b != ancestor:
        bp, bq = m.body_pos[b], m.body_quat[b]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, bq)
        p = bp + rot.reshape(3, 3) @ p
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, bq, q)
        q = out
        b = m.body_parentid[b]
        assert b > 0 or ancestor == 0, "ancestor not on the path"
    return p, q


def _tip_point(m, body):
    """Fingertip point in `body`'s frame: the collision geometry's farthest point along the body's distal direction
    (from the body origin toward its geometry's centre)."""
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])
        rot = rot.reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            r, h = m.geom_size[g, 0], m.geom_size[g, 1]
            v = np.array([[0, 0, h + r], [0, 0, -h - r]])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            r = m.geom_size[g, 0]
            v = np.array([[0, 0, r], [0, 0, -r], [r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0]])
        else:  # box / cylinder: corners
            s = m.geom_size[g]
            v = np.array([[x * s[0], y * s[1], z * s[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        pts.append(v @ rot.T + m.geom_pos[g])
    if not pts:  # a geometry-free tip body: its origin
        return np.zeros(3)
    pts = np.concatenate(pts)
    direction = pts.mean(0) / max(np.linalg.norm(pts.mean(0)), 1e-9)
    return pts[np.argmax(pts @ direction)]


def build(hand, side):
    spec = SPEC[hand]
    p = "rh" if side == "right" else "lh"
    fmt = lambda s: None if s is None else s.format(p=p, side=side)
    if hand == "inspire":
        inspire_source(side)
    src = MENAGERIE / spec["file"].format(side=side)
    tree = E.parse(src)
    root = tree.getroot()
    comp = root.find("compiler")
    comp.set("meshdir", str((src.parent / comp.get("meshdir", ".")).resolve()))
    for tag in ("actuator", "tendon", "sensor", "keyframe") + (() if spec.get("keep_equality") else ("equality",)):
        for el in root.findall(tag):
            root.remove(el)
    for k, g in enumerate(root.find("worldbody").iter("geom")):  # unique names, so compiled-model facts map back to the elements
        if not g.get("name"):
            g.set("name", f"__g{k}")
    body_el = {b.get("name"): b for b in root.iter("body")}
    base = body_el[fmt(spec["base"])]
    # locked joints: drop them (their bodies become rigid at the joint's zero)
    for jn in [fmt(x) for x in spec["locked"]]:
        for b in root.iter("body"):
            for j in b.findall("joint"):
                if j.get("name") == jn:
                    b.remove(j)
    # source model compiled once (after the edits above) to resolve classes and geometry
    src_xml = OUT / hand / side / "source_edit.xml"
    src_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(src_xml)
    m0 = mujoco.MjModel.from_xml_path(str(src_xml))
    # mount: the base body (palm) directly under the 6-DoF wrist, at the mount origin
    world = root.find("worldbody")
    mount = E.Element("body", name=f"{side}_wrist")
    E.SubElement(mount, "inertial", pos="0 0 .04", mass=".25", diaginertia=".001 .001 .001")
    for j, axis in enumerate(["1 0 0", "0 1 0", "0 0 1"]):
        E.SubElement(mount, "joint", name=f"{side}_wrist_p{j}", type="slide", axis=axis, range="-1 1", damping="5", armature=".01")
    for j, axis in enumerate(["1 0 0", "0 1 0", "0 0 1"]):
        E.SubElement(mount, "joint", name=f"{side}_wrist_r{j}", type="hinge", axis=axis, range="-6.28 6.28", damping=".3", armature=".01")
    base_copy = copy.deepcopy(base)
    for k in ("pos", "quat", "euler", "axisangle"):
        base_copy.attrib.pop(k, None)
    for j in base_copy.findall("joint"):  # e.g. a wrist joint on the palm (shadow WRJ1)
        base_copy.remove(j)
    mount.append(base_copy)
    for child in list(world):
        world.remove(child)
    world.append(mount)
    # rename fingers / joints, add sites; placeholder chain when the hand has fewer fingers
    names, jrename = {}, {}
    for i, chain in enumerate(spec["fingers"], 1):
        if chain is None:  # placeholder finger 5 at the palm, toward the little-finger side of the ring finger
            def base_pos(f):
                b = next(x for x in mount.iter("body") if x.get("name") in (fmt(spec["fingers"][f][0]), f"{side}_finger{f + 1}_link1"))
                return np.array([float(x) for x in b.get("pos", "0 0 0").split()])
            pos5 = 2 * base_pos(3) - base_pos(2)  # one finger spacing beyond the ring finger
            cur = mount.find("body")
            for j in range(1, 5):
                b = E.SubElement(cur, "body", name=f"{side}_finger5_link{j}", pos=" ".join(map(str, pos5 if j == 1 else [0, 0, .02])))
                E.SubElement(b, "inertial", pos="0 0 .01", mass="1e-4", diaginertia="1e-8 1e-8 1e-8")
                E.SubElement(b, "joint", name=f"{side}_finger5_joint{j}", type="hinge", axis="0 1 0", range="-.01 .01")
                cur = b
            continue
        for j, bn in enumerate(chain, 1):
            b = next(x for x in mount.iter("body") if x.get("name") == fmt(bn))
            names[fmt(bn)] = f"{side}_finger{i}_link{j}"
            b.set("name", names[fmt(bn)])
            joints = b.findall("joint")
            assert len(joints) == 1, (bn, len(joints))
            jrename[joints[0].get("name")] = f"{side}_finger{i}_joint{j}"
            joints[0].set("name", f"{side}_finger{i}_joint{j}")
    for eq in root.findall("equality"):
        for c in eq:
            for k in ("joint1", "joint2"):
                if c.get(k) in jrename:
                    c.set(k, jrename[c.get(k)])
    # the contract's joint order is finger 1 (thumb) to 5: reorder the palm's finger subtrees in the document
    palm_el = mount.find("body")
    subtrees = []
    for i in range(1, 6):
        sub = next(c for c in palm_el.findall("body") if any(x.get("name") == f"{side}_finger{i}_link1" for x in c.iter("body")))
        subtrees.append(sub)
    for sub in subtrees:
        palm_el.remove(sub)
    for sub in subtrees:
        palm_el.append(sub)
    # placeholder site positions and real sites
    for i in range(1, 6):
        for label, j in (("mid", 3), ("mcp", 2)):
            b = next(x for x in mount.iter("body") if x.get("name") == f"{side}_finger{i}_link{j}")
            E.SubElement(b, "site", name=f"{side}_{label}_{i}", pos="0 0 0", size=".001")
    # contacts excluded by the source keep working under the new names
    kept = {b.get("name") for b in mount.iter("body")}
    for c in root.findall("contact"):
        for ex in list(c):
            for k in ("body1", "body2"):
                if ex.get(k) in names:
                    ex.set(k, names[ex.get(k)])
            if any(ex.get(k) not in kept for k in ("body1", "body2") if ex.get(k)):
                c.remove(ex)
    # geoms: contract collision classes; visual geoms never collide
    k = 0
    by_name = {m0.geom(g).name: bool(m0.geom_contype[g] or m0.geom_conaffinity[g]) for g in range(m0.ngeom)}
    for b in mount.iter("body"):
        for g in b.findall("geom"):
            coll = by_name[g.get("name")]
            g.set("contype", "1" if coll else "0")
            g.set("conaffinity", "2" if coll else "0")
            if coll:
                g.set("friction", ".8 .005 .0001")
            else:
                g.set("group", "1")
            g.set("name", f"{side}_geom_{k}")
            k += 1
    for b in mount.iter("body"):
        b.set("gravcomp", "1")
    # actuators and finger joint dynamics
    act = E.SubElement(root, "actuator")
    for i in range(3):
        nm = f"{side}_wrist_p{i}"
        E.SubElement(act, "position", name=nm, joint=nm, kp="3000", kv="100", forcerange="-100 100", ctrlrange="-1 1")
    for i in range(3):
        nm = f"{side}_wrist_r{i}"
        E.SubElement(act, "position", name=nm, joint=nm, kp="100", kv="5", forcerange="-15 15", ctrlrange="-6.28 6.28")
    m_src = m0
    for i in range(1, 6):
        for j in range(1, 5):
            nm = f"{side}_finger{i}_joint{j}"
            jel = next(x for x in mount.iter("joint") if x.get("name") == nm)
            src_name = next((s for s, t in names.items() if t == f"{side}_finger{i}_link{j}"), None)
            if src_name is not None:
                jid = m_src.body_jntadr[m_src.body(src_name).id]
                lo, hi = m_src.jnt_range[jid]
                tau = spec["torque"](m_src.joint(jid).name)
            else:
                lo, hi, tau = -.01, .01, .7
            jel.set("range", f"{lo} {hi}")
            jel.set("armature", str(INERTIA))
            jel.set("damping", "0")
            for key in ("class", "frictionloss", "stiffness", "springref"):
                jel.attrib.pop(key, None)
            E.SubElement(act, "position", name=nm, joint=nm, kp=str(KP), kv=str(KV), ctrlrange=f"{lo} {hi}", forcerange=f"{-tau} {tau}")
    # simulator options: the registered ones
    for el in root.findall("option"):
        root.remove(el)
    E.SubElement(root, "option", timestep=".002", integrator="implicitfast", solver="Newton", iterations="30", ls_iterations="50", gravity="0 0 -9.81")
    out = OUT / hand / side
    tree.write(out / "hand.xml")
    m = mujoco.MjModel.from_xml_path(str(out / "hand.xml"))
    assert m.nu == 26 and m.njnt == 26, (m.nu, m.njnt)
    # tip sites (in link 4's frame) and kinematics.npz
    tips = []
    for i in range(1, 6):
        b4 = m.body(f"{side}_finger{i}_link4").id
        tb = fmt(spec["tips"][i - 1])
        if spec["fingers"][i - 1] is None:
            tp = np.array([0, 0, .02])
        elif tb is not None:  # a separate tip body: its farthest collision point, expressed in link 4
            t = m0.body(tb).id
            pt = _tip_point(m0, t)
            p_, q_ = _local(m0, t, m0.body_parentid[t])
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, q_)
            tp = p_ + rot.reshape(3, 3) @ pt
        else:
            tp = _tip_point(m, b4)
        tips.append(tp)
        el = ET_find(tree, f"{side}_finger{i}_link4")
        E.SubElement(el, "site", name=f"{side}_tip_{i}", pos=" ".join(map(str, tp)), size=".002")
    tree.write(out / "hand.xml")
    m = mujoco.MjModel.from_xml_path(str(out / "hand.xml"))
    wrist = m.body(f"{side}_wrist").id
    base_id = [b for b in range(m.nbody) if m.body_parentid[b] == wrist][0]
    body_pos, body_quat, body_ipos, axis, anchor, q0 = (np.zeros((5, 4, 3)), np.zeros((5, 4, 4)), np.zeros((5, 4, 3)), np.zeros((5, 4, 3)),
                                                         np.zeros((5, 4, 3)), np.zeros((5, 4)))
    for i in range(5):
        prev = base_id
        for j in range(4):
            b = m.body(f"{side}_finger{i + 1}_link{j + 1}").id
            body_pos[i, j], body_quat[i, j] = _local(m, b, prev)
            body_ipos[i, j] = m.body_ipos[b]
            jid = m.body_jntadr[b]
            axis[i, j], anchor[i, j], q0[i, j] = m.jnt_axis[jid], m.jnt_pos[jid], m.qpos0[m.jnt_qposadr[jid]]
            prev = b
    rp, rq = _local(m, base_id, wrist)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, rq)
    palm_point = rp + rot.reshape(3, 3) @ m.body_ipos[base_id]
    np.savez(out / "kinematics.npz", body_pos=body_pos, body_quat=body_quat, body_ipos=body_ipos, joint_axis=axis, joint_pos=anchor,
             joint_qpos0=q0, tip_pos=np.array(tips), palm_point=palm_point, root_pos=rp, root_quat=rq)
    return m


def ET_find(tree, name):
    return next(b for b in tree.getroot().iter("body") if b.get("name") == name)


def check(hand, side, n=64, seed=0):
    """Torch FK (registered HandKinematics) vs MuJoCo at random finger configurations: tips, link COMs, palm point."""
    import torch
    sys.path[:0] = [str(ROOT / "collection_v4_r2_runtime_20261101")]
    from a1_geometry import HandKinematics
    out = OUT / hand / side
    m = mujoco.MjModel.from_xml_path(str(out / "hand.xml"))
    d = mujoco.MjData(m)
    k = HandKinematics(dict(np.load(out / "kinematics.npz")))
    rng = np.random.default_rng(seed)
    err = 0.
    wrist = m.body(f"{side}_wrist").id
    for _ in range(n):
        q = rng.uniform(m.jnt_range[6:, 0], m.jnt_range[6:, 1])
        d.qpos[:] = 0
        d.qpos[6:] = q
        mujoco.mj_kinematics(m, d)
        ref = [d.site_xpos[m.site(f"{side}_tip_{i}").id] for i in range(1, 6)]
        ref += [d.xipos[m.body(f"{side}_finger{i}_link{j}").id] for j in range(1, 4) for i in range(1, 6)]
        got = k(torch.tensor(q, dtype=torch.float32)[None])[0].numpy()  # tips 5, links (j-major: 3 x 5), palm
        # registered order: tips, then links per j (finger-batched), then palm
        err = max(err, float(np.abs(got[:20] - (np.array(ref) - d.xpos[wrist])).max()))
    return err


if __name__ == "__main__":
    for hand in sys.argv[1:] or ["allegro", "shadow", "inspire"]:
        for side in ("right", "left"):
            m = build(hand, side)
            print(hand, side, "nq", m.nq, "nu", m.nu, "ngeom", m.ngeom, "FK max error m", round(check(hand, side), 7), flush=True)
