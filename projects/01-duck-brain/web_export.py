"""web_export.py: the Duck Lab's assets, read from the pinned vendor sources and the Python ports.

uv run --no-sync python web_export.py [--duck open|micro|all] [--fixtures]
uv run --no-sync python web_export.py --check     recompile every exported scene, verify sha256s

Writes, for each duck, under web/public/assets/<duck>/ (gitignored; later served from object
storage):
  scene/      the scene XMLs and every file they reference (includes, STL meshes), at their
              relative paths, so <include> and meshdir resolve in MuJoCo's virtual FS. Only
              referenced files are copied, and each scene is compiled from the copy and
              compared with the vendor compile.
  meta.json   everything the web UI shows: joints, bodies, sensors, observation layout, command,
              stack stages, vendor file:line refs, attribution, and a `numbers` block. Every
              value is read from the compiled model, the ports in ducks/, the ONNX files or the
              vendor sources, never typed here.
  policies/   <name>.bin (little-endian float32) + <name>.json (the layout of that blob).
              Weights are stored (in, out) row-major for every duck.
and web/assets.json (committed): per duck, every file's path, size and sha256, plus a version
hash over all of them. --fixtures also writes web/public/assets/fixtures/ (not in the
manifest): MLP parity cases (onnxruntime outputs on traced observations) and, for Open Duck,
a 3 s DuckSim walk with obs / action / ctrl / qpos / contacts at every control step.
"""

import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
from ducks import get_duck
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
DUCKS = ("open", "micro")
N_FIXTURE_OBS = 24
ROLLOUT_S = 3.0  # Open Duck fixture walk: stand 1 s, then 0.15 m/s (README protocol)
ROLLOUT_STAND_S = 1.0
ROLLOUT_VX = 0.15
MICRO_FIXTURE_VX = 0.3  # the Microduck walk speed (viz.MICRO_VX)


# --- files -------------------------------------------------------------------------------------
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


WRITTEN: set[Path] = set()  # files this run wrote (or found identical)


def put_file(path: Path, data: bytes) -> None:
    """Write `data` unless the file already holds exactly it. In-place updates, never a delete
    and re-create: a running Vite dev server serves public/ from a watched file list."""
    path = path.resolve()
    WRITTEN.add(path)
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def prune(folder: Path) -> None:
    """Delete files under `folder` this run did not write, then empty folders."""
    for p in sorted(folder.rglob("*"), reverse=True):
        if p.is_file() and p.resolve() not in WRITTEN:
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()


def write_json(path: Path, obj) -> bytes:
    data = (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    put_file(path, data)
    return data


def _include_tree(xml: Path, root: Path, seen: list[Path]) -> list[ET.Element]:
    """Every element of `xml` and of the files it <include>s (MJCF paths: relative to the
    directory of the top-level model file)."""
    xml = xml.resolve()
    if xml in seen:
        return []
    seen.append(xml)
    elems = list(ET.parse(xml).getroot().iter())  # ElementTree drops <!-- commented --> blocks
    out = []
    for e in elems:
        out.append(e)
        if e.tag == "include":
            out += _include_tree(root / e.attrib["file"], root, seen)
    return out


TEXTURE_FILES = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")


def referenced(scene: Path) -> list[Path]:
    """The scene file, its includes and every asset file they name, resolved as MuJoCo does
    (compiler meshdir / texturedir / assetdir, last one wins)."""
    root = scene.parent
    seen: list[Path] = []
    elems = _include_tree(scene, root, seen)
    meshdir = texdir = ""
    for e in elems:
        if e.tag == "compiler":
            if "assetdir" in e.attrib:
                meshdir = texdir = e.attrib["assetdir"]
            meshdir = e.attrib.get("meshdir", meshdir)
            texdir = e.attrib.get("texturedir", texdir)
    files = list(seen)
    for e in elems:
        if e.tag in ("mesh", "hfield", "skin") and "file" in e.attrib:
            files.append(root / meshdir / e.attrib["file"])
        elif e.tag == "texture":
            files += [root / texdir / e.attrib[k] for k in TEXTURE_FILES if k in e.attrib]
        elif "file" in e.attrib and e.tag != "include":
            raise RuntimeError(f"{scene.name}: <{e.tag} file=...> is not handled by the exporter")
    out = []
    for f in files:
        f = f.resolve()
        if not f.is_relative_to(root.resolve()):
            raise RuntimeError(f"{scene.name}: {f} lies outside the scene folder")
        if not f.exists():
            raise FileNotFoundError(f"{scene.name} references {f}, which does not exist")
        if f not in out:
            out.append(f)
    return out


def same_model(a: mujoco.MjModel, b: mujoco.MjModel) -> None:
    """The exported copy compiles to the vendor model: sizes, masses, inertias and meshes."""
    for k in ("nq", "nv", "nu", "nbody", "ngeom", "nmesh", "nsensor", "nsite", "nkey"):
        assert getattr(a, k) == getattr(b, k), k
    for k in ("body_mass", "body_inertia", "mesh_vert", "mesh_face", "geom_size", "key_qpos"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k


# --- policies --------------------------------------------------------------------------------
def policy_layers(duck: str, path: Path) -> dict:
    """An ONNX policy as normalization + dense layers, weights (in, out), via the numpy ports
    (how_it_works.Policy for Open Duck, micro_story.Policy for the Microduck)."""
    if duck == "open":
        import how_it_works as hw

        p = hw.Policy(path)
        W = list(p.W)  # stored (in, out)
        norm = {"op": "mul", "mean": p.mean, "scale": p.inv_std}  # (x - mean) * scale
        act = ["silu", "silu", "silu", "none"]
        alpha = [None] * 4
        output = {"kind": "tanh_first", "n": int(p.n_act)}
    else:
        import micro_story as ms

        p = ms.Policy(path)
        W = [w.T for w in p.W]  # Gemm transB=1 stores (out, in): transpose to (in, out)
        norm = {"op": "div", "mean": p.mean, "scale": p.div}  # (x - mean) / scale
        act = ["elu", "elu", "elu", "none"]
        alpha = [float(a) for a in p.elu] + [None]
        output = {"kind": "raw", "n": int(W[-1].shape[1])}
    return {
        "W": W,
        "b": list(p.b),
        "norm": norm,
        "act": act,
        "alpha": alpha,
        "output": output,
        "params": int(sum(p.layer_params)),
        "forward": p.forward,
    }


def export_policy(duck: str, name: str, path: Path, out: Path) -> dict:
    L = policy_layers(duck, path)
    chunks: list[np.ndarray] = []
    offset = 0

    def put(a: np.ndarray) -> dict:
        nonlocal offset
        a = np.ascontiguousarray(a, dtype="<f4")
        chunks.append(a.ravel())
        ref = {"offset": offset, "length": int(a.size)}
        offset += a.size
        return ref

    norm = {"op": L["norm"]["op"], "mean": put(L["norm"]["mean"]), "scale": put(L["norm"]["scale"])}
    layers = []
    for W, b, act, alpha in zip(L["W"], L["b"], L["act"], L["alpha"], strict=True):
        n_in, n_out = W.shape
        layer = {
            "in": int(n_in),
            "out": int(n_out),
            "activation": act,
            "weight": {**put(W), "shape": [int(n_in), int(n_out)]},
            "bias": put(b),
        }
        if alpha is not None:
            layer["alpha"] = alpha
        layers.append(layer)
    blob = np.concatenate(chunks).astype("<f4").tobytes()
    onnx_bytes = path.read_bytes()
    header = {
        "name": name,
        "source": path.name,
        "source_sha256": sha256(onnx_bytes),
        "dtype": "float32",
        "endian": "little",
        "layout": "weights (in, out) row-major; offsets and lengths in float32 elements",
        "input": layers[0]["in"],
        "output": L["output"],
        "normalize": norm,
        "layers": layers,
        "params": L["params"],  # weights + biases (the README's count)
        "bin": f"{name}.bin",
        "bin_bytes": len(blob),
        "bin_sha256": sha256(blob),
    }
    put_file(out / "policies" / f"{name}.bin", blob)
    write_json(out / "policies" / f"{name}.json", header)
    return header


def load_blob(json_path: Path) -> dict:
    """Read an exported policy back (used by --check and the tests)."""
    h = json.loads(json_path.read_text())
    blob = np.frombuffer((json_path.parent / h["bin"]).read_bytes(), dtype="<f4")

    def get(ref, shape=None):
        a = blob[ref["offset"] : ref["offset"] + ref["length"]]
        return a.reshape(shape) if shape else a

    h["mean"] = get(h["normalize"]["mean"])
    h["scale"] = get(h["normalize"]["scale"])
    for layer in h["layers"]:
        layer["W"] = get(layer["weight"], layer["weight"]["shape"])
        layer["b"] = get(layer["bias"])
    return h


def blob_forward(h: dict, obs: np.ndarray) -> np.ndarray:
    """numpy forward pass from an exported blob: the reference for the TS port."""
    x = np.atleast_2d(obs).astype(np.float32)
    x = (
        (x - h["mean"]) * h["scale"]
        if h["normalize"]["op"] == "mul"
        else (x - h["mean"]) / h["scale"]
    )
    for layer in h["layers"]:
        z = x @ layer["W"] + layer["b"]
        a = layer["activation"]
        if a == "silu":
            z = z * (np.float32(0.5) * (np.float32(1) + np.tanh(z / np.float32(2))))
        elif a == "elu":
            z = np.where(z > 0, z, np.float32(layer["alpha"]) * np.expm1(np.minimum(z, 0)))
        x = z
    o = h["output"]
    return np.tanh(x[:, : o["n"]]) if o["kind"] == "tanh_first" else x


def ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def ort_run(sess: ort.InferenceSession, obs: np.ndarray) -> np.ndarray:
    name = sess.get_inputs()[0].name
    return np.stack([sess.run(None, {name: o[None].astype(np.float32)})[0][0] for o in obs])


# --- model facts -------------------------------------------------------------------------------
def humanize(name: str) -> str:
    s = re.sub(r"_(assembly|base)(_\d+)?$", "", name).replace("_", " ").strip()
    return s[:1].upper() + s[1:]


def group_of(joint: str | None) -> str:
    """Parts list group, from the name of the joint that moves the part."""
    if joint is None:
        return "Trunk"
    if joint.startswith("left_"):
        return "Left leg"
    if joint.startswith("right_"):
        return "Right leg"
    if joint.startswith(("neck_", "head_")):
        return "Head & neck"
    raise ValueError(f"no parts group for joint {joint!r}")


def sensor_type(t: int) -> str:
    return mujoco.mjtSensor(t).name.removeprefix("mjSENS_").lower()


def obj_name(m: mujoco.MjModel, objtype: int, objid: int) -> str | None:
    return mujoco.mj_id2name(m, objtype, objid) if objid >= 0 else None


def model_facts(m: mujoco.MjModel, joints: tuple[str, ...]) -> dict:
    """Bodies, joints, actuators and sensors as compiled."""
    visual = sorted(
        {
            int(m.geom_group[g])
            for g in range(m.ngeom)
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
        }
    )
    body_joint: dict[int, str] = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            b = int(m.jnt_bodyid[j])
            assert b not in body_joint, f"body {m.body(b).name} has two hinges"
            body_joint[b] = m.joint(j).name
    free_bodies = {
        int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    }
    bodies = []
    for b in range(1, m.nbody):
        nvis = int(
            sum(1 for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_group[g] in visual)
        )
        jn = body_joint.get(b)
        bodies.append(
            {
                "id": b,
                "name": m.body(b).name,
                "parent": int(m.body_parentid[b]),
                "root": int(m.body_rootid[b]),
                "joint": jn,
                "free": b in free_bodies,
                "label": humanize(jn) if jn else humanize(m.body(b).name),
                # a selectable part: a body with visual geoms (the trunk: the one without a hinge)
                "group": (group_of(jn) if jn else "Trunk") if nvis else None,
                "mass": float(m.body_mass[b]),
                "visual_geoms": nvis,
            }
        )
    out_j = []
    for name in joints:
        j = m.joint(name)
        a = m.actuator(name)
        assert m.actuator_trnid[a.id, 0] == j.id, f"actuator {name} drives another joint"
        dof = int(j.dofadr[0])
        out_j.append(
            {
                "name": name,
                "type": mujoco.mjtJoint(int(m.jnt_type[j.id])).name.removeprefix("mjJNT_").lower(),
                "id": int(j.id),
                "qposadr": int(j.qposadr[0]),
                "dofadr": dof,
                "actuator": int(a.id),
                "body": m.body(int(m.jnt_bodyid[j.id])).name,
                "body_id": int(m.jnt_bodyid[j.id]),
                "range": [float(x) for x in m.jnt_range[j.id]],
                "limited": bool(m.jnt_limited[j.id]),
                "axis": [float(x) for x in m.jnt_axis[j.id]],
                "pos": [float(x) for x in m.jnt_pos[j.id]],
                "sim_actuator": {
                    "kp": float(m.actuator_gainprm[a.id, 0]),
                    "bias": [float(x) for x in m.actuator_biasprm[a.id, :3]],
                    "forcerange": [float(x) for x in m.actuator_forcerange[a.id]],
                    "forcelimited": bool(m.actuator_forcelimited[a.id]),
                    "ctrlrange": [float(x) for x in m.actuator_ctrlrange[a.id]],
                    "damping": float(m.dof_damping[dof]),
                    "armature": float(m.dof_armature[dof]),
                    "frictionloss": float(m.dof_frictionloss[dof]),
                },
            }
        )
    sensors = []
    for i in range(m.nsensor):
        ot = int(m.sensor_objtype[i])
        sensors.append(
            {
                "name": m.sensor(i).name,
                "type": sensor_type(int(m.sensor_type[i])),
                "objtype": mujoco.mjtObj(ot).name.removeprefix("mjOBJ_").lower(),
                "objname": obj_name(m, ot, int(m.sensor_objid[i])),
                "adr": int(m.sensor_adr[i]),
                "dim": int(m.sensor_dim[i]),
            }
        )
    sites = [
        {
            "name": m.site(s).name,
            "body": m.body(int(m.site_bodyid[s])).name,
            "body_id": int(m.site_bodyid[s]),
            "pos": [float(x) for x in m.site_pos[s]],
            "quat": [float(x) for x in m.site_quat[s]],
        }
        for s in range(m.nsite)
    ]
    return {
        "visual_groups": visual,
        "bodies": bodies,
        "joints": out_j,
        "sensors": sensors,
        "sites": sites,
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "total_mass": float(m.body_mass.sum()),
    }


def geom_facts(m: mujoco.MjModel, names: tuple[str, ...]) -> list[dict]:
    out = []
    for n in names:
        g = m.geom(n)
        b = int(m.geom_bodyid[g.id])
        out.append(
            {
                "geom": n,
                "body": m.body(b).name,
                "body_id": b,
                "pos": [float(x) for x in m.geom_pos[g.id]],
                "size": [float(x) for x in m.geom_size[g.id]],
                "side": "left" if n.startswith("left") else "right",
            }
        )
    return out


def file_refs(facts: dict) -> dict[str, str]:
    """The vendor_facts entries that are "file:line" references."""
    return {
        k: v for k, v in facts.items() if isinstance(v, str) and re.fullmatch(r"[\w.-]+:\d+", v)
    }


def stack_stages(duck) -> list[dict]:
    sm = duck.stack_map
    return [
        {
            "name": s.name,
            "sim": s.sim,
            "sim_ref": s.sim_ref,
            "real": s.real,
            "real_ref": s.real_ref,
            "differs": s.differs,
        }
        for s in sm.stages
    ]


def observation(duck, sources: dict[str, str], scales: dict[str, float]) -> list[dict]:
    out, i = [], 0
    for name, n in duck.obs_slices:
        out.append(
            {
                "name": name,
                "start": i,
                "len": n,
                "scale": scales.get(name, 1.0),
                "source": sources[name],
            }
        )
        i += n
    return out


# --- Open Duck ---------------------------------------------------------------------------------
def open_meta(m: mujoco.MjModel) -> tuple[dict, dict]:
    import how_it_works as hw
    from ducks import open_duck as od
    from fetch_vendor import DUCK_V2, PLAYGROUND, RUNTIME

    duck = get_duck("open")
    f = hw.vendor_facts()
    rt = RUNTIME / "mini_bdx_runtime" / "mini_bdx_runtime"
    robot_xml = DUCK_V2 / "xmls" / "open_duck_mini_v2.xml"
    hwi = rt / "rustypot_position_hwi.py"
    joy = PLAYGROUND / "playground" / "open_duck_mini_v2" / "joystick.py"
    mf = model_facts(m, duck.joints)
    home = m.keyframe("home")
    head = [j for j in duck.joints if j.startswith(("neck_", "head_"))]
    for jt, hval in zip(mf["joints"], home.ctrl, strict=True):
        n = jt["name"]
        jt["home"] = float(hval)
        _, xml_ref = hw._grep(robot_xml, rf'<joint name="{n}"')
        _, act_ref = hw._grep(robot_xml, rf'<position class="\w+" name="{n}"')
        _, id_ref = hw._grep(hwi, rf'^\s+"{n}": \d+,')
        jt["servo"] = {
            "model": f["servo"],
            "bus_id": f["ids"][n],
            "firmware_kp": f["kp_head"] if n in head else f["kp"],
            "firmware_kd": f["kd"],
        }
        jt["refs"] = {
            "joint": xml_ref,
            "actuator": act_ref,
            "bus_id": id_ref,
            "firmware_kp": f["kp_ref"],
        }
    imu_m, imu_ref = hw._grep(rt / "raw_imu.py", r"adafruit_bno055\.(BNO\d+)_I2C\(i2c\)")
    site = next(s for s in mf["sites"] if s["name"] == "imu")
    used = {"gyro", "accelerometer"}
    _, sim_imu_ref = hw._grep(robot_xml, r'<gyro site="imu"')  # the copy the scene includes
    imu = {
        **site,
        "site": "imu",
        "sensors": [s["name"] for s in mf["sensors"] if s["name"] in used],
        "real": imu_m[1],
        "real_ref": imu_ref,
        "sim_ref": sim_imu_ref,
        "label": "IMU · gyro + accelerometer",
    }
    feet = geom_facts(m, hw.SOLES)
    for ft, pin in zip(feet, f["pins"], strict=True):
        ft["switch_pin"] = pin
        ft["contact_body"] = ft["body"]  # obs contact = any contact of this body with the floor
    cfg = od.Config()
    sources = {
        k: v.format(off=cfg.accel_offset, vs=od.DOF_VEL_SCALE) for k, v in hw.SOURCES.items()
    }
    scales = {"dof_vel": od.DOF_VEL_SCALE}
    text = joy.read_text()
    ranges, range_refs = [], []
    keys = [
        "lin_vel_x",
        "lin_vel_y",
        "ang_vel_yaw",
        "neck_pitch_range",
        "head_pitch_range",
        "head_yaw_range",
        "head_roll_range",
    ]
    for k in keys:
        mm, ref = hw._grep(joy, rf"^\s+{k}=\[([-\d.]+), ([-\d.]+)\],")
        ranges.append([float(mm[1]), float(mm[2])])
        range_refs.append(ref)
    assert "head_range_factor" in text
    command = [
        {"name": n, "unit": u, "range": r, "ref": ref}
        for n, u, r, ref in zip(hw.CMD_NAMES, hw.CMD_UNITS, ranges, range_refs, strict=True)
    ]
    nb = od._nb_steps_in_period()
    decimation = cfg.decimation
    meta = {
        "control": {
            "loop": "mj_step, counter += 1, control when counter % decimation == 0",
            "init": "one mj_step from the XML default pose, then qpos = key 'home' qpos and "
            "ctrl = key 'home' ctrl (qvel kept)",
            "phase_period_steps": nb,
            "phase_order": cfg.phase_order,
            "accel_offset_x": cfg.accel_offset,
            "dof_vel_scale": od.DOF_VEL_SCALE,
            "max_motor_velocity": od.MAX_MOTOR_VELOCITY,
            "max_ctrl_step": od.MAX_MOTOR_VELOCITY * od.SIM_DT * decimation,
            "contact_bodies": ["foot_assembly", "foot_assembly_2"],
            "floor_body": "floor",
            "upvector_sensor": "upvector",
        },
        "imu": imu,
        "feet": feet,
        "feet_label": "foot switch",
        "feet_sensed": "foot switches",  # the policy reads them (obs slice "contacts")
        "feet_real_ref": f["feet_ref"],
        "observation": observation(duck, sources, scales),
        "command": command,
        "refs": file_refs(f),
        "attribution": "Open Duck Mini v2 · apirrone/Open_Duck_Mini (meshes, policy) and "
        "Open_Duck_Playground (MJCF), cloned at the pinned commits",
        "licence": "the upstream repos' own licences apply",
    }
    numbers = {"phase_period_steps": nb, "servo_baud": f["baud"], "encoder_round": f["round"]}
    return {**mf, **meta}, numbers


# --- Microduck ---------------------------------------------------------------------------------
def micro_meta(m: mujoco.MjModel) -> tuple[dict, dict]:
    import micro_story as ms
    import skills
    import viz
    from ducks import microduck as md
    from fetch_vendor import MICRO_HW, MICRO_POLICIES

    duck = get_duck("micro")
    f = ms.vendor_facts()
    sk = skills.vendor_facts()
    robot_xml = md.XML_DIR / "robot_groundcontact.xml"
    mf = model_facts(m, duck.joints)
    servo = duck.actuator.split(" servos")[0]
    for jt, hval in zip(mf["joints"], md.HOME, strict=True):
        n = jt["name"]
        jt["home"] = float(hval)  # infer_policy.py DEFAULT_POSE (float32), ducks/microduck.py
        _, xml_ref = ms._grep(robot_xml, rf'<joint[^>]* name="{n}"')
        _, act_ref = ms._grep(robot_xml, rf'<position class="\w+" name="{n}"')
        jt["servo"] = {"model": servo, "bus_id": f["ids"][n], "firmware_kp": md.BAM_KP_FW}
        jt["refs"] = {
            "joint": xml_ref,
            "actuator": act_ref,
            "bus_id": f["ids_ref"],
            "firmware_kp": f["kp_fw_ref"],
        }
    site = next(s for s in mf["sites"] if s["name"] == "imu")
    _, sim_imu_ref = ms._grep(robot_xml, r'<gyro name="imu_ang_vel"')  # the copy the scene includes
    imu = {
        **site,
        "site": "imu",
        "sensors": [s["name"] for s in mf["sensors"] if s["name"] == "imu_ang_vel"],
        "real": f["imu_chip"],
        "real_ref": f["imu_ref"],
        "sim_ref": sim_imu_ref,
        "label": "IMU · gyro + gravity direction",
        "bus_id": f["imu_id"],
    }
    feet = geom_facts(m, md.FOOT_GEOMS)
    scales: dict[str, float] = {}
    command = [{"name": n, "unit": u, "range": None} for n, u in ms.CMD]
    man = json.loads((MICRO_POLICIES / "manifest.json").read_text())
    meta = {
        "control": {
            "loop": "control step, then decimation x (BAM update, mj_step)",
            "init": f"freejoint z {md.TRUNK_Z0}, joints at HOME, bam.reset, mj_forward",
            "sim_actuator_note": "sim_actuator values are the raw MJCF as compiled; the Python "
            "port replaces them with BAM's XL330 model (ducks/microduck.py bam_convert)",
            "trunk_z0": md.TRUNK_Z0,
            "bam": {
                "motor": md.BAM_MOTOR,
                "model": md.BAM_MODEL,
                "kp_fw": md.BAM_KP_FW,
                "vin": md.NOMINAL_V,
            },
            "scenes": {k: f"scene/{v}" for k, v in md.SCENES.items()}
            | {"backlash": "scene/scene_backlash.xml"},
        },
        "imu": imu,
        "feet": feet,
        "feet_label": "foot (simulated contact, not sensed)",
        "feet_sensed": None,  # no foot switches: the policy never sees contact
        "observation": observation(duck, ms.SOURCES, scales),
        "command": command,
        "refs": file_refs(f),
        "skills": {"manifest": man, "facts": {k: v for k, v in sk.items() if k != "manifest"}},
        "attribution": viz.ATTRIBUTION,
        "licence": "meshes CC BY-NC-SA 4.0 (Pollen Robotics); policies and code Apache-2.0",
        "hw_root": MICRO_HW.name,
    }
    numbers = {
        "servo_baud": f["baud"],
        "imu_bus_id": f["imu_id"],
        "backlash_deg": f["backlash_deg"],
    }
    return {**mf, **meta}, numbers


# --- per duck ----------------------------------------------------------------------------------
def scenes_of(name: str) -> tuple[Path, list[str], str]:
    """(scene folder, scene files to export, entry)."""
    if name == "open":
        from fetch_vendor import SCENE_XML

        return SCENE_XML.parent, [SCENE_XML.name], SCENE_XML.name
    from ducks import microduck as md

    files = [md.SCENES["default"], md.SCENES["ball"], md.SCENES["rollers"], "scene_backlash.xml"]
    return md.XML_DIR, files, md.SCENES["default"]


def policies_of(name: str) -> dict[str, Path]:
    """Policy name (file stem) -> ONNX path: Duck.policies, .onnx only, deduplicated."""
    out: dict[str, Path] = {}
    for p in get_duck(name).policies.values():
        if p.suffix == ".onnx" and p.stem not in out:
            out[p.stem] = p
    return dict(sorted(out.items()))


def export_duck(name: str, assets: Path) -> dict:
    duck = get_duck(name)
    duck.fetch(verbose=False)
    out = assets / name
    src_dir, scene_files, entry = scenes_of(name)
    files: list[Path] = []
    for s in scene_files:
        for f in referenced(src_dir / s):
            if f not in files:
                files.append(f)
    for f in files:
        put_file(out / "scene" / f.relative_to(src_dir.resolve()), f.read_bytes())
    for s in scene_files:  # the copy compiles, to the same model as the vendor folder
        same_model(
            mujoco.MjModel.from_xml_path(str(out / "scene" / s)),
            mujoco.MjModel.from_xml_path(str(src_dir / s)),
        )
    model = mujoco.MjModel.from_xml_path(str(out / "scene" / entry))

    meta, numbers = (open_meta if name == "open" else micro_meta)(model)
    pols = policies_of(name)
    headers = {n: export_policy(name, n, p, out) for n, p in pols.items()}
    walk = get_duck(name).policy.stem
    decimation = round(1 / (duck.control_hz * duck.sim_dt))
    home_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    meta = {
        "duck": name,
        "label": duck.title,
        "entry": f"scene/{entry}",
        "control_hz": duck.control_hz,
        "sim_dt": duck.sim_dt,
        "decimation": decimation,
        "action_scale": duck.action_scale,
        "sensors_text": list(duck.sensors),
        "actuator_text": duck.actuator,
        # Open Duck: keyframe 'home'; the Microduck's scene has none (its port sets HOME itself)
        "home_qpos": [float(x) for x in model.key_qpos[home_key]] if home_key >= 0 else None,
        "keyframes": [model.key(k).name for k in range(model.nkey)],
        "policies": [
            {
                "name": n,
                "file": p.name,
                "walk": n == walk,
                "input": headers[n]["input"],
                "output": headers[n]["output"],
                "params": headers[n]["params"],
            }
            for n, p in pols.items()
        ],
        "stack": stack_stages(duck),
        "pins": {k: v[1] for k, v in duck.pins.items()},
        **meta,
    }
    meta["numbers"] = {
        "obs_dim": duck.obs_dim,
        "n_joints": len(duck.joints),
        "n_actuators": int(model.nu),
        "n_feet": len(meta["feet"]),
        "total_mass_kg": meta["total_mass"],
        "walk_policy_params": headers[walk]["params"],
        "walk_policy_widths": [headers[walk]["input"]]
        + [la["out"] for la in headers[walk]["layers"]],
        "n_policies": len(pols),
        "decimation": decimation,
        **numbers,
    }
    write_json(out / "meta.json", meta)
    prune(out)  # files an earlier export wrote that this one did not

    def entry_of(p: Path) -> dict:
        b = p.read_bytes()
        return {"path": p.relative_to(out).as_posix(), "bytes": len(b), "sha256": sha256(b)}

    scene_entries = sorted(
        (entry_of(p) for p in (out / "scene").rglob("*") if p.is_file()), key=lambda e: e["path"]
    )
    return {
        "label": duck.title,
        "entry": f"scene/{entry}",
        "scenes": [f"scene/{s}" for s in scene_files],
        "files": scene_entries,
        "meta": entry_of(out / "meta.json"),
        "policies": [
            {
                "name": n,
                "header": entry_of(out / "policies" / f"{n}.json"),
                "blob": entry_of(out / "policies" / f"{n}.bin"),
            }
            for n in pols
        ],
    }


def all_entries(ducks: dict) -> list[dict]:
    out = []
    for d in ducks.values():
        out += (
            d["files"] + [d["meta"]] + [x for p in d["policies"] for x in (p["header"], p["blob"])]
        )
    return out


def write_manifest(path: Path, ducks: dict) -> dict:
    lines = []
    for name in sorted(ducks):
        for e in all_entries({name: ducks[name]}):
            lines.append(f"{name}/{e['path']} {e['sha256']}")
    version = sha256("\n".join(sorted(lines)).encode())
    manifest = {"version": version, "ducks": dict(sorted(ducks.items()))}
    write_json(path, manifest)
    return manifest


# --- fixtures ----------------------------------------------------------------------------------
def pick(n_total: int, n: int) -> np.ndarray:
    return np.unique(np.linspace(0, n_total - 1, n).round().astype(int))


def floats(a) -> list:
    return np.asarray(a, dtype=np.float64).tolist()


def mlp_fixture(name: str, obs: np.ndarray, assets: Path, source: str) -> dict:
    """onnxruntime outputs of every exported policy on traced observations, and the walk
    policy's per-layer activations from the numpy port."""
    pols = policies_of(name)
    walk = get_duck(name).policy.stem
    out = {"duck": name, "source": source, "walk": walk, "obs": floats(obs), "policies": {}}
    for n, p in pols.items():
        ref = ort_run(ort_session(p), obs)
        entry = {"ort": floats(ref)}
        h = load_blob(assets / name / "policies" / f"{n}.json")
        entry["numpy_blob_max_abs_diff"] = float(np.abs(blob_forward(h, obs) - ref).max())
        if n == walk:
            fw = policy_layers(name, p)["forward"](obs)
            entry["layers"] = {k: floats(fw[k]) for k in ("norm", "h1", "h2", "h3", "out")}
        out["policies"][n] = entry
    return out


def open_fixtures(assets: Path) -> dict[str, Path]:
    from ducks import open_duck as od

    def command(t: float) -> np.ndarray:
        c = np.zeros(7)
        if t >= ROLLOUT_STAND_S:
            c[0] = ROLLOUT_VX
        return c

    sim = od.DuckSim(od.Config(command=command))  # seed None: the vendor-identical start
    init = {
        "qpos": floats(sim.data.qpos),
        "qvel": floats(sim.data.qvel),
        "ctrl": floats(sim.data.ctrl),
        "time": float(sim.data.time),
    }
    recs = sim.run(ROLLOUT_S, stop_on_fall=False)
    steps = [
        {
            "k": r["k"],
            "t": r["t"],
            "phase_i": r["phase_i"],
            "command": floats(r["command"]),
            "obs": floats(r["obs"]),
            "action": floats(r["action"]),
            "ctrl": floats(r["ctrl"]),
            "qpos": floats(r["qpos"]),
            "qvel": floats(r["qvel"]),
            "contacts": floats(r["contacts"]),
        }
        for r in recs
    ]
    d = assets / "fixtures" / "open"
    rollout = {
        "duck": "open",
        "protocol": f"DuckSim default Config (seed None), command 0 for {ROLLOUT_STAND_S} s "
        f"then vx {ROLLOUT_VX} m/s, {ROLLOUT_S} s; each step is the state the control step "
        "sensed and what it did",
        "sim_dt": od.SIM_DT,
        "decimation": sim.decimation,
        "init": init,
        "steps": steps,
    }
    obs = np.array([r["obs"] for r in recs])
    mlp = mlp_fixture(
        "open",
        obs[pick(len(obs), N_FIXTURE_OBS)],
        assets,
        "DuckSim walk (fixtures/open/rollout.json)",
    )
    write_json(d / "rollout.json", rollout)
    write_json(d / "mlp.json", mlp)
    return {"rollout": d / "rollout.json", "mlp": d / "mlp.json"}


def micro_fixtures(assets: Path) -> dict[str, Path]:
    from ducks import microduck as md

    sim = md.MicroduckSim(md.Config(command=md.const_command(MICRO_FIXTURE_VX)))
    recs = sim.run(ROLLOUT_S, stop_on_fall=False)
    obs = np.array([r["obs"] for r in recs], dtype=np.float32)
    mlp = mlp_fixture(
        "micro",
        obs[pick(len(obs), N_FIXTURE_OBS)],
        assets,
        f"MicroduckSim reference walk at {MICRO_FIXTURE_VX} m/s",
    )
    d = assets / "fixtures" / "micro"
    write_json(d / "mlp.json", mlp)
    return {"mlp": d / "mlp.json"}


# --- check -------------------------------------------------------------------------------------
def check(web: Path) -> None:
    manifest = json.loads((web / "assets.json").read_text())
    assets = web / "public" / "assets"
    lines = []
    for name, d in manifest["ducks"].items():
        for e in all_entries({name: d}):
            p = assets / name / e["path"]
            b = p.read_bytes()
            assert len(b) == e["bytes"] and sha256(b) == e["sha256"], f"{p}: size/sha256 mismatch"
            lines.append(f"{name}/{e['path']} {e['sha256']}")
        src_dir, _, _ = scenes_of(name)
        for s in d["scenes"]:
            exported = mujoco.MjModel.from_xml_path(str(assets / name / s))
            if src_dir.exists():
                same_model(exported, mujoco.MjModel.from_xml_path(str(src_dir / Path(s).name)))
        for p in d["policies"]:
            h = load_blob(assets / name / p["header"]["path"])
            onnx_path = policies_of(name)[p["name"]]
            g = onnx.load(str(onnx_path)).graph
            n_init = sum(numpy_helper.to_array(t).size for t in g.initializer)
            n_blob = (
                sum(la["W"].size + la["b"].size for la in h["layers"])
                + h["mean"].size
                + h["scale"].size
            )
            assert n_blob == n_init, f"{p['name']}: blob {n_blob} floats != ONNX {n_init}"
        total = sum(e["bytes"] for e in all_entries({name: d}))
        print(f"  {name:6s} {len(all_entries({name: d})):3d} files  {total / 1e6:7.2f} MB  ok")
    version = sha256("\n".join(sorted(lines)).encode())
    assert version == manifest["version"], "manifest version != sha256 over its files"
    print(f"assets.json version {version[:12]} ok")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--duck", choices=(*DUCKS, "all"), default="all")
    p.add_argument("--fixtures", action="store_true", help="also write parity fixtures")
    p.add_argument("--check", action="store_true", help="verify the exported assets and exit")
    p.add_argument(
        "--web",
        type=Path,
        default=WEB,
        help="web app folder: writes <web>/assets.json and <web>/public/assets/",
    )
    args = p.parse_args()
    web: Path = args.web.resolve()
    if args.check:
        check(web)
        return
    assets = web / "public" / "assets"
    mpath = web / "assets.json"
    ducks = json.loads(mpath.read_text())["ducks"] if mpath.exists() else {}
    names = DUCKS if args.duck == "all" else (args.duck,)
    for name in names:
        print(f"exporting {name} ...", flush=True)
        ducks[name] = export_duck(name, assets)
        total = sum(e["bytes"] for e in all_entries({name: ducks[name]}))
        print(f"  {len(all_entries({name: ducks[name]}))} files, {total / 1e6:.2f} MB", flush=True)
    manifest = write_manifest(mpath, ducks)
    print(
        f"{mpath.relative_to(web.parent) if web.parent in mpath.parents else mpath}: "
        f"version {manifest['version'][:12]}"
    )
    if args.fixtures:
        for name in names:
            paths = (open_fixtures if name == "open" else micro_fixtures)(assets)
            for k, path in paths.items():
                print(f"  fixture {name}/{k}: {path.stat().st_size / 1e3:.0f} kB")
            mlp = json.loads(paths["mlp"].read_text())
            worst = max(v["numpy_blob_max_abs_diff"] for v in mlp["policies"].values())
            print(
                f"  {name}: numpy forward from the blobs vs onnxruntime, max |diff| {worst:.2e} "
                f"over {len(mlp['obs'])} observations x {len(mlp['policies'])} policies"
            )
            if worst > 1e-5:
                sys.exit(f"{name}: exported blob != onnxruntime (max diff {worst})")


if __name__ == "__main__":
    main()
