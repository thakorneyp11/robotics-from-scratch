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
hash over all of them, and per scene the files that scene needs (`scene_files`), so the site
downloads only the scene in use. --fixtures also writes web/fixtures/ (gitignored, outside
public/ so the site build never ships it, not in the manifest): MLP parity cases
(onnxruntime outputs on traced observations); for Open Duck, a 3 s DuckSim walk
with obs / action / ctrl / qpos / contacts at every control step; for the
Microduck, MicroduckSim runs (reference walk with BAM per physics step, as_trained on the
ground-contact robot, a left kick, a held roulade) and each scene's BAM-converted model arrays.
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
def _grep_ref(path: Path, pattern: str) -> str:
    """file:line of the first match of `pattern` in `path` (asserts there is one)."""
    text = path.read_text()
    m = re.search(pattern, text, re.M)
    assert m, f"{path.name}: no match for {pattern!r}"
    return f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}"


def bam_facts() -> dict:
    """BAM's XL330 M6 model as the Python port configures it (ducks/microduck.py), with every
    constant read from the installed `bam` package: m6.json, the XL330 firmware gains, and the
    values the port overrides. kt**2 and the force limit are computed here, in float64, so the
    TS port uses the very same doubles."""
    import bam as bam_pkg
    from bam.model import load_model as bam_load
    from ducks import microduck as md

    root = Path(bam_pkg.__file__).resolve().parent
    params_path = root / "params" / md.BAM_MOTOR / f"{md.BAM_MODEL}.json"
    raw = json.loads(params_path.read_text())
    m = bam_load(motor_name=md.BAM_MOTOR, model=md.BAM_MODEL)
    params = {k: float(p.value) for k, p in m.get_parameters().items()}
    for k, v in params.items():
        assert raw[k] == v, f"m6.json {k} {raw[k]} != loaded {v}"
    act = m.actuator
    cfg = md.Config()
    kt, R = m.kt.value, m.R.value
    rev = re.search(r'better-actuator-models = \{ git = "[^"]+", rev = "(\w+)"',
                    (HERE / "pyproject.toml").read_text())  # fmt: skip
    assert rev, "pyproject.toml: no better-actuator-models rev"
    flags = {k: getattr(m, k) for k in ("load_dependent", "stribeck", "directional", "quadratic")}
    assert all(flags.values()), f"M6 is expected to set every friction flag: {flags}"
    return {
        "package": "better-actuator-models",
        "rev": rev[1][:7],
        "params_source": params_path.relative_to(root.parent).as_posix(),
        "params": params,
        "model_flags": flags,
        "kp_fw": md.BAM_KP_FW,
        "vin": cfg.vin,
        "vin_drop_gain": cfg.vin_drop_gain,
        "vin_min": md.BAM_VIN_MIN,
        "max_current": cfg.max_current,
        "error_gain": float(act.error_gain),
        "max_pwm": float(act.max_pwm),
        "kt": float(kt),
        "R": float(R),
        "kt2": float(kt**2),
        "armature": float(act.get_extra_inertia()),
        "force_limit": float(cfg.vin * kt / R),
        "solref_friction": list(md.STIFF_SOLREF_FRICTION),
        "solimp_friction": list(md.STIFF_SOLIMP_FRICTION),
        "quirk": "the friction force BAM subtracts is the FRICTION_DOF row whose efc_id equals "
        "the actuated JOINT id; for friction rows efc_id holds a DOF id, so each servo reads "
        "the friction of dof number <joint id> (bam/mujoco.py, copied as is)",
        "refs": {
            "update": _grep_ref(root / "mujoco.py", r"def update\(self\):"),
            "quirk": _grep_ref(root / "mujoco.py", r"efc_id_repeated = np\.repeat"),
            "armature": _grep_ref(root / "mujoco.py", r"self\.mujoco_model\.dof_armature\["),
            "compute_control": _grep_ref(root / "actuator.py", r"duty_cycle = \(q_target - q\)"),
            "compute_torque": _grep_ref(
                root / "actuator.py",
                r"torque = self\.model\.kt\.value \* "
                r"volts",
            ),  # fmt: skip
            "frictions": _grep_ref(root / "model.py", r"def compute_frictions"),
            "xl330": _grep_ref(root / "dynamixel" / "actuator.py", r"class XL330Actuator"),
            "bam_convert": _grep_ref(HERE / "ducks" / "microduck.py", r"def bam_convert"),
        },
    }


def delay_rng() -> dict:
    """as_trained's command-delay rng (MicroduckSim: numpy default_rng(0), integers(lo, hi + 1)
    once per physics step): the PCG64 start state, and its first draws for the TS port's test."""
    from ducks import microduck as md

    lo, hi = md.MODES["as_trained"]["cmd_delay"]
    g = np.random.default_rng(0)
    st = g.bit_generator.state
    assert st["bit_generator"] == "PCG64"
    draws = [int(g.integers(lo, hi + 1)) for _ in range(256)]
    return {
        "seed": 0,
        "bit_generator": "PCG64",
        "state": str(st["state"]["state"]),  # 128-bit integers as decimal strings
        "inc": str(st["state"]["inc"]),
        "has_uint32": int(st["has_uint32"]),
        "uinteger": int(st["uinteger"]),
        "low": lo,
        "high_exclusive": hi + 1,
        "first_draws": draws,
    }


README_QUOTES = {
    # experiments (README "What the trace shows", reference mode unless stated)
    "baseline": "At 0.3 m/s it walks at 0.0985 m/s, 33 % of the command",
    "standstill": "From a standstill, it doesn't walk at 0.15 m/s.",
    "zero_last_action": "Zero it in the observation and the duck stands still at 0.3 m/s (−100 %).",
    "control_rate": "Changing the control rate shifts speed smoothly: −25 % at 66.7 Hz, +13 % at "
    "40 Hz, +25 % at 33.3 Hz.",
    "raw_accelerometer": "at 0.3 m/s it steps faster (3.17 Hz) and turns 72° off course, tipping "
    "up to 71.5°. Along its own heading it covers 0.230 m/s; its net world-x speed is −0.0731 m/s.",
    "no_bam": "MuJoCo's position actuator instead of BAM: +15 %, but its heading turns 43° and it "
    "drifts 0.745 m sideways.",
    "backlash": "Backlash alone: +11 %.",
    "as_trained": "The training setup (`as_trained`: backlash, velstand's training robot with its "
    "70 colliding geoms, implicitfast, 3–6 step command delay) walks 34 % faster, with 7.1 cm "
    "steps (heading turns 24°).",
    "as_deployed": "The robot's action path (`as_deployed`: scale 0.9, low-pass 0.5/0.7): −9 %. "
    "Scale 0.9 alone is −14 %, the low-pass alone +13 %.",
    "battery": "A 6.5 V pack: −12 %. With the robot's voltage compensation on, +1 %.",
    "gets_up": "In Open Duck's shove test (shoves at 4 s and 8 s, 8 directions), the duck falls "
    "past horizontal in 33 of 96 runs. All 33 count as recovered by 12 s under velstand's own "
    "definition (tilt under 25°, trunk above 0.09 m).",
    "timing": "The four 5 ms physics steps, with BAM updating the friction every step, take "
    "336 µs.",
    "actuator_row": "BAM model of the XL330 (firmware P loop → PWM → DC motor), ≤ 0.963 N·m at "
    "7.4 V; training adds 14 backlash hinges of ±1°; target = q₀ + 1.0·action",
    "knee_lag": "80 ms, amplitude ×0.34",
    # skills (README "What surprised me")
    "roulade_press": "Pressed once, the duck gets its head down (peak 285°) and falls back onto "
    "its feet. I triggered it at 11 times between 1 and 3 s and it never completed a roll. "
    "Holding the button chains a second 1.0 s window, and then 9 of 11 complete.",
    "kick_window": "The manifest's 0.5 s window and `infer_policy.py`'s 3.0 s window give the "
    "same ball: 2.93 m for the left foot.",
    "sit_tips": "Sitstand's rise tipped past 60° in 9 of them. `robotd` hands over to velstand "
    "after the 1 s rise, and velstand got up all 18 times. `infer_policy.py` keeps running "
    "sitstand, which ended upright in only 9.",
    "roller_deadzone": "Held for 8 s from standstill, vx 0.2 and 0.4 go nowhere (+0.00 and +0.01 "
    "m), vx 0.6 covers +1.35 m, and vx −0.5 rolls it backward (−0.35 m).",
    "alpha_stand_z": "A ±3 cm body z command doesn't move the trunk, while roll and pitch tilt it "
    "by about 15°.",
}
# README Skills table: first column of each skill's row (skills.py key -> row label)
README_SKILL_ROWS = {
    "walk": "Walk and stand",
    "alpha": "Previous pair",
    "sit": "Sit and stand",
    "pick": "Ground pick",
    "kick_left": "Kick, left / right",
    "kick_right": "Kick, left / right",
    "roulade": "Roulade",
    "roller": "Roller skates",
    "crouch": "Roller crouch",
}


def readme_quotes() -> dict:
    """README sentences the lab quotes next to its switches, each asserted to be in README.md
    verbatim (so an edit to the README fails the export instead of leaving a stale quote)."""
    text = (HERE / "README.md").read_text()
    for k, q in README_QUOTES.items():
        assert q in text, f"README.md no longer contains the {k!r} quote: {q!r}"
    return dict(README_QUOTES)


def readme_skill_rows() -> dict[str, dict]:
    """The README Skills table, row by row: {label: {command, measured}} (cells verbatim)."""
    text = (HERE / "README.md").read_text()
    rows = {}
    cell = r"((?:\\\||[^|])+)"  # a table cell; `\|` is a literal pipe inside one
    for label in set(README_SKILL_ROWS.values()):
        m = re.search(rf"^\| {re.escape(label)} \| {cell} \| {cell} \| {cell} \|$", text, re.M)
        assert m, f"README.md Skills table has no row {label!r}"
        unesc = lambda s: s.strip().replace("\\|", "|")  # noqa: E731
        rows[label] = {"policy": unesc(m[1]), "command": unesc(m[2]), "measured": unesc(m[3])}
    return rows


def skill_presets() -> list[dict]:
    """skills.py's skills, as the lab runs them: the scene, which network fills which
    Skills slot, the action scale, windows/periods, the keys each one uses, and the first
    (shown) run's settings. Read from skills.skills(), not retyped."""
    import skills as sk_mod
    from ducks import microduck as md

    F = sk_mod.vendor_facts()
    rows = readme_skill_rows()
    out = []
    for s in sk_mod.skills(F):
        run = s.runs[0]
        kw = {k: v for k, v in run.cfg.items() if k != "command"}
        c = md.Config(**kw)
        stem = lambda p: Path(p).stem  # noqa: E731
        events = run.cfg.get("events", ())
        row = rows[README_SKILL_ROWS[s.key]]
        chains = sorted({int(r.cfg.get("chain", 0)) for r in s.runs[: s.n_shown]})
        out.append(
            {
                "key": s.key,
                "title": s.title,
                "files": [stem(f) for f in s.files],
                "nets": {k: stem(v) for k, v in s.nets.items()},
                "scene": c.scene,
                "walking": stem(c.onnx or md.MICRO_WALK_ONNX),
                "sessions": {k: stem(v) for k, v in c.skill_onnx.items()},
                "action_scale": c.get("action_scale"),
                "ground_pick_period": c.ground_pick_period,
                "behavior_s": c.behavior_s,
                "sit_rise_s": c.sit_rise_s,
                "chains": chains,
                "keys": sorted({k for _, k in events}),
                "ball": run.ball,
                "timing": s.timing,
                "command_text": s.command,
                "used_slots": s.used,
                "criterion": s.criterion,
                "readme_row": README_SKILL_ROWS[s.key],
                "readme_command": row["command"],
                "readme_measured": row["measured"],
            }
        )
    return out


MICRO_EXPERIMENT_QUOTES = {
    "reference (infer_policy.py)": "baseline",
    "66.7 Hz": "control_rate",
    "40.0 Hz": "control_rate",
    "33.3 Hz": "control_rate",
    "no last action": "zero_last_action",
    "raw accelerometer": "raw_accelerometer",
    "no BAM (XML position PD)": "no_bam",
    "backlash +/-1 deg": "backlash",
    "as_trained": "as_trained",
    "action scale 0.9": "as_deployed",
    "low-pass 0.5 / 0.7": "as_deployed",
    "as_deployed": "as_deployed",
    "6.5 V pack": "battery",
    "6.5 V pack, as_deployed": "battery",
}


def micro_experiments() -> list[dict]:
    """experiments.py's Microduck configs (Config kwargs) and the README sentence for each."""
    import experiments as ex

    out = []
    for exp, name, kw in ex.micro_configs():
        out.append({"exp": exp, "name": name, "config": dict(kw),
                    "readme": MICRO_EXPERIMENT_QUOTES[name]})  # fmt: skip
    return out


def micro_protocol() -> dict:
    """experiments.py's Microduck protocol: stand, then walk; speed = net world-x from
    stand + 2 s; shoves added to the base velocity at fixed times."""
    import experiments as ex

    return {
        "stand_s": ex.STAND,
        "seconds": ex.SECONDS,
        "speeds": list(ex.MICRO_SPEEDS),
        "measure_from_s": ex.STAND + 2.0,
        "seeds": len(ex.SEEDS),
        "shove_magnitudes": list(ex.MICRO_PUSH_MAGNITUDES),
        "shove_times": list(ex.MICRO_PUSH_T),
    }


def micro_puppet() -> dict:
    """Puppet's floor default: floor_pose.py's pose (HOME falls on the floor, policy off)."""
    import floor_pose as fp

    tip = fp.tip_time()
    sag = f"; the loaded servos sag slowly, and it tips at about {tip:.0f} s" if tip else ""
    return {
        "floor_targets": [float(x) for x in fp.floor_targets()],
        "source": f"floor_pose.py: HOME with neck pitch {fp.NECK_PITCH_DEG:g}°; stands "
        f"{fp.STAND_S:g} s from this floor start in MicroduckSim "
        f"(tilt < {fp.RECOVERED_TILT:g}°, trunk z > {fp.RECOVERED_Z:g} m)" + sag,
    }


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
    head_site = next(s for s in mf["sites"] if s["name"] == "head_imu")
    head_imu = {
        **head_site,
        "site": "head_imu",
        "real": f"{f['head_imu'][0]} on zero3 (read off by default), {f['head_imu'][1]} on beta",
        "real_ref": f["head_imu_ref"],
        "label": "head IMU · not in the observation",
    }
    bam = bam_facts()
    # the BAM-converted actuator, as the Python port builds it (bam_convert + the controller's
    # armature write): what replaces each joint's MJCF position actuator
    for jt in mf["joints"]:
        jt["bam_actuator"] = {
            "forcerange": [-bam["force_limit"], bam["force_limit"]],
            "armature": bam["armature"],
            "frictionloss": "rewritten every physics step by BAM's M6 friction model",
        }
    cfg = md.Config()
    meta = {
        "control": {
            "loop": "control step, then decimation x (BAM update, mj_step)",
            "init": f"freejoint z {md.TRUNK_Z0}, joints at HOME, bam.reset, mj_forward",
            "sim_actuator_note": "sim_actuator values are the raw MJCF as compiled; the Python "
            "port replaces them with BAM's XL330 model (ducks/microduck.py bam_convert)",
            "trunk_z0": md.TRUNK_Z0,
            "trunk_z0_roller": md.TRUNK_Z0_ROLLER,
            "wheel_frictionloss": md.WHEEL_FRICTIONLOSS,
            "ball": {
                "offset_x": md.BALL_OFFSET_X,
                "offset_abs_y": md.BALL_OFFSET_ABS_Y,
                "radius": md.BALL_RADIUS,
            },
            "home_f32": [float(x) for x in md.HOME],  # float32 values, exactly
            "sim_dt": md.SIM_DT,
            "decimation": md.DECIMATION,
            "base_hz": md.BASE_HZ,
            "switch_threshold": cfg.switch_threshold,
            "behavior_s": cfg.behavior_s,
            "ground_pick_period": cfg.ground_pick_period,
            "end_phase": sk["ip_end_phase"],
            "nominal_v": md.NOMINAL_V,
            "volt_clamp": list(md.VOLT_CLAMP),
            "modes": {
                k: {kk: list(vv) if isinstance(vv, tuple) else vv for kk, vv in v.items()}
                for k, v in md.MODES.items()
            },  # fmt: skip
            "foot_geoms": list(md.FOOT_GEOMS),
            "bam": bam,
            "delay_rng": delay_rng(),
            "scenes": {k: f"scene/{v}" for k, v in md.SCENES.items()}
            | {"backlash": "scene/scene_backlash.xml"},
        },
        "imu": imu,
        "head_imu": head_imu,
        "feet": feet,
        "feet_label": "foot contact · sim only, not seen by the policy",
        "feet_sensed": None,  # no foot switches: the policy never sees contact
        "observation": observation(duck, ms.SOURCES, scales),
        "command": command,
        "refs": file_refs(f),
        "skills": {
            "manifest": man,
            "facts": {k: v for k, v in sk.items() if k != "manifest"},
            "presets": skill_presets(),
        },
        "experiments": micro_experiments(),
        "protocol": micro_protocol(),
        "puppet": micro_puppet(),
        "readme": readme_quotes(),
        "attribution": viz.ATTRIBUTION,
        "licence": "meshes CC BY-NC-SA 4.0 (Pollen Robotics); policies and code Apache-2.0",
        "policy_licence": "Apache-2.0",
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
    per_scene: dict[str, list[str]] = {}
    for s in scene_files:
        refs = referenced(src_dir / s)
        per_scene[f"scene/{s}"] = sorted(
            f"scene/{f.relative_to(src_dir.resolve()).as_posix()}" for f in refs
        )
        for f in refs:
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
        "scene_files": per_scene,  # each scene's own files: the site fetches only these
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


def open_fixtures(assets: Path, fixtures: Path) -> dict[str, Path]:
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
    d = fixtures / "open"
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


MICRO_PHYS_CONTROL_STEPS = 50  # reference rollout: per-physics-step records for this many steps
MICRO_EVENT_T = 0.5  # skill fixtures: the key press


def micro_walk_command(vx: float, stand: float):
    def f(t: float) -> np.ndarray:
        c = np.zeros(13)
        if t >= stand:
            c[0] = vx
        return c

    return f


def micro_model_arrays(sim) -> dict:
    """The BAM-converted, controller-initialised model (what the TS port must rebuild from the
    raw scene XML) and the addresses MicroduckSim resolved by name."""
    m, d = sim.model, sim.data
    return {
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "opt": {
            "timestep": float(m.opt.timestep),
            "integrator": int(m.opt.integrator),
            "iterations": int(m.opt.iterations),
            "ls_iterations": int(m.opt.ls_iterations),
        },
        "actuator_gainprm": floats(m.actuator_gainprm[:, :3]),
        "actuator_biasprm": floats(m.actuator_biasprm[:, :3]),
        "actuator_biastype": m.actuator_biastype.tolist(),
        "actuator_ctrllimited": m.actuator_ctrllimited.astype(int).tolist(),
        "actuator_ctrlspec": m.actuator_ctrlspec.tolist(),
        "actuator_forcerange": floats(m.actuator_forcerange),
        "actuator_acc0": floats(m.actuator_acc0),
        "dof_damping": floats(m.dof_damping),
        "dof_frictionloss": floats(m.dof_frictionloss),
        "dof_solref": floats(m.dof_solref),
        "dof_solimp": floats(m.dof_solimp),
        "dof_armature": floats(m.dof_armature),
        "dof_M0": floats(m.dof_M0),
        "dof_invweight0": floats(m.dof_invweight0),
        "body_invweight0": floats(m.body_invweight0),
        "addr": {
            "qpos": [int(x) for x in sim.qpos_idx],
            "qvel": [int(x) for x in sim.qvel_idx],
            "joint_ids": [int(x) for x in m.actuator_trnid[:, 0]],
            "backlash_qpos": None if sim.bl_qpos is None else [int(x) for x in sim.bl_qpos],
            "backlash_qvel": None if sim.bl_qvel is None else [int(x) for x in sim.bl_qvel],
            "base_q": sim.base_q,
            "base_v": sim.base_v,
            "trunk": int(sim.trunk_id),
            "gyro": int(sim.gyro_adr),
            "acc": int(sim.acc_adr),
            "ball_q": sim.ball_q,
            "ball_v": sim.ball_v,
            "wheel_qvel": [int(x) for x in sim.wheel_qvel],
            "foot_geoms": [int(x) for x in sim.foot_geoms],
            "floor_geom": int(sim.floor_geom),
        },
        "init": {"qpos": floats(d.qpos), "qvel": floats(d.qvel), "time": float(d.time)},
    }


def micro_run(cfg, seconds: float, phys_steps: int, ball: str | None = None) -> dict:
    """A MicroduckSim run: per control step what the step sensed and did, and per physics step
    (for the first `phys_steps` control steps) BAM's outputs and the state after mj_step."""
    from ducks import microduck as md

    sim = md.MicroduckSim(cfg)
    if ball:  # skills.py capture(): the ball pre-placed at the kick offset, then mj_forward
        sim.place_ball(ball)
        mujoco.mj_forward(sim.model, sim.data)
    model = micro_model_arrays(sim)
    phys: list[dict] = []
    limit = phys_steps * sim.decimation
    dofs = sim.qvel_idx

    def hook(s) -> None:
        if s.counter > limit:
            return
        rec = {
            "n": s.counter,
            "ctrl": floats(s.data.ctrl),
            "qpos": floats(s.data.qpos),
            "qvel": floats(s.data.qvel),
        }
        if s.bam_ctrl is not None:
            rec["q_target"] = floats(s.bam_ctrl.q_target)
            rec["frictionloss"] = floats(s.model.dof_frictionloss[dofs])
            rec["damping"] = floats(s.model.dof_damping[dofs])
        phys.append(rec)

    recs = sim.run(seconds, on_physics=hook, stop_on_fall=False)
    steps = [
        {
            "k": r["k"],
            "t": r["t"],
            "policy": r["policy"],
            "command": floats(r["command"]),
            "obs": floats(r["obs"]),
            "action": floats(r["action"]),
            "target": floats(r["target"]),
            "ctrl": floats(r["ctrl"]),
            "torque": floats(r["torque"]) if sim.bam_ctrl is not None else None,
            "qpos": floats(r["qpos"]),
            "qvel": floats(r["qvel"]),
            "contacts": floats(r["contacts"]),
            "fallen": bool(r["fallen"]),
        }
        for r in recs
    ]
    return {
        "sim_dt": md.SIM_DT,
        "decimation": sim.decimation,
        "events": [[round(t / sim.control_dt), k] for t, k in cfg.events],
        "model": model,
        "steps": steps,
        "physics": phys,
    }


def micro_fixtures(assets: Path, fixtures: Path) -> dict[str, Path]:
    from ducks import microduck as md
    from fetch_vendor import MICRO_POLICIES

    d = fixtures / "micro"
    stand, vx = ROLLOUT_STAND_S, MICRO_FIXTURE_VX
    P = lambda f: str(MICRO_POLICIES / f)  # noqa: E731
    runs = {
        "rollout": (
            f"MicroduckSim reference mode (infer_policy.py), seed None: command 0 for {stand} s "
            f"then vx {vx} m/s, {ROLLOUT_S} s; per physics step for the first "
            f"{MICRO_PHYS_CONTROL_STEPS} control steps",
            md.Config(command=micro_walk_command(vx, stand)),
            ROLLOUT_S,
            MICRO_PHYS_CONTROL_STEPS,
            None,
        ),
        "as_trained": (
            "MicroduckSim as_trained on the ground-contact robot (collisions='groundcontact': "
            "scene_backlash.xml, as the lab runs it), command 0 for 0.5 s then vx 0.3, 1.5 s",
            md.Config(
                mode="as_trained", collisions="groundcontact", command=micro_walk_command(vx, 0.5)
            ),  # fmt: skip
            1.5,
            75,
            None,
        ),
        "kick": (
            f"ball scene, kick_left pressed at {MICRO_EVENT_T} s (manifest window), ball "
            "pre-placed as skills.py does, 2 s",
            md.Config(
                scene="ball",
                skill_onnx={"kick_left": P("ball_kick_left.onnx")},
                events=((MICRO_EVENT_T, "kick_left"),),
            ),  # fmt: skip
            2.0,
            0,
            "left",
        ),
        "roulade": (
            f"roulade pressed at {MICRO_EVENT_T} s with the button held (chain 1, robotd), 3 s",
            md.Config(
                skill_onnx={"roulade": P("roulade.onnx")},
                events=((MICRO_EVENT_T, "roulade"),),
                chain=1,
            ),  # fmt: skip
            3.0,
            0,
            None,
        ),
    }
    paths: dict[str, Path] = {}
    walk_obs = None
    for key, (protocol, cfg, seconds, phys, ball) in runs.items():
        out = {"duck": "micro", "protocol": protocol, **micro_run(cfg, seconds, phys, ball)}
        if key == "rollout":
            walk_obs = np.array([s["obs"] for s in out["steps"]], dtype=np.float32)
        write_json(d / f"{key}.json", out)
        paths[key] = d / f"{key}.json"
    # each scene's converted model, for the model-building test (backlash = scene_backlash.xml)
    models = {}
    model_cfgs = {
        "default": md.Config(),
        "backlash": md.Config(backlash=True),
        "ball": md.Config(scene="ball"),
        "rollers": md.Config(scene="rollers"),
        "no_bam": md.Config(bam=False),
        "vin_6.5": md.Config(vin=6.5),
        "as_trained": md.Config(mode="as_trained", collisions="groundcontact"),
    }
    for key, cfg in model_cfgs.items():
        models[key] = micro_model_arrays(md.MicroduckSim(cfg))
    write_json(d / "models.json", {"duck": "micro", "models": models})
    paths["models"] = d / "models.json"
    mlp = mlp_fixture(
        "micro",
        walk_obs[pick(len(walk_obs), N_FIXTURE_OBS)],
        assets,
        f"MicroduckSim reference walk (fixtures/micro/rollout.json, vx {vx} m/s)",
    )
    write_json(d / "mlp.json", mlp)
    paths["mlp"] = d / "mlp.json"
    return paths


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
        listed = {e["path"] for e in d["files"]}
        assert set(d["scene_files"]) == set(d["scenes"]), f"{name}: scene_files != scenes"
        for s in d["scenes"]:
            own = d["scene_files"][s]
            assert s in own and set(own) <= listed, f"{name}/{s}: scene_files not in files"
            exported = mujoco.MjModel.from_xml_path(str(assets / name / s))
            if src_dir.exists():
                same_model(exported, mujoco.MjModel.from_xml_path(str(src_dir / Path(s).name)))
                want = {f"scene/{f.relative_to(src_dir.resolve()).as_posix()}"
                        for f in referenced(src_dir / Path(s).name)}  # fmt: skip
                assert set(own) == want, f"{name}/{s}: scene_files != the files it references"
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
        help="web app folder: writes <web>/assets.json, <web>/public/assets/ (and <web>/fixtures/)",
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
            paths = (open_fixtures if name == "open" else micro_fixtures)(assets, web / "fixtures")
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
