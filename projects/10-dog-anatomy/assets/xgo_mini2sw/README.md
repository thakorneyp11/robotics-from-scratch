# XGO-mini2SW robot model

Luwu Dynamics' own model of the dog, copied without changes from [luwu_mjlab](https://github.com/LuwuDynamics/luwu_mjlab) at commit `a4f2c08` (7 December 2026), folder `src/assets/robots/mini2sw/`. That repo is Apache-2.0; its licence file is [LICENCE](LICENCE).

| File | What it is |
|---|---|
| `xmls/mini2sw.xml` | MuJoCo model (MJCF): 15 servos as position actuators, 4 wheels as torque motors, an IMU |
| `xmls/scene_mini2sw.xml` | the same plus a floor and a light, ready to open |
| `xmls/mini2sw.urdf` | URDF with the same 19 joints, for ROS and other simulators |
| `*_with_lidar.*` | the three above with the optional lidar on its head, 47 g heavier |
| `meshes/stl/` | 17 meshes, shared by all of them |
| `config/joints.json` | joint name to servo ID |
| `SHA256SUMS` | checksums of every file above; `tests/test_dog_model.py` compares them and loads each model |

Keep the folders together: the models look for `../meshes/stl/`.

```bash
python -m mujoco.viewer --mjcf=xmls/scene_mini2sw.xml
```

In Python, `from rfs10.core import dog; model = dog.load()` gives the model with a floor, and options for the torque limit, locked wheels and the physics step.

Worth knowing before you use it:
- The gripper is fixed in both files, although `joints.json` lists its servo (51).
- No part can touch another part, only the floor. `experiments/rollover/clearance.py` finds crossings.
- The IMU's x and y axes point backwards compared with the body's.
- The URDF has a fixed base. Add a floating joint if your simulator does not.
- Left out: the 109 MB of `.dae` meshes in the source folder, which none of these files use.
