"""Measure foot separation and steady speed in the unmodified Unitree scene."""
import argparse
import mujoco as mj
import numpy as np
from cwi_controller import DT, SCENE, Student


def capsule_model(xml):
    """Change only the active foot shapes, retaining Unitree contact defaults."""
    spec = mj.MjSpec.from_file(str(SCENE))
    ref = mj.MjModel.from_xml_path(xml)
    for side in ("left", "right"):
        body = spec.body(side + "_ankle_roll_link")
        for geom in body.geoms:
            geom.contype = geom.conaffinity = 0
        for i in range(1, 8):
            g = ref.geom(f"{side}_foot{i}_collision")
            body.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, size=g.size, pos=g.pos, quat=g.quat)
    return spec.compile()


def trial(path, speed, model):
    policy = Student(path)
    model.opt.timestep = .005
    data = mj.MjData(model)
    data.qpos[2] = 1.02
    data.qpos[policy.indices] = policy.home
    mj.mj_forward(model, data)
    s = data.sensordata
    feet = [data.body(side + "_ankle_roll_link") for side in ("left", "right")]
    widths, x = [], []
    for tick in range(600):
        cmd = np.array([speed if tick >= 100 else 0., 0., 0.])
        target = policy.step(s[:27], s[27:54], s[81:85], s[85:88], cmd, np.zeros((2, 6)))
        for _ in range(round(DT / model.opt.timestep)):
            data.ctrl[:] = policy.kp * (target - s[:27]) - policy.kd * s[27:54]
            mj.mj_step(model, data)
        if tick >= 150:
            widths.append(np.linalg.norm(feet[0].xpos[:2] - feet[1].xpos[:2]))
            x.append(data.qpos[0])
    velocity = np.diff(x) / DT
    print(f"command {speed:.2f}, world X speed {velocity.mean():.3f} ± {velocity.std():.3f} m/s",
          f"ankle separation change {100*(widths[-1]-widths[0]):+.2f} cm" if speed == 0 else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy")
    parser.add_argument("--capsules-from", help="Original training XML for a foot shape comparison")
    args = parser.parse_args()
    model = capsule_model(args.capsules_from) if args.capsules_from else mj.MjModel.from_xml_path(str(SCENE))
    for speed in (0., .25, .4, .55, .7, 1.):
        trial(args.policy, speed, model)
