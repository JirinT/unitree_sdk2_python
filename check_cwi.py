"""Offline regression check using the H1-2 simulator scene, without DDS or viewer."""
import sys

import mujoco as mj
import numpy as np

from cwi_controller import DT, SCENE, Student


def check(path):
    student = Student(path)
    model = mj.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = .005
    data = mj.MjData(model)
    data.qpos[2] = 1.02
    data.qpos[student.indices] = student.home
    mj.mj_forward(model, data)
    sensors = data.sensordata
    np.testing.assert_allclose(sensors[:27], student.home)
    offsets = np.zeros((2, 6))
    twist = np.zeros(3)
    minimum = np.inf
    for tick in range(500):
        if tick == 100:
            offsets[0, :3] = [.15, 0, .1]
            offsets[1, 4] = 15
        if tick == 200:
            offsets.fill(0)
        if tick == 300:
            twist[0] = .7
            start = data.qpos[0]
        if tick == 450:
            twist.fill(0)
        target = student.step(sensors[:27], sensors[27:54], sensors[81:85],
                              sensors[85:88], twist, offsets)
        hands = student.hands
        assert np.linalg.norm(hands.v, axis=1).max() <= .300001
        assert np.linalg.norm(hands.omega, axis=1).max() <= 1.500001
        if tick in (99, 199):
            wrist = data.body("left_wrist_yaw_link")
            palm = wrist.xpos + .08 * wrist.xmat.reshape(3, 3)[:, 0]
            local = data.body("pelvis").xmat.reshape(3, 3).T @ (palm - data.qpos[:3])
            if tick == 99:
                baseline = local
            else:
                print("Measured left palm displacement (m)", local - baseline)
                assert local[0] - baseline[0] > .05
        if tick == 199:
            np.testing.assert_allclose(hands.pos - hands.home, offsets[:, :3], atol=.002)
        for _ in range(round(DT / model.opt.timestep)):
            data.ctrl[:] = student.kp * (target - sensors[:27]) - student.kd * sensors[27:54]
            mj.mj_step(model, data)
            minimum = min(minimum, data.qpos[2])
    forward = data.qpos[0] - start
    print(f"Minimum pelvis height {minimum:.3f} m, forward displacement {forward:.3f} m")
    assert minimum > .85 and forward > .2


if __name__ == "__main__":
    check(sys.argv[1])
