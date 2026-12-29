"""Offline regression check using the H1-2 simulator scene, without DDS or viewer."""
import sys

import mujoco as mj
import numpy as np

from cwi_controller import DT, SCENE, Student


def check(path, supported=False):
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
    for tick in range(650 if supported else 500):
        if tick == 100:
            if supported:
                offsets[0, 0] = .4
                origin = data.qpos[:2].copy()
            else:
                offsets[0, :3] = [.15, 0, .1]
                offsets[1, 4] = 15
        if tick == (300 if supported else 200):
            if supported:
                drift = np.linalg.norm(data.qpos[:2] - origin)
                print(f"Base displacement during reach {drift:.3f} m")
                assert drift < .1
            offsets.fill(0)
        if tick == (350 if supported else 300):
            twist[0] = .4 if supported else .7
            start = data.qpos[0]
        if tick == (550 if supported else 450):
            twist.fill(0)
        if supported and tick == 600:
            stopped = data.qpos[:2].copy()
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
            position, torque = target, 0.
            if supported:
                position, torque = student.motor_targets(target, sensors[:27], sensors[27:54])
                assert np.all(position == position.clip(*student.limits))
                assert np.all(torque == torque.clip(*student.torque_limits))
            data.ctrl[:] = torque + student.kp * (position - sensors[:27]) - student.kd * sensors[27:54]
            mj.mj_step(model, data)
            minimum = min(minimum, data.qpos[2])
    forward = data.qpos[0] - start
    print(f"Minimum pelvis height {minimum:.3f} m, forward displacement {forward:.3f} m")
    assert minimum > .85 and forward > .2
    if supported:
        assert np.linalg.norm(data.qpos[:2] - stopped) < .1


if __name__ == "__main__":
    check(sys.argv[1])
    if "--supported" in sys.argv[2:]:
        check(sys.argv[1], supported=True)
