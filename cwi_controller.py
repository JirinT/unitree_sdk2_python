"""H1-2 CWI student, independent of the DDS transport."""
from pathlib import Path
from threading import Event, RLock

import mujoco as mj
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from cwi_input import StudentInput

SCENE = Path(__file__).resolve().parents[1] / "unitree_mujoco/unitree_robots/h1_2/scene.xml"
DT = .02


def bounded(v, limit):
    return v * np.minimum(1., limit / np.maximum(1e-9, np.linalg.norm(v, axis=1, keepdims=True)))


def approach(error, velocity, speed, accel):
    desired = bounded(4 * error, speed)
    return velocity + bounded(16 * DT * (desired - velocity), accel * DT)


class Hands:
    def __init__(self, data):
        wrists = [data.body(side + "_wrist_yaw_link") for side in ("left", "right")]
        self.home = np.array([w.xpos + .08 * w.xmat.reshape(3, 3)[:, 0] for w in wrists])
        self.rest = Rotation.from_matrix(np.array([w.xmat.reshape(3, 3) for w in wrists]))
        self.pos, self.rot = self.home.copy(), self.rest
        self.v, self.omega = np.zeros((2, 2, 3))

    def step(self, offsets):
        goal = Rotation.from_euler("xyz", offsets[:, 3:], degrees=True) * self.rest
        self.v = approach(self.home + offsets[:, :3] - self.pos, self.v, .30, 1.2)
        self.omega = approach((goal * self.rot.inv()).as_rotvec(), self.omega, 1.5, 6.)
        self.pos += DT * self.v
        self.rot = Rotation.from_rotvec(DT * self.omega) * self.rot
        return np.column_stack((self.pos, np.roll(self.rot.as_quat(), 1, axis=1)))


class Student:
    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        meta = self.session.get_modelmeta().custom_metadata_map
        if (inp.shape[1:] != [369] or out.shape[1:] != [27] or
                meta.get("observation_names") != "base_ang_vel,projected_gravity,command,joint_pos,joint_vel,actions,hands"):
            raise ValueError("Expected the H1-2 369-input CWI student ONNX")
        self.name = inp.name
        model = mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(model)
        names = meta["joint_names"].split(",")
        if model.nu != 27 or names != [model.actuator(i).name for i in range(27)]:
            raise ValueError("Student and H1-2 simulator motor order differ")
        self.indices = [model.joint(name).qposadr[0] for name in names]
        self.limits = model.jnt_range[model.actuator_trnid[:, 0]].T
        self.torque_limits = model.actuator_ctrlrange.T

        def vector(key):
            v = np.array(meta[key].split(","), dtype=float)
            if v.shape != (27,) or not np.isfinite(v).all():
                raise ValueError(key)
            return v

        self.home = vector("default_joint_pos")
        self.kp = vector("joint_stiffness")
        self.kd = vector("joint_damping")
        # Export metadata rounds action scales to three decimal places.
        effort = [200, 200, 200, 300, 40, 40] * 2 + [200] + [40, 40, 18, 18, 18, 18, 18] * 2
        self.scale = .25 * np.array(effort) / self.kp
        if not np.allclose(self.scale, vector("action_scale"), atol=.00051):
            raise ValueError("Unexpected action scales")
        self.data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.adapter = StudentInput()
        self.last = np.zeros(27)
        self.hands = None

    def motor_targets(self, desired, q, dq):
        """Split the policy's virtual PD target into joint position and added torque."""
        target = np.clip(desired, *self.limits)
        # A virtual target outside travel requests extra PD effort. Fade that
        # effort out over the final 0.05 rad of travel toward the stop.
        extra = self.kp * (desired - target)
        remaining = np.sign(extra) * (target - q)
        extra *= np.clip(remaining / .05, 0., 1.)
        pd = self.kp * (target - q) - self.kd * dq
        low, high = self.torque_limits
        # Limit the additional effort to the available torque in its direction.
        lower = np.clip(low - pd, low, 0.)
        upper = np.clip(high - pd, 0., high)
        return target, np.clip(extra, lower, upper)

    def home_gravity(self, target):
        """Static inverse dynamics along the upright, externally supported ramp."""
        self.data.qpos[self.indices] = target
        mj.mj_forward(self.data.model, self.data)
        return self.data.qfrc_bias[6:].copy()

    def step(self, q, dq, quat, gyro, twist, offsets):
        if not .95 < np.linalg.norm(quat) < 1.05 or not np.isfinite(np.r_[q, dq, gyro, twist, offsets.ravel()]).all():
            raise ValueError("Invalid state or command")
        self.data.qpos[self.indices] = q
        mj.mj_kinematics(self.data.model, self.data)
        if self.hands is None:
            self.hands = Hands(self.data)
        torso_gravity = Rotation.from_quat(np.roll(quat, -1)).inv().apply([0, 0, -1])
        gravity = self.data.body("torso_link").xmat.reshape(3, 3) @ torso_gravity
        if gravity[2] > -.5:
            raise RuntimeError("Excessive tilt")
        obs = self.adapter(gyro, gravity, q - self.home, dq, self.last, twist, self.hands.step(offsets))
        self.last = self.session.run(None, {self.name: obs})[0][0]
        if not np.isfinite(self.last).all():
            raise ValueError("Invalid student output")
        return self.home + self.scale * self.last


class Controls:
    def __init__(self, port, hardware=False, rehearse=False):
        import viser
        self.server = viser.ViserServer(host="127.0.0.1", port=port)
        gui = self.server.gui
        self.fields = []
        self.numbers = []
        self.values = np.zeros(15)
        self.lock = RLock()
        self.stop = Event()
        self.status = gui.add_text("Controller", initial_value="Waiting for state", disabled=True)
        self.enabled = not hardware
        self.lower = Event()
        self.start_policy = Event()
        if rehearse:
            self.lower_button = gui.add_button("Lower simulated robot", disabled=True)

            @self.lower_button.on_click
            def lower(_):
                if not self.lower_button.disabled:
                    self.lower.set()

        if hardware:
            self.start_button = gui.add_button("Start policy (feet on ground)", disabled=True)

            @self.start_button.on_click
            def start(_):
                if not self.start_button.disabled:
                    self.start_policy.set()

        @gui.add_button("Stop controller (drops support)").on_click
        def stop(_):
            self.stop.set()

        @gui.add_button("Zero base velocity").on_click
        def stand(_):
            self.reset(3)

        @gui.add_button("Zero velocity and return hands").on_click
        def reset(_):
            self.reset()

        @self.server.on_client_disconnect
        def disconnect(_):
            if not self.server.get_clients():
                self.start_policy.clear()
                self.reset()

        def slider(label, lo, hi, step=.01):
            options = dict(min=lo, max=hi, step=step, initial_value=0., disabled=hardware)
            bar = gui.add_slider(label, **options)
            number = gui.add_number(label + " value", **options)
            index = len(self.fields)
            self.fields.append(bar)
            self.numbers.append(number)

            @bar.on_update
            @number.on_update
            def sync(event):
                if event.client is None:
                    return
                with self.lock:
                    value = float(event.target.value)
                    if not self.enabled or not np.isfinite(value):
                        value = 0.
                    self.values[index] = min(hi, max(lo, value))
                    bar.value = number.value = float(self.values[index])

        with gui.add_folder("Base velocity"):
            slider("Forward (m/s)", -.5, 1.)
            slider("Left (m/s)", -.5, .5)
            slider("Yaw (rad/s)", -1.2, 1.2)
        for side in ("Left", "Right"):
            with gui.add_folder(side + " palm offsets from startup"):
                for axis in ("X forward", "Y left", "Z up"):
                    slider(axis + " (m)", -.65, .65)
                for angle in ("Roll", "Pitch", "Yaw"):
                    slider(angle + " (deg)", -90., 90., 1.)

    def reset(self, count=15):
        with self.lock:
            self.values[:count] = 0.
            for bar, number in zip(self.fields[:count], self.numbers[:count]):
                bar.value = number.value = 0.

    def activate(self):
        with self.lock:
            self.reset()
            self.enabled = True
            for field in self.fields + self.numbers:
                field.disabled = False
            self.status.value = "Policy active"

    def read(self):
        with self.lock:
            values = self.values.copy()
            if not self.enabled or not self.server.get_clients():
                values.fill(0.)
        return values[:3], values[3:].reshape(2, 6)
