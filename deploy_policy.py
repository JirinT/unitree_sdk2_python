import sys
import time
import math

import numpy as np
import yaml
import onnxruntime

from unitree_sdk2py.core.channel import (
    ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

H1_2_NUM_MOTOR = 27
CONTROL_DT = 0.002        # 500 Hz control / PD send rate
RAMP_DURATION = 4.0       # s, power-on pose -> default pose


class Mode:
    PR = 0
    AB = 1


def quat_rotate_inverse(q, v):
    """Rotate vector v by the INVERSE of quaternion q=[w,x,y,z]."""
    w, x, y, z = q
    qvec = np.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qvec, v) * 2.0 * w
    c = qvec * (2.0 * np.dot(qvec, v))
    return a - b + c


class PolicyRunner:
    def __init__(self, deploy_yaml, onnx_path, simulation=False):
        self.simulation = simulation

        cfg = yaml.safe_load(open(deploy_yaml))
        self.joint_map = list(cfg["joint_ids_map"])            # policy idx -> SDK motor idx
        self.stiffness = np.array(cfg["stiffness"], dtype=float)
        self.damping = np.array(cfg["damping"], dtype=float)
        self.default_q = np.array(cfg["default_joint_pos"], dtype=float)
        self.action_scale = np.array(cfg["action_scale"], dtype=float)
        
        # Fallback to default_q if action_offset isn't explicitly defined in yaml
        self.action_offset = np.array(cfg.get("action_offset", self.default_q), dtype=float)
        
        self.step_dt = float(cfg["step_dt"])
        self.gait_period = float(cfg["gait_period"])
        self.obs_dim = int(cfg["obs_dim"])
        self.n = len(self.joint_map)

        # Standard LeggedGym / unitree_rl_mjlab scales
        self.obs_scales = {
            "lin_vel": float(cfg.get("obs_scale_lin_vel", 2.0)),
            "ang_vel": float(cfg.get("obs_scale_ang_vel", 0.25)),
            "dof_pos": float(cfg.get("obs_scale_dof_pos", 1.0)),
            "dof_vel": float(cfg.get("obs_scale_dof_vel", 0.05)),
        }

        # Standing command by default. [vx, vy, wz]. Change to walk.
        self.command = np.array([0.0, 0.0, 0.0], dtype=float)

        self.session = onnxruntime.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        self.in_name = self.session.get_inputs()[0].name
        
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_state = None
        self.crc = CRC()

        self.mode_machine_ = 0
        self.update_mode_machine_ = False
        self.q_start = None            # power-on pose, captured on first LowState

        self.time_ = 0.0
        self.policy_time = 0.0         # elapsed time since policy engaged
        self.time_since_infer = 1e9    # forces inference on the first policy tick
        self.last_action = np.zeros(self.n, dtype=np.float32)
        self.target_q = np.zeros(self.n, dtype=np.float32)

    # ---- SDK plumbing ------------------------------------------------------

    def Init(self):
        if not self.simulation:
            self.msc = MotionSwitcherClient()
            self.msc.SetTimeout(5.0)
            self.msc.Init()
            status, result = self.msc.CheckMode()
            while result["name"]:
                self.msc.ReleaseMode()
                status, result = self.msc.CheckMode()
                time.sleep(1)

        self.lowcmd_publisher_ = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher_.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateHandler, 10)

    def Start(self):
        self.thread = RecurrentThread(
            interval=CONTROL_DT, target=self.ControlStep, name="policy_control"
        )
        while not self.update_mode_machine_:
            time.sleep(0.1)
        self.target_q = self.default_q.copy()
        self.thread.Start()

    def LowStateHandler(self, msg: LowState_):
        self.low_state = msg
        if not self.update_mode_machine_:
            self.mode_machine_ = self.low_state.mode_machine
            self.q_start = np.array(
                [self.low_state.motor_state[i].q for i in range(H1_2_NUM_MOTOR)]
            )
            self.update_mode_machine_ = True

    # ---- observation -------------------------------------------------------

    def build_obs(self):
        ls = self.low_state
        q = np.array([ls.motor_state[self.joint_map[i]].q for i in range(self.n)])
        dq = np.array([ls.motor_state[self.joint_map[i]].dq for i in range(self.n)])

        # Apply standard observation scales
        base_ang_vel = np.array(ls.imu_state.gyroscope, dtype=float) * self.obs_scales["ang_vel"]
        quat = np.array(ls.imu_state.quaternion, dtype=float)
        proj_g = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))

        # Scale commands as expected by the policy
        cmd_scaled = np.array([
            self.command[0] * self.obs_scales["lin_vel"],
            self.command[1] * self.obs_scales["lin_vel"],
            self.command[2] * self.obs_scales["ang_vel"]
        ], dtype=float)

        if np.linalg.norm(self.command) < 0.1:
            phase = np.zeros(2)
        else:
            gp = (self.policy_time % self.gait_period) / self.gait_period
            phase = np.array([math.sin(gp * 2 * math.pi), math.cos(gp * 2 * math.pi)])

        # Scale relative joint states
        joint_pos_rel = (q - self.default_q) * self.obs_scales["dof_pos"]
        joint_vel_rel = dq * self.obs_scales["dof_vel"]

        obs = np.concatenate([
            base_ang_vel,          # 3
            proj_g,                # 3
            cmd_scaled,            # 3
            phase,                 # 2
            joint_pos_rel,         # n
            joint_vel_rel,         # n
            self.last_action,      # n
        ]).astype(np.float32)
        
        return np.clip(obs, -100.0, 100.0)

    def infer(self):
        obs = self.build_obs()
        action = self.session.run(None, {self.in_name: obs[None, :]})[0][0]
        action = np.clip(action, -100.0, 100.0)
        
        self.last_action = action.astype(np.float32)
        # Calculate target position using the correctly offset default_q
        self.target_q = action * self.action_scale + self.action_offset

    # ---- control loop ------------------------------------------------------

    def ControlStep(self):
        self.time_ += CONTROL_DT

        if self.time_ < RAMP_DURATION:
            r = self.time_ / RAMP_DURATION
        else:
            r = 1.0
            self.policy_time += CONTROL_DT
            self.time_since_infer += CONTROL_DT
            if self.time_since_infer >= self.step_dt:
                self.time_since_infer = 0.0
                self.infer()

        self.low_cmd.mode_pr = Mode.PR
        self.low_cmd.mode_machine = self.mode_machine_

        # Safely iterate over ALL 27 motors on the H1_2, not just the policy ones.
        for m in range(H1_2_NUM_MOTOR):
            mc = self.low_cmd.motor_cmd[m]
            mc.mode = 1
            mc.dq = 0.0
            mc.tau = 0.0

            if m in self.joint_map:
                # Motor is actively controlled by the RL policy
                idx = self.joint_map.index(m)
                
                if self.time_ < RAMP_DURATION:
                    q_target = self.q_start[m] + (self.default_q[idx] - self.q_start[m]) * r
                else:
                    q_target = self.target_q[idx]

                mc.q = float(q_target)
                mc.kp = float(self.stiffness[idx])
                mc.kd = float(self.damping[idx])
            else:
                # Motor is NOT mapped in the policy (e.g., distal arm joints).
                # Hold safely at the power-on starting position so it doesn't zero out or drop.
                mc.q = float(self.q_start[m])
                mc.kp = 60.0   # Safe holding stiffness
                mc.kd = 2.0    # Safe holding damping

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher_.Write(self.low_cmd)


def run_cwi():
    import argparse
    from cwi_controller import Controls, DT, Student

    parser = argparse.ArgumentParser(description="H1-2 CWI student on loopback DDS")
    parser.add_argument("policy")
    parser.add_argument("mode", choices=["simulation"])
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(sys.argv[2:])
    student = Student(args.policy)
    controls = Controls(args.port)
    ChannelFactoryInitialize(1, "lo")
    publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    publisher.Init()
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    latest = None

    def receive(msg):
        nonlocal latest
        latest = (time.monotonic(), msg)

    subscriber.Init(receive, 1)
    cmd = unitree_hg_msg_dds__LowCmd_()
    crc = CRC()
    print("Waiting for H1-2 simulator in CWI startup pose...", flush=True)
    while latest is None:
        time.sleep(.01)
    deadline = infer_at = time.monotonic()
    active = False
    try:
        while True:
            stamp, state = latest
            now = time.monotonic()
            if now - stamp > .1:
                raise RuntimeError("Lost simulator state")
            if now >= infer_at:
                motors = state.motor_state[:27]
                q = np.array([m.q for m in motors])
                dq = np.array([m.dq for m in motors])
                if not active and np.max(np.abs(q - student.home)) > .05:
                    raise RuntimeError("Restart simulator with CWI_START=1")
                imu = state.imu_state
                target = student.step(q, dq, imu.quaternion, imu.gyroscope, *controls.read())
                cmd.mode_machine = state.mode_machine
                cmd.mode_pr = Mode.PR
                for i, motor in enumerate(cmd.motor_cmd[:27]):
                    motor.mode = 1
                    motor.q = float(target[i])
                    motor.kp = float(student.kp[i])
                    motor.kd = float(student.kd[i])
                infer_at = max(infer_at + DT, now + DT / 2)
                if not active:
                    print("CWI active. Ctrl+C stops commands.", flush=True)
                active = True
            cmd.crc = crc.Crc(cmd)
            publisher.Write(cmd)
            deadline = max(deadline + CONTROL_DT, time.monotonic())
            time.sleep(max(0., deadline - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if active:
            # The simulation bridge holds the last torque between messages.
            for motor in cmd.motor_cmd[:27]:
                motor.kp = motor.kd = 0.
            cmd.crc = crc.Crc(cmd)
            for _ in range(3):
                publisher.Write(cmd)
                time.sleep(.005)
        controls.server.stop()


if __name__ == "__main__":
    if sys.argv[1:2] == ["cwi"]:
        sys.exit(run_cwi())
    if len(sys.argv) < 3:
        print("usage: python deploy_policy.py <deploy.yaml> <policy.onnx> [simulation|<iface>]")
        sys.exit(1)

    deploy_yaml, onnx_path = sys.argv[1], sys.argv[2]
    arg = sys.argv[3] if len(sys.argv) > 3 else None
    simulation = arg == "simulation"

    print("WARNING: this releases the built-in balance controller and runs a learned policy.")
    print("Keep the e-stop ready. Start with the robot hung / supported.")
    input("Press Enter to continue...")

    if simulation:
        ChannelFactoryInitialize(1, "lo")
    elif arg is not None:
        ChannelFactoryInitialize(0, arg)
    else:
        ChannelFactoryInitialize(0)

    runner = PolicyRunner(deploy_yaml, onnx_path, simulation=simulation)
    runner.Init()
    runner.Start()

    while True:
        time.sleep(1)