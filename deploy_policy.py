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
# Loopback only. The simulator advertises its virtual support in LowState.
CWI_SUPPORT = 0x435749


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


def release_balance(controls):
    switcher = MotionSwitcherClient()
    switcher.SetTimeout(3.)
    switcher.Init()
    for attempt in range(11):
        code, result = switcher.CheckMode()
        if code or not isinstance(result, dict) or "name" not in result:
            raise RuntimeError(f"CheckMode failed ({code})")
        if result["name"] == "":
            return switcher
        if controls.stop.is_set():
            raise RuntimeError("Cancelled")
        if attempt == 0:
            code, _ = switcher.ReleaseMode()
            if code:
                raise RuntimeError(f"ReleaseMode failed ({code})")
        time.sleep(.1)
    raise RuntimeError("Built-in controller is still active")


def measured(state):
    motors = state.motor_state[:H1_2_NUM_MOTOR]
    q = np.array([m.q for m in motors])
    dq = np.array([m.dq for m in motors])
    imu = state.imu_state
    if not np.isfinite(np.r_[q, dq, imu.gyroscope]).all() or not .95 < np.linalg.norm(imu.quaternion) < 1.05:
        raise RuntimeError("Invalid motor or IMU state")
    return q, dq, imu


def check_start(state, student):
    q, dq, imu = measured(state)
    gravity = quat_rotate_inverse(np.array(imu.quaternion), np.array([0., 0., -1.]))
    if gravity[2] > -.94 or np.max(np.abs(dq)) > 1.:
        raise RuntimeError("Start upright and stationary with external support")
    lo, hi = student.limits
    if np.any(q < lo - .05) or np.any(q > hi + .05):
        raise RuntimeError("Measured joint outside H1-2 range")
    return q


def confirm_cwi_start(controls):
    server = controls.server
    while not controls.stop.is_set():
        if not server.get_clients():
            controls.status.value = "Waiting for control panel"
            print(f"Waiting for Viser. Open http://127.0.0.1:{server.get_port()}/ "
                  "and keep the tab open.", flush=True)
            while not server.get_clients():
                if controls.stop.wait(.1):
                    return False
        controls.status.value = "Awaiting terminal confirmation"
        if input("Type ARM H1-2 to proceed: ").strip() != "ARM H1-2":
            return False
        if server.get_clients():
            return not controls.stop.is_set()
        print("Panel disconnected. Reconnect and confirm again.", flush=True)
    return False


class HomeReadiness:
    """Keep transient blockers visible even when the next state looks normal."""
    SPEED = 1.
    DURATION = .5

    def __init__(self, names, controls):
        self.names = names
        self.controls = controls
        self.since = None
        self.last_block = ""
        self.next_display = self.next_log = 0.
        self.ready = False

    def update(self, now, error, speed, ground_wait):
        panel = self.controls
        i, j = int(error.argmax()), int(speed.argmax())
        blockers = []
        if not panel.server.get_clients():
            blockers.append("Reconnect Viser")
        if ground_wait:
            blockers.append(ground_wait)
        if speed[j] >= self.SPEED:
            blockers.append(f"{self.names[j]} speed {speed[j]:.3f} rad/s (need < {self.SPEED})")
        if blockers:
            self.since = None
            self.last_block = ", ".join(blockers)
        elif self.since is None:
            self.since = now
        stable = 0. if self.since is None else now - self.since
        ready = stable >= self.DURATION
        if not ready:
            panel.start_policy.clear()
        changed = ready != self.ready
        if changed:
            panel.start_button.disabled = not ready
            self.ready = ready
        if changed or now >= self.next_display:
            if ready:
                status = (f"Ready. Check stance and feet. Largest home offset: "
                          f"{self.names[i]} {error[i]:.3f} rad")
            elif blockers:
                status = self.last_block
            else:
                status = f"Stable for {stable:.2f} / {self.DURATION:.2f} s"
                if self.last_block:
                    status += f" | Last reset: {self.last_block}"
            panel.status.value = status
            self.next_display = now + .2
            if changed or (not ready and now >= self.next_log):
                print(f"[HOLD] {status}", flush=True)
                self.next_log = now + 2.
        return ready


def run_cwi():
    import argparse
    import os
    import select
    import socket
    from cwi_controller import Controls, DT, Student

    parser = argparse.ArgumentParser(description="H1-2 CWI student")
    parser.add_argument("policy")
    parser.add_argument("mode", choices=["simulation", "hardware"])
    parser.add_argument("--interface", help="Physical robot Ethernet interface")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ramp-seconds", type=float, default=RAMP_DURATION)
    parser.add_argument("--rehearse", action="store_true",
                        help="Exercise supported hardware startup with CWI_START=ramp in MuJoCo")
    args = parser.parse_args(sys.argv[2:])
    hardware = args.mode == "hardware"
    if hardware and args.rehearse:
        parser.error("--rehearse requires simulation")
    supported = hardware or args.rehearse
    if not 3 <= args.ramp_seconds <= 5:
        parser.error("Choose a ramp between 3 and 5 seconds")
    if hardware:
        if not args.interface or args.interface == "lo" or args.interface not in dict(socket.if_nameindex()).values():
            parser.error("Hardware requires --interface with a physical Ethernet device")
    elif args.interface:
        parser.error("Simulation uses lo")
    student = Student(args.policy)
    if supported:
        meta = student.session.get_modelmeta().custom_metadata_map
        if meta.get("deployment_profile") != "unitree_mujoco_h1_2_v1":
            parser.error("Expected a Unitree H1-2 deployment export")
        if np.any(student.kp <= 0) or np.any(student.kd <= 0):
            parser.error("Invalid PD gains")
        # Warm up inference before releasing the built-in controller.
        student.session.run(None, {student.name: np.zeros((1, 369), dtype=np.float32)})
    if hardware:
        ChannelFactoryInitialize(0, args.interface)
    else:
        ChannelFactoryInitialize(1, "lo")
    controls = Controls(args.port, supported, args.rehearse)
    publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    publisher.Init()
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    latest = None
    crc = CRC()

    def receive(msg):
        nonlocal latest
        if hardware or (args.rehearse and msg.reserve[0] == CWI_SUPPORT):
            if latest is not None and msg.tick == latest[1].tick:
                return
            if crc.Crc(msg) != msg.crc:
                return
        latest = (time.monotonic(), msg)

    subscriber.Init(receive, 1)
    cmd = unitree_hg_msg_dds__LowCmd_()
    cmd.mode_pr = Mode.PR
    for i, motor in enumerate(cmd.motor_cmd[:27]):
        motor.mode = 1
        motor.kp = float(student.kp[i])
        motor.kd = float(student.kd[i])

    def fresh(after):
        until = time.monotonic() + 10.
        while latest is None or latest[0] <= after:
            if controls.stop.is_set() or time.monotonic() > until:
                raise RuntimeError("Cancelled or timed out waiting for valid LowState")
            time.sleep(.002)
        return latest[1]

    sending = False
    try:
        print("Waiting for H1-2 state...", flush=True)
        state = fresh(time.monotonic())
        if not hardware and (state.reserve[0] == CWI_SUPPORT) != args.rehearse:
            raise RuntimeError("Pair CWI_START=ramp with simulation --rehearse, or CWI_START=1 with simulation")
        if supported:
            check_start(state, student)
            if hardware:
                print(f"HARDWARE on {args.interface}. Secure H1-2 on external support with emergency stop ready.")
            else:
                print("SIMULATION on loopback. Virtual pelvis support releases at policy handover.")
            print(f"Arming starts the {args.ramp_seconds:g} s ramp, followed by a manual hold.")
            if not confirm_cwi_start(controls):
                return
            check_start(fresh(time.monotonic()), student)
            if hardware:
                release_balance(controls)
            else:
                cmd.reserve[0] = CWI_SUPPORT
            state = fresh(time.monotonic())
            start = check_start(state, student)
            controls.status.value = "Moving to policy home"
        elif np.max(np.abs(measured(state)[0] - student.home)) > .05:
            raise RuntimeError("Restart simulator with CWI_START=1")

        cmd.mode_machine = state.mode_machine
        begin = deadline = infer_at = time.monotonic()
        waiting_for_start = supported
        holding = False
        if supported:
            readiness = HomeReadiness(meta["joint_names"].split(","), controls)
        terminal = sys.stdin if supported and sys.stdin.isatty() else None
        active = False
        while not controls.stop.is_set():
            stamp, state = latest
            now = time.monotonic()
            if now - stamp > .1 or now - deadline > .1:
                raise RuntimeError("Stale state or control deadline missed")
            if supported and state.mode_machine != cmd.mode_machine:
                raise RuntimeError("Robot mode changed")
            if waiting_for_start:
                elapsed = now - begin
                phase = min(1., elapsed / args.ramp_seconds)
                blend = phase**3 * (10 - 15*phase + 6*phase**2)
                target = start + blend * (student.home - start)
                gravity = student.home_gravity(target) * min(1., elapsed / .5)
                if not np.isfinite(gravity).all():
                    raise RuntimeError("Invalid startup gravity compensation")
                for motor, torque in zip(cmd.motor_cmd, gravity):
                    motor.tau = float(torque)
                q, dq, imu = measured(state)
                if quat_rotate_inverse(np.array(imu.quaternion), np.array([0., 0., -1.]))[2] > -.87:
                    raise RuntimeError("Excessive tilt during startup")
                if phase == 1. and not holding:
                    holding = True
                    if args.rehearse:
                        controls.lower_button.disabled = False
                    print("Holding home. Once grounded and ready, click Start policy in Viser"
                          " or type START POLICY in this terminal.", flush=True)
                if holding:
                    ground_wait = ""
                    if args.rehearse and controls.lower.is_set():
                        cmd.reserve[2] = 1
                        controls.lower_button.disabled = True
                        if state.reserve[2] != 1:
                            ground_wait = "Lowering to floor"
                    elif args.rehearse:
                        ground_wait = "Click Lower simulated robot"
                    ready = readiness.update(now, abs(q - student.home), abs(dq), ground_wait)
            if waiting_for_start and terminal is not None and select.select([terminal], [], [], 0)[0]:
                line = os.read(terminal.fileno(), 256)
                if not line:
                    terminal = None
                elif holding and ready and line == b"START POLICY\n":
                    controls.start_policy.set()
                else:
                    print("[HOLD] Ignored. Type START POLICY only when ready.", flush=True)
            if waiting_for_start and holding and ready and controls.start_policy.is_set():
                controls.start_button.disabled = True
                waiting_for_start = False
                infer_at = now
            if not waiting_for_start and now >= infer_at:
                q, dq, imu = measured(state)
                desired = student.step(q, dq, imu.quaternion, imu.gyroscope, *controls.read())
                target = desired
                infer_at = max(infer_at + DT, now + DT / 2)
                if not active:
                    if args.rehearse:
                        cmd.reserve[1] = 1  # Release on receipt of the first policy target.
                    controls.activate()
                    print("CWI active. Ctrl+C stops control.", flush=True)
                active = True
            if active and supported:
                # Refresh torque headroom at the command rate between policy ticks.
                q, dq, _ = measured(state)
                target, extra = student.motor_targets(desired, q, dq)
                if not np.isfinite(extra).all():
                    raise RuntimeError("Invalid policy torque")
                for motor, torque in zip(cmd.motor_cmd, extra):
                    motor.tau = float(torque)
            if controls.stop.is_set():
                break
            if not np.isfinite(target).all() or time.monotonic() - stamp > .1:
                raise RuntimeError("Invalid target or stale state")
            for motor, position in zip(cmd.motor_cmd, target):
                motor.q = float(position)
            cmd.crc = crc.Crc(cmd)
            sending = True
            if not publisher.Write(cmd):
                raise RuntimeError("LowCmd publication failed")
            deadline = max(deadline + CONTROL_DT, time.monotonic())
            time.sleep(max(0., deadline - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if sending:
            for motor in cmd.motor_cmd[:27]:
                motor.kp = 0.
                motor.tau = 0.
                if not supported:
                    motor.kd = 0.
            cmd.crc = crc.Crc(cmd)
            for _ in range(100 if supported else 3):
                publisher.Write(cmd)
                time.sleep(CONTROL_DT)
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
