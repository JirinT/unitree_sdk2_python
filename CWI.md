# H1-2 CWI student in Unitree MuJoCo

Use the robotics environment in both terminals. From the robotics workspace, run this in each one.

```bash
conda activate robotics
cd ~/src/robotics
export PYTHONPATH="$PWD/unitree_sdk2_python:$PWD/unitree_sdk2_python/.sim-deps:${PYTHONPATH:-}"
```

The local ignored .sim-deps directory contains CycloneDDS 0.10.2 and pygame. On another machine with these packages already installed, omit the .sim-deps entry. The SDK also needs numpy, scipy, mujoco, onnxruntime, viser and pyyaml. Keep the two repositories side by side for the H1-2 XML and meshes.

## Simulator

Use a graphical desktop with the existing h1_2, domain 1, lo, 0.005 s configuration and elastic band off. Stop any other low-level command publishers first.

```bash
cd unitree_mujoco/simulate_python
CWI_START=1 python unitree_mujoco.py
```

Physics waits at the nominal pose for nonzero motor torque. Without CWI_START, normal simulator startup is unchanged.

## Controller

```bash
cd unitree_sdk2_python
POLICY=../rl_mjlab/logs/rsl_rl/h1_2_cwi-student/2026-12-23_10-28-29/policy.onnx
python deploy_policy.py cwi "$POLICY" simulation --port 8080
```

Use the 369-input student export. Teacher, height-conditioned student and training checkpoints are incompatible. The original YAML invocation is for legacy policies only and can release the hardware controller.

## Controls

Forward the port from a laptop with `ssh -N -L 8080:127.0.0.1:8080 jiri@<remote-host>`. Open http://127.0.0.1:8080 for controls. The robot appears in MuJoCo's own window.

Start at zero velocity. Try left X +0.15 m and Z +0.10 m. XYZ offsets are relative to the starting palm poses in pelvis coordinates. Rotations apply about fixed pelvis axes in degrees. The planner limits translation to 0.30 m/s and 1.2 m/s² and rotation to 1.5 rad/s and 6 rad/s². Slider ranges do not guarantee reachability. Base velocity commands go directly to the student. The reset button zeros base commands and smoothly returns both hands. Commands persist if the browser disconnects.

Close the simulator after testing. Stopping the controller with Ctrl+C removes torque and the simulated robot will fall if physics continues. Restart both processes for each trial, including after a fall or simulator reset.

## Offline check

From the SDK directory with POLICY set, run `python check_cwi.py "$POLICY"` to exercise standing, reaching, walking and stopping without DDS.

## Hardware boundary

The CWI CLI accepts only simulation. It starts immediately from a prescribed pose and uses the simulator's motor order and torso IMU. The 50 Hz actor uses four samples per history term, raw previous actions and pelvis-relative palm triangles. The SDK publishes PD targets at a nominal 500 Hz. These are software timing targets.

Before hardware integration, independently verify motor indexing and direction, IMU placement and frame, gains, torque and joint limits, and timing against the physical H1-2. Implement and validate supported startup, mode handover, independent emergency stop, command timeout and fault recovery. The simulation tilt and stale-state checks are not a hardware safety system.
