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
CWI_START=ramp python unitree_mujoco.py
```

The robot starts at the XML joint angles with a temporary pelvis weld. The simulator waits for the controller. Use the updated simulator and bridge together.

## Controller

```bash
cd unitree_sdk2_python
POLICY=policy.onnx
python deploy_policy.py cwi "$POLICY" simulation --rehearse --ramp-seconds 4 --port 8080
```

Open Viser and type `ARM H1-2` at the controller prompt. The robot ramps to home while hanging, then holds there until you intervene.

1. Click **Lower simulated robot**. The virtual support descends at 5 cm/s until both feet touch the floor.
2. Verify the stance. After both feet contact the floor and the joints settle for half a second, **Start policy (feet on ground)** becomes available.
3. Click it when ready. Virtual support releases with the first policy command. Walking and palm controls start at zero.

The rehearsal uses loopback DDS and the shared startup routine. The simulator has no MotionSwitcher service. The ramp uses wall time. Restart both processes between trials.

For immediate playback use `CWI_START=1` and omit `--rehearse`. This uses the raw policy PD targets. Rehearsal and hardware bound position commands to joint travel and add the missing PD effort as feedforward torque. The correction fades over the final 0.05 rad toward a stop and uses the torque headroom estimated from the latest state and XML limits. Actual hardware effort depends on motor feedback and firmware.

Use the 369-input student export. Teacher, height-conditioned student and training checkpoints are incompatible. The original YAML invocation is for legacy policies only and can release the hardware controller.

## Controls

Forward the port from a laptop with `ssh -N -L 8080:127.0.0.1:8080 jiri@<remote-host>`. Open http://127.0.0.1:8080 for controls. The robot appears in MuJoCo's own window.

Use sliders or paired number fields. In simulation try left X +0.15 m and Z +0.10 m. XYZ offsets are relative to the palm poses at policy engagement in pelvis coordinates. Rotations apply about fixed pelvis axes in degrees. The planner limits translation to 0.30 m/s and 1.2 m/s² and rotation to 1.5 rad/s and 6 rad/s². Slider ranges do not guarantee reachability. Base velocity commands go directly to the student. The reset button zeros base commands and smoothly returns both hands. Once Viser detects the last browser disconnect during policy control, it resets these commands.

Close the simulator after testing. Stopping the controller with Ctrl+C removes torque and the simulated robot will fall if physics continues. Restart both processes for each trial, including after a fall or simulator reset.

## Offline check

From the SDK directory with POLICY set, run `python check_cwi.py "$POLICY"` to exercise standing, reaching, walking and stopping without DDS.

Add `--supported` to also check the supported controller's motor commands during a 40 cm reach, 0.4 m/s walk and stop. This offline check starts at home. Use the full rehearsal above to test the ramp.

## Supported H1-2 hardware commissioning

Use the Unitree student export in the SDK directory and the actual robot Ethernet interface. Keep the sibling MuJoCo model for forward kinematics.

```bash
python deploy_policy.py cwi policy.onnx hardware --interface <ethernet-device> --ramp-seconds 4
```

Verify the 27-motor H1-2 PR mapping and torso IMU against the physical robot. Keep it upright with independent fall support and an operator at the physical emergency stop. Open Viser before typing `ARM H1-2` in the terminal. This releases built-in balance and ramps to the ONNX home pose over 3–5 seconds with upright gravity compensation. The controller continues sending home targets while you lower the suspension manually.

Hardware relies on the operator to confirm floor contact. With Viser connected, the start button can become available while hanging once all joint speeds stay below 1 rad/s for half a second. The displayed home offset is informational. Verify the starting pose, upright stance and both feet on the floor before clicking **Start policy (feet on ground)** or typing `START POLICY`. The policy begins with zero commands. The actor runs at a nominal 50 Hz and PD commands publish at 500 Hz.

Use **Zero base velocity** to stop walking while keeping policy control. The controller stop button, Ctrl+C and detected faults during control request approximately 200 ms of damping and exit. The robot can collapse. Built-in balance needs separate restoration. A process crash or broken link can prevent damping commands from arriving. The supported startup has been tested in MuJoCo over loopback DDS. Physical operation is unverified.
