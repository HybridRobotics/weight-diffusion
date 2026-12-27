# Deploying policies on the Unitree G1

`sample.py` writes `sample_000.onnx` next to every healthy `sample_000.pt`. The
controllers are separate ROS 2 packages, used unchanged:

| `--dataset` | controller |
|---|---|
| `walking` | [unitree_bringup](https://github.com/qiayuanl/unitree_bringup) with [legged_control2](https://qiayuanl.github.io/legged_control2_doc/) |
| `spinkick`, `dancing` | [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) (built on legged_control2) |

Install both by following the motion_tracking_controller README; its workspace
includes `unitree_bringup`.

## 1. Export

```bash
uv run python scripts/sample.py --dataset walking
uv run python scripts/sample.py --dataset dancing --motion-file dancing.npz
```

The motion-tracking policies need their reference motion, which is stored inside
the ONNX file. The motions are not redistributed;
[analysis/README.md](../analysis/README.md#reference-motions)
says how to build both files. To export policies that are already sampled:

```bash
uv run python -m deploy.export_onnx --dataset dancing --motion-file dancing.npz    # all of outputs/dancing/samples/
uv run python -m deploy.export_onnx --dataset walking path/to/sample_000.pt
```

The ONNX files have the same inputs, outputs and metadata as those mjlab exports.
Joint order, gains, default pose and action scale come from [g1.json](g1.json) and
are the values the policies were trained with: do not change them.

## 2. Check in simulation

Not every sampled policy is good, and the check in `sample.py` only looks at the
latents. Evaluate the `.pt` files in mjlab first (see the main
[README](../README.md#evaluation)), pick one that succeeds reliably, then
run its ONNX file through the real controller in MuJoCo:

```bash
# walking
ros2 launch unitree_bringup mujoco.launch.py policy_path:=/abs/path/sample_000.onnx
# spinkick, dancing
ros2 launch motion_tracking_controller mujoco.launch.py policy_path:=/abs/path/sample_000.onnx
```

## 3. Real robot

> **Warning:** running these policies on a real robot is dangerous and at your own
> risk. Use a safety gantry, keep clear of the robot, and have the E-stop in hand.

Connect the robot by Ethernet, set the adapter to the static IP `192.168.123.11`, and find
its name with `ifconfig` (e.g. `eth0`).

```bash
# walking
ros2 launch unitree_bringup real.launch.py network_interface:=eth0 policy_path:=/abs/path/sample_000.onnx
# spinkick, dancing
ros2 launch motion_tracking_controller real.launch.py network_interface:=eth0 policy_path:=/abs/path/sample_000.onnx
```

The robot starts in the standby controller. On the Unitree remote:

| buttons | action |
|---|---|
| `L1 + A` | standby (joint position control) |
| `R1 + A` | start the policy |
| `B` | E-stop (damping) |

For walking, hold `L1` and use the sticks to command the velocity.
