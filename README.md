# python_force_teleop

`python_force_teleop` ports the force-sensitive Franka leader/follower teleoperation loop from
`franka_ros2_teleop` to pure Python on top of official `pylibfranka`.

## What it keeps from the ROS2 version

- Leader torque replay from follower external joint torques.
- Follower joint-space impedance tracking of leader joint positions.
- Optional binary gripper mapping based on leader gripper width thresholds.
- YAML configuration with `pairs`, `leader`, `follower`, `alpha`, `k_gains`, `d_gains`, and IPs.
- Collision behavior setup before control starts.
- Stop-on-stale-input behavior.

## What changes in the Python version

- No ROS2 nodes, topics, controllers, or C++ dependencies in the teleop runtime.
- Each robot control loop runs in its own process to avoid the Python GIL serializing two `1 kHz`
  loops.
- Startup alignment moves the follower to the leader's current joint configuration before both
  arms enter force teleoperation.
- If enabled, gripper teleoperation runs in a separate process at a low rate and maps leader
  close/open events to follower `grasp()` / `move()` commands.
- Extra safety checks abort both arms if the loop period becomes too large, the command success
  rate stays too low, or the leader target jumps too far in one step.
- Startup alignment uses the official asynchronous position-control API with an explicit low joint
  velocity limit, so the follower can be moved into place conservatively before teleoperation.

## Directory layout

- `force_teleop/config.py`: YAML loading and ROS-style parameter inheritance.
- `force_teleop/control_process.py`: high-frequency leader and follower control loops.
- `force_teleop/gripper_process.py`: low-frequency gripper startup and binary open/close mapping.
- `force_teleop/shared_channel.py`: shared-memory channels between robot processes.
- `force_teleop/runner.py`: startup alignment, process supervision, CLI entrypoint.
- `config/fr3_teleop_config.yaml`: example configuration.

## Requirements

- A working `pylibfranka` installation.
- FCI-enabled Franka robots reachable from the host.
- A machine and network setup that can sustain Franka's real-time requirements.

Install against the bundled libfranka tree if needed:

```bash
cd /home/franka/force_teleop
pip install ./libfranka-0.20.5
```

## Run

```bash
cd /home/franka/force_teleop/python_force_teleop
python3 run_teleop.py --config config/fr3_teleop_config.yaml
```

## Configuration notes

- `input_topic_timeout` is kept in nanoseconds for parity with the ROS2 package.
- `load_gripper` enables a separate gripper process. At startup it can home the follower gripper,
  opens the follower gripper, optionally performs one follower-only close/open cycle, and only
  then starts arm teleoperation. The leader gripper is read-only during startup and teleoperation.
- `gripper_close_mode` selects follower close behavior during teleoperation: `grasp` for force-based
  binary closing, or `move` for width-based closing.
- `gripper_startup_cycle_mode` selects whether the startup close/open check uses `move` or `grasp`.
- `upper_torque_thresholds_nominal` and `upper_force_thresholds_nominal` are accepted for config
  compatibility, but `pylibfranka` only exposes the four-threshold collision API, so the Python
  runtime maps to the nominal values.
- `max_position_step_rad` is the per-sample leader target jump limit. If a new leader sample jumps
  farther than this, the pair exits immediately instead of commanding a large follower step.
