from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import PairConfig, TeleopConfig, load_config
from .control_process import FaultEvent, follower_process_main, leader_process_main
from .gripper_process import gripper_process_main
from .pylibfranka_import import load_pylibfranka
from .shared_channel import SharedVectorChannel


@dataclass
class PairRuntime:
    config: PairConfig
    leader_position_channel: SharedVectorChannel
    follower_torque_channel: SharedVectorChannel
    gripper_process: mp.Process | None
    leader_process: mp.Process
    follower_process: mp.Process


def _log(pair_namespace: str, message: str) -> None:
    print(f"[{pair_namespace}] {message}", flush=True)


def _debug_log(pair_config: PairConfig, message: str) -> None:
    if not pair_config.debug:
        return
    _log(pair_config.namespace, f"DEBUG: {message}")


def _to_realtime_config(franka, value: str):
    if value == "ignore":
        return franka.RealtimeConfig.kIgnore
    return franka.RealtimeConfig.kEnforce


def _configure_robot(robot, pair_config: PairConfig) -> None:
    collision = pair_config.collision
    robot.set_collision_behavior(
        collision.lower_torque_thresholds,
        collision.upper_torque_thresholds,
        collision.lower_force_thresholds,
        collision.upper_force_thresholds,
    )


def _recover_robot_if_requested(robot, pair_config: PairConfig, side: str) -> None:
    if not pair_config.safety.automatic_error_recovery:
        return
    try:
        robot.automatic_error_recovery()
        _log(pair_config.namespace, f"{side} automatic error recovery completed")
    except Exception as exc:  # noqa: BLE001
        _log(pair_config.namespace, f"{side} automatic error recovery skipped: {exc}")


def _align_pair(pair_config: PairConfig) -> None:
    if not pair_config.safety.startup_alignment_enabled:
        _log(pair_config.namespace, "Startup alignment disabled")
        return

    franka = load_pylibfranka()
    leader = franka.Robot(
        pair_config.leader.robot_ip,
        _to_realtime_config(franka, pair_config.leader.realtime_config),
    )
    follower = franka.Robot(
        pair_config.follower.robot_ip,
        _to_realtime_config(franka, pair_config.follower.realtime_config),
    )

    try:
        _recover_robot_if_requested(leader, pair_config, "leader")
        _recover_robot_if_requested(follower, pair_config, "follower")
        _configure_robot(leader, pair_config)
        _configure_robot(follower, pair_config)

        leader_state = leader.read_once()
        follower_state = follower.read_once()
        target_q = np.asarray(leader_state.q, dtype=np.float64)
        current_q = np.asarray(follower_state.q, dtype=np.float64)

        initial_error = float(np.max(np.abs(target_q - current_q)))
        _log(pair_config.namespace, f"Follower alignment start, max joint error {initial_error:.4f} rad")

        if initial_error <= pair_config.safety.startup_goal_tolerance_rad:
            _log(pair_config.namespace, "Follower already aligned to leader")
            return

        alignment_rate_hz = pair_config.safety.startup_alignment_rate_hz
        if alignment_rate_hz <= 0.0:
            raise ValueError("startup_alignment_rate_hz must be positive")

        max_velocity = pair_config.safety.startup_max_joint_velocity_rad_s
        if max_velocity <= 0.0:
            raise ValueError("startup_max_joint_velocity_rad_s must be positive")

        time_step = 1.0 / alignment_rate_hz
        max_delta = max_velocity * time_step

        handler_config = franka.AsyncPositionControlHandler.Configuration(
            maximum_joint_velocities=[max_velocity] * 7,
            goal_tolerance=pair_config.safety.startup_goal_tolerance_rad,
        )
        handler_result = franka.AsyncPositionControlHandler.configure(follower, handler_config)
        if handler_result.error_message is not None:
            raise RuntimeError(str(handler_result.error_message))

        handler = handler_result.handler
        current_target = current_q.copy()
        final_target_sent = False
        settle_deadline: float | None = None
        last_debug_log_time = 0.0
        try:
            deadline = time.monotonic() + pair_config.safety.startup_timeout_sec
            while time.monotonic() < deadline:
                step = np.clip(target_q - current_target, -max_delta, max_delta)
                current_target = current_target + step
                max_step = float(np.max(np.abs(step)))

                remaining_error = float(np.max(np.abs(target_q - current_target)))
                if remaining_error <= pair_config.safety.startup_goal_tolerance_rad:
                    current_target = target_q.copy()
                    if not final_target_sent:
                        settle_deadline = time.monotonic() + pair_config.safety.startup_settle_time_sec
                        final_target_sent = True

                command_result = handler.set_joint_position_target(
                    franka.AsyncPositionControlHandler.JointPositionTarget(
                        joint_positions=current_target.tolist()
                    )
                )
                if command_result.error_message is not None:
                    raise RuntimeError(str(command_result.error_message))

                target_feedback = handler.get_target_feedback()
                if target_feedback.error_message is not None:
                    raise RuntimeError(str(target_feedback.error_message))

                now = time.monotonic()
                if pair_config.debug and now - last_debug_log_time >= 0.5:
                    _debug_log(
                        pair_config,
                        f"alignment remaining_error={remaining_error:.4f} rad "
                        f"command_step_max={max_step:.4f} rad "
                        f"max_velocity={max_velocity:.4f} rad/s",
                    )
                    last_debug_log_time = now

                if final_target_sent and settle_deadline is not None and time.monotonic() >= settle_deadline:
                    _log(pair_config.namespace, "Follower alignment complete")
                    break

                time.sleep(time_step)
            else:
                raise TimeoutError(
                    f"Follower alignment timed out after {pair_config.safety.startup_timeout_sec:.1f}s"
                )
        finally:
            try:
                handler.stop_control()
            except Exception:  # noqa: BLE001
                pass
    finally:
        try:
            leader.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            follower.stop()
        except Exception:  # noqa: BLE001
            pass


def _spawn_pair_runtime(
    ctx: mp.context.BaseContext,
    pair_config: PairConfig,
    stop_event: mp.Event,
    fault_queue: mp.Queue,
) -> PairRuntime:
    leader_position_channel = SharedVectorChannel(7, ctx=ctx)
    follower_torque_channel = SharedVectorChannel(7, ctx=ctx)
    gripper_process = None

    if pair_config.gripper.enabled:
        gripper_ready_event = ctx.Event()
        gripper_process = ctx.Process(
            name=f"{pair_config.namespace}-gripper",
            target=gripper_process_main,
            args=(
                pair_config,
                stop_event,
                fault_queue,
                gripper_ready_event,
            ),
        )
        gripper_process.start()
        _log(pair_config.namespace, "Waiting for gripper startup sequence")
        gripper_ready_event.wait()
        if stop_event.is_set():
            raise RuntimeError("gripper startup failed")
        _log(pair_config.namespace, "Gripper startup sequence complete")

    leader_process = ctx.Process(
        name=f"{pair_config.namespace}-leader",
        target=leader_process_main,
        args=(
            pair_config,
            follower_torque_channel,
            leader_position_channel,
            stop_event,
            fault_queue,
        ),
    )
    follower_process = ctx.Process(
        name=f"{pair_config.namespace}-follower",
        target=follower_process_main,
        args=(
            pair_config,
            leader_position_channel,
            follower_torque_channel,
            stop_event,
            fault_queue,
        ),
    )

    leader_process.start()
    follower_process.start()

    return PairRuntime(
        config=pair_config,
        leader_position_channel=leader_position_channel,
        follower_torque_channel=follower_torque_channel,
        gripper_process=gripper_process,
        leader_process=leader_process,
        follower_process=follower_process,
    )


def _shutdown_runtimes(runtimes: list[PairRuntime], stop_event: mp.Event) -> None:
    stop_event.set()
    for runtime in runtimes:
        processes = [runtime.leader_process, runtime.follower_process]
        if runtime.gripper_process is not None:
            processes.append(runtime.gripper_process)
        for process in processes:
            process.join(timeout=3.0)
    for runtime in runtimes:
        processes = [runtime.leader_process, runtime.follower_process]
        if runtime.gripper_process is not None:
            processes.append(runtime.gripper_process)
        for process in processes:
            if process.is_alive():
                process.terminate()
    for runtime in runtimes:
        processes = [runtime.leader_process, runtime.follower_process]
        if runtime.gripper_process is not None:
            processes.append(runtime.gripper_process)
        for process in processes:
            process.join(timeout=1.0)


def run_teleop(config: TeleopConfig) -> int:
    for pair_config in config.pairs:
        if pair_config.debug:
            _debug_log(
                pair_config,
                "debug logging enabled "
                f"(input_timeout={pair_config.safety.input_timeout_ns / 1.0e6:.2f} ms, "
                f"max_position_step={pair_config.safety.max_position_step_rad:.4f} rad, "
                f"max_torque_rate={pair_config.safety.max_torque_rate_nm_s:.1f} Nm/s, "
                f"max_control_period={pair_config.safety.max_control_period_sec * 1.0e3:.2f} ms)",
            )
        _align_pair(pair_config)

    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    fault_queue = ctx.Queue(maxsize=max(len(config.pairs) * 4, 8))
    runtimes: list[PairRuntime] = []
    try:
        for pair_config in config.pairs:
            runtimes.append(_spawn_pair_runtime(ctx, pair_config, stop_event, fault_queue))
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr, flush=True)
        _shutdown_runtimes(runtimes, stop_event)
        return 1

    def handle_signal(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    exit_code = 0
    try:
        while not stop_event.is_set():
            try:
                fault: FaultEvent = fault_queue.get(timeout=0.2)
                print(
                    f"[{fault.pair_namespace}:{fault.side}] {fault.message}",
                    file=sys.stderr,
                    flush=True,
                )
                exit_code = 1
                stop_event.set()
                break
            except queue.Empty:
                pass

            for runtime in runtimes:
                processes = [runtime.leader_process, runtime.follower_process]
                if runtime.gripper_process is not None:
                    processes.append(runtime.gripper_process)
                for process in processes:
                    if not process.is_alive() and process.exitcode not in (0, None):
                        print(
                            f"[{runtime.config.namespace}] process '{process.name}' exited "
                            f"with code {process.exitcode}",
                            file=sys.stderr,
                            flush=True,
                        )
                        exit_code = 1
                        stop_event.set()
                        break
                if stop_event.is_set():
                    break
    finally:
        _shutdown_runtimes(runtimes, stop_event)

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run pylibfranka-based force teleoperation")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config" / "fr3_teleop_config.yaml",
        help="Path to teleoperation YAML config",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    return run_teleop(config)


if __name__ == "__main__":
    raise SystemExit(main())
