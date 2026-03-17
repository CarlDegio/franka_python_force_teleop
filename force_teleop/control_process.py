from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass

import numpy as np

from .config import PairConfig
from .pylibfranka_import import load_pylibfranka
from .shared_channel import SharedVectorChannel

ZERO_TORQUES = np.zeros(7, dtype=np.float64)


@dataclass(frozen=True)
class FaultEvent:
    pair_namespace: str
    side: str
    message: str


def _log(namespace: str, side: str, message: str) -> None:
    print(f"[{namespace}:{side}] {message}", flush=True)


def _queue_fault(
    fault_queue: mp.Queue,
    pair_config: PairConfig,
    side: str,
    message: str,
) -> None:
    try:
        fault_queue.put_nowait(FaultEvent(pair_config.namespace, side, message))
    except queue.Full:
        pass
    _log(pair_config.namespace, side, f"FAULT: {message}")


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
        _log(pair_config.namespace, side, "Automatic error recovery completed")
    except Exception as exc:  # noqa: BLE001
        _log(pair_config.namespace, side, f"Automatic error recovery skipped: {exc}")


def _check_robot_state(
    pair_config: PairConfig,
    side: str,
    robot_state,
    duration_sec: float,
    low_success_counter: int,
) -> tuple[int, str | None]:
    if bool(robot_state.current_errors):
        return low_success_counter, f"robot reported current_errors: {robot_state.current_errors}"
    if duration_sec > pair_config.safety.max_control_period_sec:
        return low_success_counter, (
            f"control period {duration_sec:.6f}s exceeded "
            f"{pair_config.safety.max_control_period_sec:.6f}s"
        )

    success_rate = float(robot_state.control_command_success_rate)
    if success_rate < pair_config.safety.min_command_success_rate:
        low_success_counter += 1
        if low_success_counter >= pair_config.safety.max_low_success_rate_cycles:
            return low_success_counter, (
                f"success rate {success_rate:.3f} stayed below "
                f"{pair_config.safety.min_command_success_rate:.3f} for "
                f"{low_success_counter} cycles"
            )
    else:
        low_success_counter = 0

    return low_success_counter, None


def _finish_control(control, franka) -> None:
    try:
        command = franka.Torques(ZERO_TORQUES.tolist())
        command.motion_finished = True
        control.writeOnce(command)
    except Exception:  # noqa: BLE001
        return


def leader_process_main(
    pair_config: PairConfig,
    follower_torque_channel: SharedVectorChannel,
    leader_position_channel: SharedVectorChannel,
    stop_event: mp.Event,
    fault_queue: mp.Queue,
) -> None:
    franka = load_pylibfranka()
    robot = None
    control = None
    low_success_counter = 0
    try:
        robot = franka.Robot(
            pair_config.leader.robot_ip,
            _to_realtime_config(franka, pair_config.leader.realtime_config),
        )
        _recover_robot_if_requested(robot, pair_config, "leader")
        _configure_robot(robot, pair_config)

        control = robot.start_torque_control()
        _log(pair_config.namespace, "leader", "Torque control started")

        alpha = np.asarray(pair_config.control.alpha, dtype=np.float64)

        while not stop_event.is_set():
            robot_state, duration = control.readOnce()
            now_ns = time.monotonic_ns()
            duration_sec = max(duration.to_sec(), 1.0e-6)

            low_success_counter, error_message = _check_robot_state(
                pair_config,
                "leader",
                robot_state,
                duration_sec,
                low_success_counter,
            )
            if error_message is not None:
                raise RuntimeError(error_message)

            leader_position_channel.publish(robot_state.q, timestamp_ns=now_ns)

            torque_message = follower_torque_channel.read()
            tau_command = ZERO_TORQUES
            if torque_message is not None:
                follower_torque, message_time_ns = torque_message
                if now_ns - message_time_ns > pair_config.safety.input_timeout_ns:
                    raise RuntimeError("stale follower torque feedback")

                leader_velocity = np.asarray(robot_state.dq, dtype=np.float64)
                power_in = leader_velocity * follower_torque
                feedback_term = np.where(
                    power_in < 0.0,
                    -alpha * np.sign(leader_velocity) * np.abs(power_in),
                    0.0,
                )
                tau_command = -follower_torque + feedback_term

            command = franka.Torques(tau_command.tolist())
            control.writeOnce(command)

    except Exception as exc:  # noqa: BLE001
        _queue_fault(fault_queue, pair_config, "leader", str(exc))
        stop_event.set()
    finally:
        if control is not None:
            _finish_control(control, franka)
        elif robot is not None:
            try:
                robot.stop()
            except Exception:  # noqa: BLE001
                pass
        _log(pair_config.namespace, "leader", "Control process exiting")


def follower_process_main(
    pair_config: PairConfig,
    leader_position_channel: SharedVectorChannel,
    follower_torque_channel: SharedVectorChannel,
    stop_event: mp.Event,
    fault_queue: mp.Queue,
) -> None:
    franka = load_pylibfranka()
    robot = None
    control = None
    low_success_counter = 0
    previous_input_q: np.ndarray | None = None
    dq_filtered = np.zeros(7, dtype=np.float64)

    try:
        robot = franka.Robot(
            pair_config.follower.robot_ip,
            _to_realtime_config(franka, pair_config.follower.realtime_config),
        )
        _recover_robot_if_requested(robot, pair_config, "follower")
        _configure_robot(robot, pair_config)

        control = robot.start_torque_control()
        _log(pair_config.namespace, "follower", "Torque control started")

        k_gains = np.asarray(pair_config.control.k_gains, dtype=np.float64)
        d_gains = np.asarray(pair_config.control.d_gains, dtype=np.float64)
        velocity_filter_alpha = float(pair_config.control.velocity_filter_alpha)

        initial_state, _ = control.readOnce()
        q_goal = np.asarray(initial_state.q, dtype=np.float64)
        follower_torque_channel.publish(initial_state.tau_ext_hat_filtered)

        while not stop_event.is_set():
            robot_state, duration = control.readOnce()
            now_ns = time.monotonic_ns()
            duration_sec = max(duration.to_sec(), 1.0e-6)

            low_success_counter, error_message = _check_robot_state(
                pair_config,
                "follower",
                robot_state,
                duration_sec,
                low_success_counter,
            )
            if error_message is not None:
                raise RuntimeError(error_message)

            follower_torque_channel.publish(robot_state.tau_ext_hat_filtered, timestamp_ns=now_ns)

            position_message = leader_position_channel.read()
            if position_message is not None:
                leader_q, message_time_ns = position_message
                if now_ns - message_time_ns > pair_config.safety.input_timeout_ns:
                    raise RuntimeError("stale leader position command")
                if previous_input_q is not None:
                    delta_q = np.abs(leader_q - previous_input_q)
                    max_delta = float(np.max(delta_q))
                    if max_delta > pair_config.safety.max_position_step_rad:
                        raise RuntimeError(
                            f"leader target step {max_delta:.6f} rad exceeded "
                            f"{pair_config.safety.max_position_step_rad:.6f} rad"
                        )
                q_goal = leader_q
                previous_input_q = leader_q

            q = np.asarray(robot_state.q, dtype=np.float64)
            dq = np.asarray(robot_state.dq, dtype=np.float64)
            dq_filtered = (1.0 - velocity_filter_alpha) * dq_filtered + velocity_filter_alpha * dq
            tau_command = k_gains * (q_goal - q) - d_gains * dq_filtered

            command = franka.Torques(tau_command.tolist())
            control.writeOnce(command)

    except Exception as exc:  # noqa: BLE001
        _queue_fault(fault_queue, pair_config, "follower", str(exc))
        stop_event.set()
    finally:
        if control is not None:
            _finish_control(control, franka)
        elif robot is not None:
            try:
                robot.stop()
            except Exception:  # noqa: BLE001
                pass
        _log(pair_config.namespace, "follower", "Control process exiting")
