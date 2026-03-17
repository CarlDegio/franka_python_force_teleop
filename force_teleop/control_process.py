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
MIN_TORQUE_RATE_LIMIT_PERIOD_SEC = 1.0e-3


@dataclass(frozen=True)
class FaultEvent:
    pair_namespace: str
    side: str
    message: str


def _log(namespace: str, side: str, message: str) -> None:
    print(f"[{namespace}:{side}] {message}", flush=True)


def _debug_log(pair_config: PairConfig, side: str, message: str) -> None:
    if not pair_config.debug:
        return
    _log(pair_config.namespace, side, f"DEBUG: {message}")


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


def _limit_torque_rate(
    tau_desired: np.ndarray,
    tau_reference: np.ndarray,
    max_torque_rate_nm_s: float,
    duration_sec: float,
) -> tuple[np.ndarray, float]:
    period_sec = max(duration_sec, MIN_TORQUE_RATE_LIMIT_PERIOD_SEC)
    max_delta = max_torque_rate_nm_s * period_sec
    tau_limited = tau_reference + np.clip(tau_desired - tau_reference, -max_delta, max_delta)
    clipped_delta = float(np.max(np.abs(tau_desired - tau_limited)))
    return tau_limited, clipped_delta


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
        has_logged_missing_feedback = False
        has_logged_first_feedback = False
        has_logged_first_torque_clip = False
        last_debug_log_ns = 0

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
            tau_desired = ZERO_TORQUES
            feedback_age_ms: float | None = None
            torque_clip_nm = 0.0
            if torque_message is not None:
                follower_torque, message_time_ns = torque_message
                feedback_age_ns = now_ns - message_time_ns
                feedback_age_ms = feedback_age_ns / 1.0e6
                if not has_logged_first_feedback:
                    _debug_log(
                        pair_config,
                        "leader",
                        f"first valid follower torque sample age={feedback_age_ms:.2f} ms",
                    )
                    has_logged_first_feedback = True
                has_logged_missing_feedback = False
                if feedback_age_ns > pair_config.safety.input_timeout_ns:
                    _debug_log(
                        pair_config,
                        "leader",
                        "stale follower torque "
                        f"age={feedback_age_ms:.2f} ms "
                        f"timeout={pair_config.safety.input_timeout_ns / 1.0e6:.2f} ms",
                    )
                    raise RuntimeError("stale follower torque feedback")

                leader_velocity = np.asarray(robot_state.dq, dtype=np.float64)
                power_in = leader_velocity * follower_torque
                feedback_term = np.where(
                    power_in < 0.0,
                    -alpha * np.sign(leader_velocity) * np.abs(power_in),
                    0.0,
                )
                tau_desired = -follower_torque + feedback_term
            elif not has_logged_missing_feedback:
                _debug_log(pair_config, "leader", "waiting for initial follower torque sample")
                has_logged_missing_feedback = True

            tau_reference = np.asarray(robot_state.tau_J_d, dtype=np.float64)
            tau_command, torque_clip_nm = _limit_torque_rate(
                tau_desired,
                tau_reference,
                pair_config.safety.max_torque_rate_nm_s,
                duration_sec,
            )
            if pair_config.debug and torque_clip_nm > 0.0 and not has_logged_first_torque_clip:
                _debug_log(
                    pair_config,
                    "leader",
                    f"torque rate limited on startup clip_max={torque_clip_nm:.3f} Nm "
                    f"desired_max={float(np.max(np.abs(tau_desired))):.3f} Nm "
                    f"reference_max={float(np.max(np.abs(tau_reference))):.3f} Nm",
                )
                has_logged_first_torque_clip = True

            if pair_config.debug and now_ns - last_debug_log_ns >= 1_000_000_000:
                tau_desired_max = float(np.max(np.abs(tau_desired)))
                tau_max = float(np.max(np.abs(tau_command)))
                _debug_log(
                    pair_config,
                    "leader",
                    f"loop_dt={duration_sec * 1.0e3:.2f} ms "
                    f"success_rate={float(robot_state.control_command_success_rate):.3f} "
                    f"tau_desired_max={tau_desired_max:.3f} Nm "
                    f"tau_cmd_max={tau_max:.3f} Nm "
                    f"tau_clip_max={torque_clip_nm:.3f} Nm "
                    f"feedback_age_ms={'none' if feedback_age_ms is None else f'{feedback_age_ms:.2f}'}",
                )
                last_debug_log_ns = now_ns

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
        has_logged_missing_position = False
        has_logged_first_position = False
        has_logged_first_torque_clip = False
        last_debug_log_ns = 0

        initial_state, _ = control.readOnce()
        q_goal = np.asarray(initial_state.q, dtype=np.float64)
        previous_input_q = q_goal.copy()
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
            position_age_ms: float | None = None
            latest_step_rad = 0.0
            if position_message is not None:
                leader_q, message_time_ns = position_message
                position_age_ns = now_ns - message_time_ns
                position_age_ms = position_age_ns / 1.0e6
                if not has_logged_first_position:
                    _debug_log(
                        pair_config,
                        "follower",
                        f"first valid leader position sample age={position_age_ms:.2f} ms",
                    )
                    has_logged_first_position = True
                has_logged_missing_position = False
                if position_age_ns > pair_config.safety.input_timeout_ns:
                    _debug_log(
                        pair_config,
                        "follower",
                        "stale leader position "
                        f"age={position_age_ms:.2f} ms "
                        f"timeout={pair_config.safety.input_timeout_ns / 1.0e6:.2f} ms",
                    )
                    raise RuntimeError("stale leader position command")
                if previous_input_q is not None:
                    delta_q = np.abs(leader_q - previous_input_q)
                    max_delta = float(np.max(delta_q))
                    latest_step_rad = max_delta
                    if max_delta > pair_config.safety.max_position_step_rad:
                        _debug_log(
                            pair_config,
                            "follower",
                            f"leader step too large max_delta={max_delta:.6f} rad "
                            f"limit={pair_config.safety.max_position_step_rad:.6f} rad",
                        )
                        raise RuntimeError(
                            f"leader target step {max_delta:.6f} rad exceeded "
                            f"{pair_config.safety.max_position_step_rad:.6f} rad"
                        )
                q_goal = leader_q
                previous_input_q = leader_q
            elif not has_logged_missing_position:
                _debug_log(pair_config, "follower", "waiting for initial leader position sample")
                has_logged_missing_position = True

            q = np.asarray(robot_state.q, dtype=np.float64)
            dq = np.asarray(robot_state.dq, dtype=np.float64)
            dq_filtered = (1.0 - velocity_filter_alpha) * dq_filtered + velocity_filter_alpha * dq
            tau_desired = k_gains * (q_goal - q) - d_gains * dq_filtered
            tau_desired_max = float(np.max(np.abs(tau_desired)))
            tau_reference = np.asarray(robot_state.tau_J_d, dtype=np.float64)
            tau_command, torque_clip_nm = _limit_torque_rate(
                tau_desired,
                tau_reference,
                pair_config.safety.max_torque_rate_nm_s,
                duration_sec,
            )
            if pair_config.debug and torque_clip_nm > 0.0 and not has_logged_first_torque_clip:
                _debug_log(
                    pair_config,
                    "follower",
                    f"torque rate limited on startup clip_max={torque_clip_nm:.3f} Nm "
                    f"desired_max={tau_desired_max:.3f} Nm "
                    f"reference_max={float(np.max(np.abs(tau_reference))):.3f} Nm "
                    f"q_error_max={float(np.max(np.abs(q_goal - q))):.4f} rad",
                )
                has_logged_first_torque_clip = True

            if pair_config.debug and now_ns - last_debug_log_ns >= 1_000_000_000:
                q_error_max = float(np.max(np.abs(q_goal - q)))
                tau_max = float(np.max(np.abs(tau_command)))
                _debug_log(
                    pair_config,
                    "follower",
                    f"loop_dt={duration_sec * 1.0e3:.2f} ms "
                    f"success_rate={float(robot_state.control_command_success_rate):.3f} "
                    f"pos_age_ms={'none' if position_age_ms is None else f'{position_age_ms:.2f}'} "
                    f"q_error_max={q_error_max:.4f} rad "
                    f"leader_step_max={latest_step_rad:.6f} rad "
                    f"tau_desired_max={tau_desired_max:.3f} Nm "
                    f"tau_cmd_max={tau_max:.3f} Nm "
                    f"tau_clip_max={torque_clip_nm:.3f} Nm",
                )
                last_debug_log_ns = now_ns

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
