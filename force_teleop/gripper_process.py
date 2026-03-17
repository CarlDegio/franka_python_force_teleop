from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass

from .config import PairConfig
from .pylibfranka_import import load_pylibfranka


@dataclass(frozen=True)
class GripperFaultEvent:
    pair_namespace: str
    side: str
    message: str


def _log(namespace: str, message: str) -> None:
    print(f"[{namespace}:gripper] {message}", flush=True)


def _debug_log(pair_config: PairConfig, message: str) -> None:
    if not pair_config.debug:
        return
    _log(pair_config.namespace, f"DEBUG: {message}")


def _queue_fault(
    fault_queue: mp.Queue,
    pair_config: PairConfig,
    message: str,
) -> None:
    try:
        fault_queue.put_nowait(GripperFaultEvent(pair_config.namespace, "gripper", message))
    except queue.Full:
        pass
    _log(pair_config.namespace, f"FAULT: {message}")


def _read_max_width(gripper) -> float:
    state = gripper.read_once()
    return max(float(state.width), float(state.max_width))


def _open_gripper(gripper, width: float, speed: float) -> bool:
    return bool(gripper.move(width, speed))


def _grasp_gripper(pair_config: PairConfig, gripper, max_width: float) -> bool:
    gripper_config = pair_config.gripper
    epsilon_outer = max_width * gripper_config.grasp_epsilon_outer_scale
    return bool(
        gripper.grasp(
            max(gripper_config.grasp_width, 0.0),
            gripper_config.move_speed,
            gripper_config.grasp_force,
            gripper_config.grasp_epsilon_inner,
            epsilon_outer,
        )
    )


def _close_gripper(pair_config: PairConfig, gripper, width: float, max_width: float) -> bool:
    if pair_config.gripper.close_mode == "move":
        return bool(gripper.move(width, pair_config.gripper.move_speed))
    return _grasp_gripper(pair_config, gripper, max_width)


def _startup_close_gripper(pair_config: PairConfig, gripper, width: float, max_width: float) -> bool:
    if pair_config.gripper.startup_cycle_mode == "grasp":
        return _grasp_gripper(pair_config, gripper, max_width)
    return bool(gripper.move(width, pair_config.gripper.move_speed))


def _perform_startup_cycle(pair_config: PairConfig, leader_gripper, follower_gripper) -> float:
    gripper_config = pair_config.gripper
    if gripper_config.home_on_startup:
        _log(pair_config.namespace, "follower homing started")
        if not bool(follower_gripper.homing()):
            raise RuntimeError("follower homing returned false")
        _log(pair_config.namespace, "follower homing completed")

    max_width = min(_read_max_width(leader_gripper), _read_max_width(follower_gripper))
    if max_width <= 0.0:
        raise RuntimeError("invalid gripper max width")

    _log(pair_config.namespace, f"opening follower gripper to {max_width:.4f} m")
    if not _open_gripper(follower_gripper, max_width, gripper_config.move_speed):
        raise RuntimeError("failed to open follower gripper to maximum width")

    time.sleep(gripper_config.startup_settle_time_sec)

    if gripper_config.startup_cycle_enabled:
        close_width = min(max(gripper_config.startup_cycle_close_width, 0.0), max_width)
        _log(
            pair_config.namespace,
            f"startup cycle closing follower gripper "
            f"(mode={gripper_config.startup_cycle_mode}, width={close_width:.4f} m)",
        )
        if not _startup_close_gripper(
            pair_config,
            follower_gripper,
            close_width,
            max_width,
        ):
            raise RuntimeError("failed to close follower gripper during startup cycle")
        time.sleep(gripper_config.startup_settle_time_sec)

        _log(pair_config.namespace, f"startup cycle reopening follower gripper to {max_width:.4f} m")
        if not _open_gripper(follower_gripper, max_width, gripper_config.move_speed):
            raise RuntimeError("failed to reopen follower gripper during startup cycle")
        time.sleep(gripper_config.startup_settle_time_sec)

    return max_width


def gripper_process_main(
    pair_config: PairConfig,
    stop_event: mp.Event,
    fault_queue: mp.Queue,
    ready_event: mp.Event,
) -> None:
    franka = load_pylibfranka()
    leader_gripper = None
    follower_gripper = None
    try:
        if not pair_config.gripper.enabled:
            ready_event.set()
            return

        gripper_config = pair_config.gripper
        if gripper_config.poll_rate_hz <= 0.0:
            raise ValueError("gripper_poll_rate_hz must be positive")

        leader_gripper = franka.Gripper(pair_config.leader.robot_ip)
        follower_gripper = franka.Gripper(pair_config.follower.robot_ip)

        max_width = _perform_startup_cycle(pair_config, leader_gripper, follower_gripper)
        grasping_threshold = gripper_config.relative_grasping_threshold * max_width
        opening_threshold = gripper_config.relative_opening_threshold * max_width
        grasping = False

        _log(
            pair_config.namespace,
            f"ready max_width={max_width:.4f} m "
            f"grasp_threshold={grasping_threshold:.4f} m "
            f"open_threshold={opening_threshold:.4f} m",
        )
        ready_event.set()

        period_sec = 1.0 / gripper_config.poll_rate_hz
        while not stop_event.is_set():
            leader_state = leader_gripper.read_once()
            leader_width = float(leader_state.width)

            if pair_config.debug:
                _debug_log(
                    pair_config,
                    f"leader_width={leader_width:.4f} m grasping={grasping}",
                )

            if leader_width < grasping_threshold and not grasping:
                _log(
                    pair_config.namespace,
                    f"leader gripper closed beyond threshold, close follower "
                    f"(mode={gripper_config.close_mode})",
                )
                if _close_gripper(
                    pair_config,
                    follower_gripper,
                    gripper_config.grasp_width,
                    max_width,
                ):
                    grasping = True
                else:
                    raise RuntimeError("follower gripper close command failed")
            elif leader_width > opening_threshold and grasping:
                _log(pair_config.namespace, "leader gripper reopened beyond threshold, open follower")
                if _open_gripper(follower_gripper, max_width, gripper_config.move_speed):
                    grasping = False
                else:
                    raise RuntimeError("follower gripper open command failed")

            stop_event.wait(period_sec)

    except Exception as exc:  # noqa: BLE001
        _queue_fault(fault_queue, pair_config, str(exc))
        ready_event.set()
        stop_event.set()
    finally:
        if follower_gripper is not None:
            try:
                follower_gripper.stop()
            except Exception:  # noqa: BLE001
                pass
        if leader_gripper is not None:
            try:
                leader_gripper.stop()
            except Exception:  # noqa: BLE001
                pass
        _log(pair_config.namespace, "Process exiting")
