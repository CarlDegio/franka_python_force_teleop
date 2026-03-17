from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

NUM_JOINTS = 7
NUM_WRENCH = 6

DEFAULT_ALPHA = [3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0]
DEFAULT_K_GAINS = [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]
DEFAULT_D_GAINS = [30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0]
DEFAULT_UPPER_TORQUE_THRESHOLDS = [85.0, 85.0, 85.0, 85.0, 11.0, 11.0, 11.0]
DEFAULT_LOWER_TORQUE_THRESHOLDS = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
DEFAULT_UPPER_FORCE_THRESHOLDS = [85.0, 85.0, 85.0, 85.0, 11.0, 11.0]
DEFAULT_LOWER_FORCE_THRESHOLDS = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]


@dataclass(frozen=True)
class RobotEndpointConfig:
    robot_ip: str
    realtime_config: str = "enforce"


@dataclass(frozen=True)
class CollisionConfig:
    lower_torque_thresholds: list[float]
    upper_torque_thresholds: list[float]
    lower_force_thresholds: list[float]
    upper_force_thresholds: list[float]


@dataclass(frozen=True)
class TeleopControlConfig:
    alpha: list[float]
    k_gains: list[float]
    d_gains: list[float]
    velocity_filter_alpha: float


@dataclass(frozen=True)
class GripperConfig:
    enabled: bool
    poll_rate_hz: float
    move_speed: float
    grasp_force: float
    grasp_width: float
    close_mode: str
    grasp_epsilon_inner: float
    grasp_epsilon_outer_scale: float
    relative_grasping_threshold: float
    relative_opening_threshold: float
    startup_cycle_enabled: bool
    startup_cycle_mode: str
    startup_cycle_close_width: float
    startup_settle_time_sec: float
    home_on_startup: bool


@dataclass(frozen=True)
class SafetyConfig:
    input_timeout_ns: int
    max_control_period_sec: float
    max_position_step_rad: float
    max_torque_rate_nm_s: float
    min_command_success_rate: float
    max_low_success_rate_cycles: int
    startup_alignment_enabled: bool
    startup_alignment_rate_hz: float
    startup_max_joint_velocity_rad_s: float
    startup_timeout_sec: float
    startup_goal_tolerance_rad: float
    startup_settle_time_sec: float
    automatic_error_recovery: bool


@dataclass(frozen=True)
class PairConfig:
    namespace: str
    debug: bool
    leader: RobotEndpointConfig
    follower: RobotEndpointConfig
    collision: CollisionConfig
    control: TeleopControlConfig
    gripper: GripperConfig
    safety: SafetyConfig


@dataclass(frozen=True)
class TeleopConfig:
    pairs: list[PairConfig]


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _as_list(config: dict[str, Any], *keys: str, default: list[float], size: int) -> list[float]:
    for key in keys:
        if key in config:
            values = [float(value) for value in config[key]]
            if len(values) != size:
                raise ValueError(f"'{key}' must contain {size} values, got {len(values)}")
            return values
    return list(default)


def _as_float(config: dict[str, Any], key: str, default: float) -> float:
    if key not in config:
        return default
    return float(config[key])


def _as_int(config: dict[str, Any], key: str, default: int) -> int:
    if key not in config:
        return default
    return int(config[key])


def _as_bool(config: dict[str, Any], key: str, default: bool) -> bool:
    if key not in config:
        return default
    return bool(config[key])


def _resolve_endpoint(config: dict[str, Any]) -> RobotEndpointConfig:
    robot_ip = config.get("robot_ip")
    if not robot_ip:
        raise ValueError("Each leader/follower entry must define 'robot_ip'")
    return RobotEndpointConfig(
        robot_ip=str(robot_ip),
        realtime_config=str(config.get("realtime_config", "enforce")).lower(),
    )


def _resolve_collision(config: dict[str, Any]) -> CollisionConfig:
    return CollisionConfig(
        lower_torque_thresholds=_as_list(
            config,
            "lower_torque_thresholds",
            "lower_torque_thresholds_nominal",
            default=DEFAULT_LOWER_TORQUE_THRESHOLDS,
            size=NUM_JOINTS,
        ),
        upper_torque_thresholds=_as_list(
            config,
            "upper_torque_thresholds",
            "upper_torque_thresholds_nominal",
            default=DEFAULT_UPPER_TORQUE_THRESHOLDS,
            size=NUM_JOINTS,
        ),
        lower_force_thresholds=_as_list(
            config,
            "lower_force_thresholds",
            "lower_force_thresholds_nominal",
            default=DEFAULT_LOWER_FORCE_THRESHOLDS,
            size=NUM_WRENCH,
        ),
        upper_force_thresholds=_as_list(
            config,
            "upper_force_thresholds",
            "upper_force_thresholds_nominal",
            default=DEFAULT_UPPER_FORCE_THRESHOLDS,
            size=NUM_WRENCH,
        ),
    )


def _resolve_control(config: dict[str, Any]) -> TeleopControlConfig:
    return TeleopControlConfig(
        alpha=_as_list(config, "alpha", default=DEFAULT_ALPHA, size=NUM_JOINTS),
        k_gains=_as_list(config, "k_gains", default=DEFAULT_K_GAINS, size=NUM_JOINTS),
        d_gains=_as_list(config, "d_gains", default=DEFAULT_D_GAINS, size=NUM_JOINTS),
        velocity_filter_alpha=_as_float(config, "velocity_filter_alpha", 0.99),
    )


def _resolve_gripper(config: dict[str, Any]) -> GripperConfig:
    return GripperConfig(
        enabled=_as_bool(config, "load_gripper", False),
        poll_rate_hz=_as_float(config, "gripper_poll_rate_hz", 1.0),
        move_speed=_as_float(config, "gripper_move_speed", 0.1),
        grasp_force=_as_float(config, "gripper_grasp_force", 1.0),
        grasp_width=_as_float(config, "gripper_grasp_width", 0.0),
        close_mode=str(config.get("gripper_close_mode", "grasp")).lower(),
        grasp_epsilon_inner=_as_float(config, "gripper_grasp_epsilon_inner", 0.001),
        grasp_epsilon_outer_scale=_as_float(config, "gripper_grasp_epsilon_outer_scale", 100.0),
        relative_grasping_threshold=_as_float(config, "gripper_relative_grasping_threshold", 0.5),
        relative_opening_threshold=_as_float(config, "gripper_relative_opening_threshold", 0.6),
        startup_cycle_enabled=_as_bool(config, "gripper_startup_cycle_enabled", True),
        startup_cycle_mode=str(config.get("gripper_startup_cycle_mode", "move")).lower(),
        startup_cycle_close_width=_as_float(config, "gripper_startup_cycle_close_width", 0.01),
        startup_settle_time_sec=_as_float(config, "gripper_startup_settle_time_sec", 0.5),
        home_on_startup=_as_bool(config, "gripper_home_on_startup", True),
    )


def _resolve_safety(config: dict[str, Any]) -> SafetyConfig:
    return SafetyConfig(
        input_timeout_ns=_as_int(config, "input_topic_timeout", 2_500_000),
        max_control_period_sec=_as_float(config, "max_control_period_sec", 0.003),
        max_position_step_rad=_as_float(config, "max_position_step_rad", 0.01),
        max_torque_rate_nm_s=_as_float(config, "max_torque_rate_nm_s", 200.0),
        min_command_success_rate=_as_float(config, "min_command_success_rate", 0.9),
        max_low_success_rate_cycles=_as_int(config, "max_low_success_rate_cycles", 20),
        startup_alignment_enabled=_as_bool(config, "startup_alignment_enabled", True),
        startup_alignment_rate_hz=_as_float(config, "startup_alignment_rate_hz", 50.0),
        startup_max_joint_velocity_rad_s=_as_float(
            config,
            "startup_max_joint_velocity_rad_s",
            0.05,
        ),
        startup_timeout_sec=_as_float(config, "startup_timeout_sec", 20.0),
        startup_goal_tolerance_rad=_as_float(config, "startup_goal_tolerance_rad", 0.01),
        startup_settle_time_sec=_as_float(config, "startup_settle_time_sec", 0.5),
        automatic_error_recovery=_as_bool(config, "automatic_error_recovery", True),
    )


def load_config(path: str | Path) -> TeleopConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}

    pair_entries = raw_config.get("pairs")
    if not pair_entries:
        raise ValueError("Config must define a non-empty 'pairs' list")

    base_config = {key: value for key, value in raw_config.items() if key != "pairs"}

    pairs: list[PairConfig] = []
    for pair_entry in pair_entries:
        if "leader" not in pair_entry or "follower" not in pair_entry:
            raise ValueError("Each pair must include both 'leader' and 'follower' sections")
        namespace = str(pair_entry.get("namespace", "pair")).strip()
        if not namespace:
            raise ValueError("Each pair must define a non-empty 'namespace'")

        merged_pair = _merge(base_config, pair_entry)
        leader_config = _merge(merged_pair, merged_pair["leader"])
        follower_config = _merge(merged_pair, merged_pair["follower"])

        pairs.append(
            PairConfig(
                namespace=namespace,
                debug=_as_bool(merged_pair, "debug", False),
                leader=_resolve_endpoint(leader_config),
                follower=_resolve_endpoint(follower_config),
                collision=_resolve_collision(merged_pair),
                control=_resolve_control(merged_pair),
                gripper=_resolve_gripper(merged_pair),
                safety=_resolve_safety(merged_pair),
            )
        )

    return TeleopConfig(pairs=pairs)
