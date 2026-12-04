"""Structured configuration dataclasses for PropelLeg V4 tasks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PhysicsCfg:
    num_envs: int = 8192
    episode_seconds: float = 20.0
    integrator_dt: float = 0.0005
    motor_dt: float = 0.005
    decimation: int = 2
    solver_position_iterations: int = 64
    solver_velocity_iterations: int = 8
    hip_armature: float = 5e-4
    wheel_armature: float = 1e-3
    self_collisions: bool = False
    initial_root_z: float = 0.120
    initial_pitch_range_deg: float = 0.0
    initial_velocity_range: float = 0.0
    initial_angular_velocity_range: float = 0.0

    @property
    def policy_dt(self) -> float:
        return self.motor_dt * self.decimation


@dataclass
class ActuatorCfg:
    hip_kp: float = 8.0
    hip_kd: float = 0.1
    wheel_kd: float = 0.15
    position_scale: float = 0.5
    velocity_scale: float = 10.0
    clip_actions: float = 100.0
    # Extension hooks (disabled by default for v1 plane)
    enable_sysid_model: bool = False
    velocity_lpf_alpha: float = 1.0
    rotors_enabled: bool = False


@dataclass
class ObsCfg:
    obs_dim: int = 32
    history_frames: int = 5
    action_dim: int = 8
    clip_observations: float = 100.0
    observation_noise: bool = True
    noise_scale: float = 1.0


@dataclass
class CommandCfg:
    vx_range: tuple[float, float] = (-1.5, 1.5)
    yaw_range: tuple[float, float] = (-2.0, 2.0)
    height_range: tuple[float, float] = (0.09, 0.15)
    default_height: float = 0.12
    resampling_seconds: float = 5.0
    standing_command_probability: float = 0.0


@dataclass
class RandomizationCfg:
    enabled: bool = True
    base_mass_scale: tuple[float, float] = (1.0, 1.0)
    base_mass_offset_kg: tuple[float, float] = (-0.1, 0.2)
    inertia_scale: tuple[float, float] = (0.8, 1.2)
    inertia_scales_mass: bool = True
    com_range: float = 0.01
    friction_range: tuple[float, float] = (0.1, 2.0)
    restitution_range: tuple[float, float] = (0.0, 0.5)
    gain_scale: tuple[float, float] = (0.9, 1.1)
    torque_scale: tuple[float, float] = (0.9, 1.1)
    default_angle_range: float = 0.0
    wheel_velocity_scale: tuple[float, float] = (0.99, 1.01)
    wheel_extra_delay_ms: tuple[int, int] = (0, 0)
    random_action_delay: bool = True
    action_delay_ms: tuple[float, float] = (0.0, 10.0)
    pushes: bool = True
    push_interval: float = 7.0
    push_velocity: float = 0.3


@dataclass
class RewardCfg:
    linear_tracking_sigma: float = 0.5
    linear_tracking_sharp_sigma: float = 0.14
    linear_tracking_enhance_denominator: float = 2.5
    angular_tracking_sigma: float = 0.5
    base_height_sigma_sq: float = 0.001
    lin_vel_z_clip: float = 2.0
    ang_vel_xy_clip: float = 20.0
    penalized_contact_threshold: float = 0.1
    scales: dict[str, float] = field(
        default_factory=lambda: {
            "tracking_lin_vel": 1.0,
            "tracking_lin_vel_sharp": 1.0,
            "tracking_lin_vel_enhance": 1.0,
            "tracking_ang_vel": 1.0,
            "base_height": 1.0,
            "nominal_state": -3.0,
            "lin_vel_z": -1.0,
            "ang_vel_xy": -0.07,
            "orientation": -4.0,
            "dof_vel": -5e-5,
            "dof_acc": -2.7e-7,
            "torques": -1e-4,
            "action_rate": -0.04,
            "action_smooth": -0.04,
            "collision": -0.5,
            "dof_pos_limits": -1.0,
        }
    )


@dataclass
class TerminationCfg:
    tilt_upright_threshold: float = 0.5
    tilt_termination_seconds: float = 0.3
    penalized_contact_bodies: tuple[str, ...] = (
        "base_link",
        "left_upper_a",
        "left_upper_b",
        "left_lower_a",
        "left_lower_b",
        "right_upper_a",
        "right_upper_b",
        "right_lower_a",
        "right_lower_b",
    )
    selected_contact_threshold: float = 1.0
    selected_contact_seconds: float = 1.0
    rotor_collision_threshold: float = 0.7
    closure_termination_m: float = 0.0015


@dataclass
class TrainCfg:
    horizon: int = 24
    max_iterations: int = 10000
    save_interval: int = 200
    actor_hidden: tuple[int, ...] = (128, 64, 32)
    critic_hidden: tuple[int, ...] = (512, 256, 128)
    encoder_hidden: tuple[int, ...] = (128, 64)
    vel_dim: int = 3
    latent_dim: int = 0
    obs_normalization: bool = True
    initial_std: float = 0.6
    learning_rate: float = 1e-3
    encoder_learning_rate: float = 1e-3
    learning_epochs: int = 5
    mini_batches: int = 4
    entropy_coef: float = 0.01
    desired_kl: float = 0.008
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    max_grad_norm: float = 1.0
    seed: int = 1


@dataclass
class BaseTaskCfg:
    name: str = "plane"
    physics: PhysicsCfg = field(default_factory=PhysicsCfg)
    actuator: ActuatorCfg = field(default_factory=ActuatorCfg)
    obs: ObsCfg = field(default_factory=ObsCfg)
    commands: CommandCfg = field(default_factory=CommandCfg)
    randomization: RandomizationCfg = field(default_factory=RandomizationCfg)
    rewards: RewardCfg = field(default_factory=RewardCfg)
    terminations: TerminationCfg = field(default_factory=TerminationCfg)
    training: TrainCfg = field(default_factory=TrainCfg)


def _restore_dataclass(cls, values: dict):
    defaults = cls()
    kwargs = {}
    for key, val in values.items():
        if not hasattr(defaults, key):
            continue
        default_val = getattr(defaults, key)
        if isinstance(default_val, tuple) and isinstance(val, list):
            kwargs[key] = tuple(val)
        else:
            kwargs[key] = val
    return cls(**kwargs)


def task_from_dict(data: dict) -> BaseTaskCfg:
    """Reconstruct `BaseTaskCfg` from a serialized `config.json` or checkpoint dict."""
    return BaseTaskCfg(
        name=str(data.get("name", "plane")),
        physics=_restore_dataclass(PhysicsCfg, data.get("physics", {})),
        actuator=_restore_dataclass(ActuatorCfg, data.get("actuator", {})),
        obs=_restore_dataclass(ObsCfg, data.get("obs", {})),
        commands=_restore_dataclass(CommandCfg, data.get("commands", {})),
        randomization=_restore_dataclass(RandomizationCfg, data.get("randomization", {})),
        rewards=_restore_dataclass(RewardCfg, data.get("rewards", {})),
        terminations=_restore_dataclass(TerminationCfg, data.get("terminations", {})),
        training=_restore_dataclass(TrainCfg, data.get("training", {})),
    )

