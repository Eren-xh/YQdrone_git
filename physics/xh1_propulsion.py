"""Physical response of four ESCs and rotors to already-mixed commands."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PropulsionConfig:
    mass: float = 0.200
    gravity: float = 9.81
    # 1202.5 / 11500 KV on 2S, with 2-inch tri-blades. Speed and coefficients
    # are simulation estimates pending a thrust/RPM/torque bench test.
    kf: float = 2.674e-8                 # N/(rad/s)^2
    km: float = 6.794e-11                # N m/(rad/s)^2
    max_rpm: float = 57_500.0
    motor_time_constant: float = 0.025   # s
    spin_directions: tuple[float, ...] = (1.0, -1.0, -1.0, 1.0)

    def __post_init__(self):
        if min(self.mass, self.gravity, self.kf, self.max_rpm, self.motor_time_constant) <= 0 or self.km < 0:
            raise ValueError("invalid rotor parameters")
        if len(self.spin_directions) != 4 or any(abs(sign) != 1 for sign in self.spin_directions):
            raise ValueError("four rotor spin signs are required")

    @property
    def max_motor_thrust(self):
        return self.kf * (self.max_rpm * 2 * np.pi / 60) ** 2

    @property
    def max_total_thrust(self):
        return 4 * self.max_motor_thrust


@dataclass
class PropulsionOutput:
    motor_thrust: np.ndarray
    reaction_torque: np.ndarray
    motor_rpm: np.ndarray
    desired_motor_rpm: np.ndarray


class XH1Propulsion:
    def __init__(self, config: PropulsionConfig | None = None):
        self.config = config or PropulsionConfig()
        self.motor_rpm = np.zeros(4)

    def reset(self):
        self.motor_rpm.fill(0.0)

    def update(self, thrust_fraction: np.ndarray, dt: float) -> PropulsionOutput:
        # Baseline ESC calibration: PWM fraction is target steady-state thrust
        # fraction. RPM, the physical state, follows a first-order response.
        config = self.config
        target_rpm = config.max_rpm * np.sqrt(thrust_fraction)
        self.motor_rpm += -np.expm1(-dt / config.motor_time_constant) * (target_rpm - self.motor_rpm)
        omega_sq = np.square(self.motor_rpm * (2 * np.pi / 60))
        return PropulsionOutput(
            config.kf * omega_sq,
            config.km * omega_sq * config.spin_directions,
            self.motor_rpm.copy(),
            target_rpm,
        )
