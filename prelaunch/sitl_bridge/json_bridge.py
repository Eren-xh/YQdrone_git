"""ArduPilot JSON servo frames and XH1 simulation state."""

from dataclasses import dataclass
import json
import struct

import mujoco
import numpy as np


SERVO_FRAMES = {18458: struct.Struct("<HHI16H"), 29569: struct.Struct("<HHI32H")}
# At XH1's level pose, nose is world -X and right is world +Y.
WORLD_TO_NED = np.diag([-1.0, 1.0, -1.0])
# ArduPilot Quad-X Motor1=FR, Motor2=RL, Motor3=FL, Motor4=RR.
SITE_PWM_INDICES = [0, 2, 3, 1]


@dataclass(frozen=True)
class ServoFrame:
    rate: int
    count: int
    pwm: tuple[int, ...]

    @classmethod
    def decode(cls, data: bytes):
        if len(data) < 2:
            raise ValueError("truncated SITL servo packet")
        layout = SERVO_FRAMES.get(int.from_bytes(data[:2], "little"))
        if layout is None or len(data) != layout.size:
            raise ValueError(f"unrecognized SITL servo packet ({len(data)} bytes)")
        _, rate, count, *pwm = layout.unpack(data)
        if not 1 <= rate <= 5000:
            raise ValueError(f"invalid SITL frame rate {rate}")
        return cls(rate, count, tuple(pwm))

    def thrust_fractions(self):
        pwm = np.asarray(self.pwm)[SITE_PWM_INDICES]
        return np.clip((pwm - 1000.0) / 1000.0, 0.0, 1.0)


class JsonBridge:
    def __init__(self, env):
        self.env = env
        self.origin_world = env.position.copy()
        self.last_count = None
        self.last_state = None

    def exchange(self, frame: ServoFrame):
        if frame.count == self.last_count:
            return self.last_state, None
        if self.last_count is not None and frame.count != (self.last_count + 1) % 2**32:
            raise RuntimeError(f"SITL frame counter jumped from {self.last_count} to {frame.count}")
        info = self.env.advance_motors(frame.thrust_fractions(), 1 / frame.rate)
        self.last_count = frame.count
        self.last_state = self.encode_state()
        return self.last_state, info

    def encode_state(self):
        env = self.env
        quat = np.empty(4)
        body_to_ned = WORLD_TO_NED @ env._body_to_world()
        mujoco.mju_mat2Quat(quat, body_to_ned.ravel())
        state = {
            "timestamp": env.data.time,
            "imu": {
                "gyro": env.angular_rate_body.tolist(),
                "accel_body": env._sensor("imu_accel").tolist(),
            },
            "position": (WORLD_TO_NED @ (env.position - self.origin_world)).tolist(),
            "quaternion": quat.tolist(),
            "velocity": (WORLD_TO_NED @ env.velocity_world).tolist(),
        }
        return "\n" + json.dumps(state, allow_nan=False, separators=(",", ":")) + "\n"
