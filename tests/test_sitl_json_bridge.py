import json
import struct
import unittest

import mujoco
import numpy as np

from envs.xh1_aviary import XH1Aviary
from prelaunch.sitl_bridge.json_bridge import JsonBridge, ServoFrame


class SitlJsonTests(unittest.TestCase):
    def setUp(self):
        self.env = XH1Aviary()
        self.env.reset()
        self.bridge = JsonBridge(self.env)
        self.addCleanup(self.env.close)

    def test_servo_layout_and_quad_x_channel_order(self):
        for channels, magic in ((16, 18458), (32, 29569)):
            with self.subTest(channels=channels):
                data = struct.pack(f"<HHI{channels}H", magic, 400, 42,
                                   1000, 1200, 1300, 1600, *([2000] * (channels - 4)))
                frame = ServoFrame.decode(data)
                self.assertEqual((frame.rate, frame.count), (400, 42))
                np.testing.assert_allclose(frame.thrust_fractions(), [0, .3, .6, .2])
                with self.assertRaises(ValueError):
                    ServoFrame.decode(data[:-2])

    def test_json_units_and_axes_at_level(self):
        self.env.reset(options={"position": [-1, .2, .8]})
        self.env.data.qvel[:3] = [-2, 3, 4]
        mujoco.mj_forward(self.env.model, self.env.data)
        wire = self.bridge.encode_state()
        self.assertTrue(wire.startswith("\n") and wire.endswith("\n"))
        state = json.loads(wire)
        np.testing.assert_allclose(state["position"], [1, .2, -.3], atol=1e-12)
        np.testing.assert_allclose(state["velocity"], [2, 3, -4], atol=1e-12)
        self.assertAlmostEqual(abs(state["quaternion"][0]), 1)
        np.testing.assert_allclose(state["quaternion"][1:], [0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(state["imu"]["accel_body"], self.env._sensor("imu_accel"))

    def test_lockstep_uses_reported_dt_without_advancing_duplicate(self):
        frame = ServoFrame(400, 15, (1500,) * 16)
        state, info = self.bridge.exchange(frame)
        self.assertAlmostEqual(json.loads(state)["timestamp"], 1 / 400)
        self.assertLessEqual(self.env.model.opt.timestep, .001)
        self.assertTrue(np.all(info["motor_thrust"] > 0))
        self.assertEqual(self.bridge.exchange(frame), (state, None))
        self.assertEqual(self.env.step_count, 1)
        next_state, _ = self.bridge.exchange(ServoFrame(401, 16, (1500,) * 16))
        self.assertAlmostEqual(json.loads(next_state)["timestamp"], 1 / 400 + 1 / 401)
        with self.assertRaises(RuntimeError):
            self.bridge.exchange(ServoFrame(401, 18, (1500,) * 16))
