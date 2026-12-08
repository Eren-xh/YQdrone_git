"""Regression checks for diagnostic timing, persistence, and read-only serving.

Run from drone_xh1: python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from debug_dashboard import DashboardServer, TelemetryHub, json_safe


class RecorderTests(unittest.TestCase):
    def test_full_log_survives_memory_eviction_and_replays_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = TelemetryHub({"schema_version": 1}, log_root=directory, max_frames=2)
            for step in range(9):
                hub.publish({"step": step + 1, "episode": 1 if step < 4 else 2})
            hub.add_summary({"episode": 1, "recovered": False})
            hub.finish()
            self.assertEqual([f["sequence"] for f in hub.snapshot()["frames"]], [8, 9])
            records = [json.loads(line) for line in hub.log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(r["type"] == "frame" for r in records), 9)
            self.assertEqual(records[-1]["type"], "finished")
            replay = TelemetryHub.replay(hub.log_path)
            self.assertEqual([f["sequence"] for f in replay.snapshot()["frames"]], list(range(1, 10)))
            self.assertEqual({f["episode"] for f in replay.snapshot()["frames"]}, {1, 2})
            self.assertEqual(replay.summaries, hub.summaries)
            self.assertEqual(replay.status, "replay")

    def test_sensor_nonfinite_values_remain_valid_json(self):
        values = json_safe({"values": np.array([np.nan, np.inf, -np.inf, 1.0]), "flag": np.bool_(True)})
        self.assertEqual(json.loads(json.dumps(values, allow_nan=False)),
                         {"values": [None, None, None, 1.0], "flag": True})

    def test_http_incremental_polling_and_port_conflict(self):
        hub = TelemetryHub({"schema_version": 1})
        for step in range(1005):
            hub.publish({"step": step + 1})
        server = DashboardServer(hub, port=0)
        server.start()
        other = DashboardServer(hub, port=server.httpd.server_port)
        other.start()
        try:
            self.assertNotEqual(server.url, other.url)
            with urlopen(server.url + "api/state?after=0") as response:
                first = json.load(response)
            self.assertEqual(len(first["frames"]), 1000)
            with urlopen(server.url + "api/state?after=1000") as response:
                rest = json.load(response)
            self.assertEqual([f["sequence"] for f in rest["frames"]], [1001, 1002, 1003, 1004, 1005])
            with urlopen(server.url) as response:
                self.assertIn("PPO 实时调试", response.read().decode("utf-8"))
            with urlopen(server.url + "mixer") as response:
                self.assertIn("混控实验室", response.read().decode("utf-8"))
            for route, code in [("api/state?after=bad", 400), ("../drone_model/drone0.xml", 404)]:
                with self.assertRaises(HTTPError) as raised:
                    urlopen(server.url + route)
                self.assertEqual(raised.exception.code, code)
        finally:
            other.close()
            server.close()

if __name__ == "__main__":
    unittest.main()
