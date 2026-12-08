"""Run the XH1 MuJoCo / ArduCopter SITL pre-impact demonstration on Windows."""

import argparse
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread

import mujoco
import numpy as np

from envs.xh1_aviary import XH1Aviary
from prelaunch.ground_station.approach import ApproachStation
from prelaunch.sitl_bridge.json_bridge import JsonBridge, ServoFrame, WORLD_TO_NED


def start_relay(args):
    wsl = ["wsl.exe", "-d", args.distro, "--exec"]
    here = Path(__file__).resolve().parent

    def translate(path):
        return subprocess.check_output([*wsl, "wslpath", "-a", str(path)], text=True).strip()

    source = args.ardupilot_dir.rstrip("/")
    defaults = f"{source}/Tools/autotest/default_params/copter.parm,{translate(here / 'xh1_sitl.parm')}"
    return subprocess.Popen(
        [*wsl, "python3", "-u", translate(here / "wsl_relay.py"),
         "--binary", args.sitl_binary, "--defaults", defaults],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
    )


def run(args):
    env = XH1Aviary()
    start = env.armor_position.copy()
    start[0] += 0.80
    start[2] = 0.05
    env.reset(options={"position": start})
    for _ in range(env.sim_freq):
        mujoco.mj_step(env.model, env.data)
    # Establish SITL home at the settled ground pose before the first IMU reply.
    env.data.time = 0
    mujoco.mj_forward(env.model, env.data)
    bridge = JsonBridge(env)
    target_world = env.armor_position.copy()
    target_world[0] += args.clearance
    target = (WORLD_TO_NED @ (target_world - bridge.origin_world)).tolist()
    station = ApproachStation(target, -target[2])
    process = start_relay(args)
    received = Queue(maxsize=2)

    def read_frames():
        for line in process.stdout:
            received.put(line)
        received.put(None)

    Thread(target=read_frames, daemon=True).start()
    next_report = 0.0
    try:
        while env.data.time < args.timeout:
            try:
                line = received.get(timeout=35 if not env.step_count else 8)
            except Empty as error:
                raise RuntimeError("No servo frames from the WSL SITL relay") from error
            if line is None:
                raise RuntimeError(f"WSL SITL relay exited early (status {process.wait()})")
            packet = json.loads(line)
            frame = ServoFrame.decode(bytes.fromhex(packet["pwm"]))
            state, info = bridge.exchange(frame)
            position_command_was_sent = station.sent_position
            station.observe(packet["mavlink"])
            commands = station.commands(env.data.time)
            process.stdin.write(json.dumps({"state": state, "mavlink": commands.hex()}) + "\n")
            process.stdin.flush()
            if env.data.time >= next_report:
                position = ", ".join(f"{x:.3f}" for x in env.position)
                print(
                    f"t={env.data.time:.2f}s frames={env.step_count} rate={frame.rate}Hz "
                    f"PWM={frame.pwm[:4]} position=({position}) mode={station.mode} "
                    f"tilt={np.degrees(np.arccos(np.clip(env.gravity_body[2], -1, 1))):.1f}deg "
                    f"armed={station.armed} rel_alt={station.relative_alt}",
                    flush=True,
                )
                next_report = env.data.time + 2.0
            if info and info["impact"] and position_command_was_sent:
                position = np.round(info["position"], 3).tolist()
                velocity = np.round(info["velocity_world"], 3).tolist()
                print(
                    f"ARMOR_CONTACT t={env.data.time:.3f}s frames={env.step_count}"
                    f" force={info['impact_force']:.3f}N position={position}"
                    f" velocity_world={velocity} contacts={info['contacts']}",
                    flush=True,
                )
                return
        raise RuntimeError(
            f"No armor contact within {args.timeout:g}s of sim time "
            f"(mode={station.mode}, armed={station.armed}, takeoff={station.takeoff_accepted}, "
            f"target_sent={station.sent_position}, status={station.last_status!r})"
        )
    finally:
        try:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
        finally:
            process.stdout.close()
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distro", default="Ubuntu")
    parser.add_argument("--ardupilot-dir", default="/home/user/src/Drone")
    parser.add_argument("--sitl-binary", default="/home/user/venvs/xh1-sitl/bin/arducopter")
    parser.add_argument("--clearance", type=float, default=0.075, help="position target offset from plate center in m")
    parser.add_argument("--timeout", type=float, default=65.0, help="simulation time limit in seconds")
    args = parser.parse_args()
    if not 0 <= args.clearance < 0.80 or not 0 < args.timeout < float("inf"):
        parser.error("clearance must be in [0, 0.80) and timeout must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
