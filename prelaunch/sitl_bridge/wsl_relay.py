"""Run one local ArduCopter SITL instance and relay its datagrams over stdio."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def relay(physics, mavlink, process):
    mav_peer = None
    deadline = time.monotonic() + 30
    while True:
        try:
            pwm, sim_peer = physics.recvfrom(512)
        except TimeoutError:
            if process.poll() is not None:
                raise RuntimeError(f"SITL exited with code {process.returncode}")
            if time.monotonic() > deadline:
                raise RuntimeError("Timed out waiting for SITL's JSON servo frames")
            continue

        messages = []
        while True:
            try:
                packet, mav_peer = mavlink.recvfrom(8192)
            except BlockingIOError:
                break
            messages.append(packet.hex())
        print(json.dumps({"pwm": pwm.hex(), "mavlink": messages}), flush=True)

        line = sys.stdin.readline()
        if not line:
            return
        reply = json.loads(line)
        if reply is None:
            return
        if reply["mavlink"] and mav_peer is not None:
            mavlink.sendto(bytes.fromhex(reply["mavlink"]), mav_peer)
        physics.sendto(reply["state"].encode("ascii"), sim_peer)
        deadline = time.monotonic() + 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--defaults", required=True)
    args = parser.parse_args()
    with (
        TemporaryDirectory(prefix="xh1-sitl-") as workdir,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as physics,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as mavlink,
        open(Path(workdir) / "sitl.log", "w+b") as log,
    ):
        physics.bind(("127.0.0.1", 0))
        mavlink.bind(("127.0.0.1", 0))
        physics.settimeout(0.5)
        mavlink.setblocking(False)
        command = [
            str(args.binary),
            "--model", "JSON:127.0.0.1",
            "--rate", "1200",
            "--sim-port-out", str(physics.getsockname()[1]),
            "--serial0", f"udpclient:127.0.0.1:{mavlink.getsockname()[1]}",
            "--serial1", "none",
            "--serial2", "none",
            "--home", "47.397742,8.545594,488,0",
            "--defaults", args.defaults,
        ]
        process = subprocess.Popen(command, cwd=workdir, stdout=log, stderr=subprocess.STDOUT)
        try:
            relay(physics, mavlink, process)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.seek(max(0, log.seek(0, 2) - 6000))
            sys.stderr.write(log.read().decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
