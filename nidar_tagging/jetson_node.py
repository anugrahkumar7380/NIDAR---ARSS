#!/usr/bin/env python3
"""
Jetson onboard node: MLX90640 thermal streaming + on-demand snapshot server.

  - Publishes every thermal frame (32x24 float32, deg C) to the GCS  (ZMQ PUB, port 5555)
  - Answers "snapshot" requests with: RGB JPEG + latest thermal frame + position (ZMQ REP, port 5556)
  - Detection is NOT done here; the GCS does it.

Install on the Jetson:
    pip install pyzmq numpy opencv-python adafruit-circuitpython-mlx90640 Adafruit-Blinka
    pip install pymavlink            # optional, only if you want position from the flight controller

Run:
    python3 jetson_node.py --cam 0 --mavlink udp:127.0.0.1:14550
"""
import argparse
import json
import threading
import time

import cv2
import numpy as np
import zmq

import board
import busio
import adafruit_mlx90640


# ----------------------------------------------------------------- position ---
class PositionReader(threading.Thread):
    """Reads position from the flight controller over MAVLink (optional)."""

    def __init__(self, conn_str):
        super().__init__(daemon=True)
        self.conn_str = conn_str
        self.data = {"lat": None, "lon": None, "alt_rel_m": None, "heading_deg": None,
                     "local_x": None, "local_y": None, "local_z": None}

    def run(self):
        if not self.conn_str:
            return
        try:
            from pymavlink import mavutil
            m = mavutil.mavlink_connection(self.conn_str)
            m.wait_heartbeat(timeout=10)
        except Exception as e:  # noqa
            print("[pos] MAVLink unavailable:", e)
            return
        while True:
            msg = m.recv_match(type=["GLOBAL_POSITION_INT", "LOCAL_POSITION_NED"],
                               blocking=True, timeout=2)
            if msg is None:
                continue
            if msg.get_type() == "GLOBAL_POSITION_INT":
                self.data["lat"] = msg.lat / 1e7
                self.data["lon"] = msg.lon / 1e7
                self.data["alt_rel_m"] = msg.relative_alt / 1000.0
                self.data["heading_deg"] = msg.hdg / 100.0 if msg.hdg != 65535 else None
            else:
                self.data["local_x"], self.data["local_y"] = msg.x, msg.y
                self.data["local_z"] = -msg.z  # NED -> height up


# ------------------------------------------------------------------ thermal ---
class ThermalStreamer(threading.Thread):
    def __init__(self, port, hz):
        super().__init__(daemon=True)
        i2c = busio.I2C(board.SCL, board.SDA, frequency=400000)
        self.mlx = adafruit_mlx90640.MLX90640(i2c)
        rates = {2: adafruit_mlx90640.RefreshRate.REFRESH_2_HZ,
                 4: adafruit_mlx90640.RefreshRate.REFRESH_4_HZ,
                 8: adafruit_mlx90640.RefreshRate.REFRESH_8_HZ}
        self.mlx.refresh_rate = rates.get(hz, adafruit_mlx90640.RefreshRate.REFRESH_8_HZ)
        self.sock = zmq.Context.instance().socket(zmq.PUB)
        self.sock.bind(f"tcp://*:{port}")
        self.lock = threading.Lock()
        self.latest = None       # (timestamp, 24x32 float32)
        self.seq = 0

    def run(self):
        buf = [0.0] * 768
        while True:
            try:
                self.mlx.getFrame(buf)
            except (ValueError, RuntimeError):
                continue  # occasional bad frame, skip it
            frame = np.array(buf, dtype=np.float32).reshape(24, 32)
            ts = time.time()
            with self.lock:
                self.latest = (ts, frame.copy())
            self.seq += 1
            self.sock.send_multipart([b"thermal",
                                      json.dumps({"ts": ts, "seq": self.seq}).encode(),
                                      frame.tobytes()])

    def get_latest(self):
        with self.lock:
            return self.latest


# ------------------------------------------------------------------- camera ---
def open_camera(cam):
    src = int(cam) if str(cam).isdigit() else cam   # int index, or a GStreamer string for CSI
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("[cam] WARNING: RGB camera not opened; snapshots will be thermal-only")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def grab_rgb_jpeg(cap):
    if cap is None:
        return b""
    for _ in range(4):          # flush stale buffered frames
        cap.grab()
    ok, img = cap.read()
    if not ok:
        return b""
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jpg.tobytes() if ok else b""


# --------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="0", help="camera index or GStreamer pipeline string")
    ap.add_argument("--hz", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--stream-port", type=int, default=5555)
    ap.add_argument("--cmd-port", type=int, default=5556)
    ap.add_argument("--mavlink", default="", help="e.g. udp:127.0.0.1:14550 or /dev/ttyACM0")
    ap.add_argument("--height-m", type=float, default=1.6, help="fallback height if no telemetry")
    args = ap.parse_args()

    pos = PositionReader(args.mavlink)
    pos.start()
    thermal = ThermalStreamer(args.stream_port, args.hz)
    thermal.start()
    cap = open_camera(args.cam)

    rep = zmq.Context.instance().socket(zmq.REP)
    rep.bind(f"tcp://*:{args.cmd_port}")
    print(f"[node] streaming thermal on :{args.stream_port}, commands on :{args.cmd_port}")

    while True:
        req = json.loads(rep.recv().decode())
        if req.get("cmd") != "snapshot":
            rep.send_multipart([json.dumps({"error": "unknown cmd"}).encode()])
            continue

        latest = thermal.get_latest()
        if latest is None:
            rep.send_multipart([json.dumps({"error": "no thermal frame yet"}).encode()])
            continue
        ts, frame = latest
        meta = {
            "cmd_id": req.get("id"),
            "thermal_ts": ts,
            "snapshot_ts": time.time(),
            "position": dict(pos.data),
            "fallback_height_m": args.height_m,
        }
        rep.send_multipart([json.dumps(meta).encode(), grab_rgb_jpeg(cap), frame.tobytes()])


if __name__ == "__main__":
    main()
