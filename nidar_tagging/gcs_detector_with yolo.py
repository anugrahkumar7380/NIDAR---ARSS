#!/usr/bin/env python3
"""
GCS program: live thermal view -> trigger detection -> snapshot request ->
operator verification (human / dummy / false alarm) -> location tagging + log.

Install on the GCS laptop:
    pip install pyzmq numpy opencv-python scipy

Run:
    python3 gcs_detector.py --jetson 192.168.1.50

Keys:
    live view:        q = quit,  s = manual snapshot
    verification:     h = HUMAN,  d = DUMMY,  f = FALSE ALARM
"""
import argparse
import csv
import json
import math
import os
import time

import cv2
import numpy as np
import zmq
from scipy import ndimage

FOV_H_DEG, FOV_V_DEG = 55.0, 35.0     # MLX90640 BAA (55 x 35 deg)
W, H = 32, 24


# --------------------------------------------------------- RGB person check ---
def load_yolo(path):
    try:
        from ultralytics import YOLO
        return YOLO(path)
    except Exception as e:  # noqa
        print("[gcs] YOLO unavailable, continuing without RGB person check:", e)
        return None


def detect_persons(model, rgb, conf=0.25):
    """Return a list of (x0, y0, x1, y1, confidence) for 'person' detections in the RGB image."""
    if model is None or rgb is None:
        return []
    res = model.predict(rgb, classes=[0], conf=conf, verbose=False)[0]
    return [(*map(int, b.xyxy[0].tolist()), float(b.conf[0])) for b in res.boxes]


# ---------------------------------------------------------------- detection ---
class Detector:
    def __init__(self, delta_c, abs_min, abs_max, min_px, confirm, cooldown_s):
        self.delta_c, self.abs_min, self.abs_max = delta_c, abs_min, abs_max
        self.min_px, self.confirm, self.cooldown_s = min_px, confirm, cooldown_s
        self.streak = 0
        self.last_trigger = 0.0

    def analyse(self, img):
        """Return (list of blobs, background temp). Works on raw 24x32 data."""
        bg = float(np.median(img))
        mask = (img > bg + self.delta_c) & (img > self.abs_min) & (img < self.abs_max)
        mask = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
        labels, n = ndimage.label(mask)
        blobs = []
        for i in range(1, n + 1):
            ys, xs = np.where(labels == i)
            if len(ys) < self.min_px:
                continue
            vals = img[ys, xs]
            blobs.append({"cx": float(xs.mean()), "cy": float(ys.mean()), "px": int(len(ys)),
                          "t_max": float(vals.max()), "t_mean": float(vals.mean()),
                          "t_std": float(vals.std()),
                          "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))})
        blobs.sort(key=lambda b: b["px"], reverse=True)
        return blobs, bg

    def update(self, blobs):
        """True when a blob has persisted for `confirm` frames and cooldown has passed."""
        self.streak = self.streak + 1 if blobs else 0
        if self.streak >= self.confirm and time.time() - self.last_trigger > self.cooldown_s:
            self.last_trigger = time.time()
            self.streak = 0
            return True
        return False


def auto_hint(blob, bg, persons=None):
    """Rough hint only. The operator makes the final call from RGB + thermal.
    persons: None = RGB check not run, [] = run but nothing found, else list of boxes."""
    dt = blob["t_mean"] - bg
    warm = dt >= 4.0 and blob["t_std"] >= 0.6
    if persons is None:
        if warm:
            return "likely HUMAN (warm, uneven heat)"
        return "uncertain (weakly warm)" if dt >= 1.5 else "likely DUMMY / object (near ambient)"
    if persons and warm:
        return "HUMAN likely (person shape in RGB + body-warm)"
    if persons and not warm:
        return "DUMMY likely (person shape in RGB but NOT warm)"
    if warm:
        return "WARM but no person shape in RGB (lying/occluded? check manually)"
    return "no person shape, not warm (probably false alarm)"


# ----------------------------------------------------------------- location ---
def estimate_offset(blob, height_m):
    """Ground offset of the blob from the point directly below the drone.
    Assumes the camera looks straight down (nadir). Returns (right_m, forward_m)."""
    ax = (blob["cx"] - (W - 1) / 2) * (FOV_H_DEG / W)
    ay = ((H - 1) / 2 - blob["cy"]) * (FOV_V_DEG / H)
    return height_m * math.tan(math.radians(ax)), height_m * math.tan(math.radians(ay))


# -------------------------------------------------------------------- views ---
def colorize(img, scale=20, lo=None, hi=None):
    lo = np.min(img) if lo is None else lo
    hi = np.max(img) if hi is None else hi
    norm = np.clip((img - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    big = cv2.resize(norm, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)
    return cv2.applyColorMap(big, cv2.COLORMAP_INFERNO)


def draw_blobs(view, blobs, scale=20):
    for b in blobs:
        x0, y0, x1, y1 = b["bbox"]
        cv2.rectangle(view, (x0 * scale, y0 * scale), ((x1 + 1) * scale, (y1 + 1) * scale),
                      (0, 255, 0), 2)
        cv2.putText(view, f"{b['t_max']:.1f}C", (x0 * scale, max(12, y0 * scale - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return view


# ----------------------------------------------------------------- snapshot ---
def make_req_socket(ctx, host, port, timeout_ms):
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, timeout_ms)
    s.setsockopt(zmq.SNDTIMEO, timeout_ms)
    s.setsockopt(zmq.LINGER, 0)
    s.connect(f"tcp://{host}:{port}")
    return s


def request_snapshot(ctx, host, port, timeout_ms=5000):
    s = make_req_socket(ctx, host, port, timeout_ms)
    try:
        s.send(json.dumps({"cmd": "snapshot", "id": int(time.time() * 1000)}).encode())
        parts = s.recv_multipart()
    except zmq.Again:
        print("[gcs] snapshot request timed out")
        return None
    finally:
        s.close()
    meta = json.loads(parts[0].decode())
    if "error" in meta:
        print("[gcs] snapshot error:", meta["error"])
        return None
    rgb = cv2.imdecode(np.frombuffer(parts[1], np.uint8), cv2.IMREAD_COLOR) if parts[1] else None
    thermal = np.frombuffer(parts[2], dtype=np.float32).reshape(H, W).copy()
    return meta, rgb, thermal


def verify_window(rgb, thermal, blobs, bg, hint, persons=()):
    th = draw_blobs(colorize(thermal), blobs)
    th = cv2.resize(th, (640, 480))
    if rgb is None:
        rgb = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(rgb, "no RGB image", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    else:
        rgb = rgb.copy()
        for (x0, y0, x1, y1, c) in persons:       # draw YOLO boxes in original image coordinates
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (255, 128, 0), 3)
            cv2.putText(rgb, f"person {c:.2f}", (x0, max(15, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 128, 0), 2)
    rgb = cv2.resize(rgb, (640, 480))
    combo = np.hstack([rgb, th])
    cv2.putText(combo, f"hint: {hint}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(combo, "[h] HUMAN   [d] DUMMY   [f] FALSE ALARM", (10, 465),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("VERIFY", combo)
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("h"), ord("d"), ord("f")):
            cv2.destroyWindow("VERIFY")
            return {ord("h"): "HUMAN", ord("d"): "DUMMY", ord("f"): "FALSE_ALARM"}[k], combo


# --------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jetson", required=True, help="Jetson IP address")
    ap.add_argument("--stream-port", type=int, default=5555)
    ap.add_argument("--cmd-port", type=int, default=5556)
    ap.add_argument("--delta", type=float, default=4.0, help="deg C above background")
    ap.add_argument("--abs-min", type=float, default=26.0)
    ap.add_argument("--abs-max", type=float, default=40.0)
    ap.add_argument("--min-px", type=int, default=6, help="blob size; ~6+ px at 1.6 m height")
    ap.add_argument("--confirm", type=int, default=4, help="consecutive frames before trigger")
    ap.add_argument("--cooldown", type=float, default=8.0, help="seconds between triggers")
    ap.add_argument("--out", default="detections")
    ap.add_argument("--yolo", default="yolov8n.pt", help="YOLO weights (auto-downloaded on first run)")
    ap.add_argument("--no-yolo", action="store_true", help="skip the RGB person check")
    args = ap.parse_args()

    yolo = None if args.no_yolo else load_yolo(args.yolo)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["time", "verdict", "hint", "lat", "lon", "alt_m", "local_x", "local_y",
                      "offset_right_m", "offset_fwd_m", "t_mean", "t_max", "bg", "pixels", "rgb_persons", "files"])

    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"thermal")
    sub.setsockopt(zmq.RCVHWM, 20)
    sub.connect(f"tcp://{args.jetson}:{args.stream_port}")

    det = Detector(args.delta, args.abs_min, args.abs_max, args.min_px, args.confirm, args.cooldown)
    print("[gcs] listening for thermal stream... (q quit, s manual snapshot)")

    while True:
        if not sub.poll(500):
            continue
        _, hdr, payload = sub.recv_multipart()
        img = np.frombuffer(payload, dtype=np.float32).reshape(H, W)

        blobs, bg = det.analyse(img)
        triggered = det.update(blobs)

        view = draw_blobs(colorize(img), blobs)
        cv2.putText(view, f"bg {bg:.1f}C  blobs {len(blobs)}  streak {det.streak}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("LIVE THERMAL", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        manual = key == ord("s")

        if not (triggered or manual):
            continue

        print("[gcs] TRIGGER -> requesting snapshot")
        res = request_snapshot(ctx, args.jetson, args.cmd_port)
        if res is None:
            continue
        meta, rgb, thermal = res

        # Re-analyse the snapshot frame itself so boxes match the saved image
        s_blobs, s_bg = det.analyse(thermal)
        if not s_blobs:
            s_blobs, s_bg = blobs, bg
        target = s_blobs[0] if s_blobs else None
        persons = detect_persons(yolo, rgb) if yolo is not None else None
        hint = auto_hint(target, s_bg, persons) if target else "no blob in snapshot frame"

        verdict, combo = verify_window(rgb, thermal, s_blobs, s_bg, hint, persons or ())

        p = meta["position"]
        height = p.get("alt_rel_m") or p.get("local_z") or meta["fallback_height_m"]
        off_r = off_f = None
        if target:
            off_r, off_f = estimate_offset(target, height)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(args.out, f"{stamp}_{verdict}")
        cv2.imwrite(base + "_verify.jpg", combo)
        if rgb is not None:
            cv2.imwrite(base + "_rgb.jpg", rgb)
        np.save(base + "_thermal.npy", thermal)

        log.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), verdict, hint,
                      p.get("lat"), p.get("lon"), round(height, 2), p.get("local_x"), p.get("local_y"),
                      None if off_r is None else round(off_r, 2),
                      None if off_f is None else round(off_f, 2),
                      None if not target else round(target["t_mean"], 1),
                      None if not target else round(target["t_max"], 1),
                      round(s_bg, 1), None if not target else target["px"],
                      None if persons is None else len(persons), base + "_*"])
        logf.flush()
        print(f"[gcs] logged {verdict} at lat={p.get('lat')} lon={p.get('lon')} "
              f"offset(right,fwd)=({off_r}, {off_f}) m")

    logf.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
