#!/usr/bin/env python3
"""Desk viewer for the wide43 camera setup: the OAK-D Lite on a laptop, no robot, no ROS.

Builds the same pipeline as object_detection/oakd_ball_node.py (build_pipeline,
camera_geometry, nn_box_to_preview) and shows the preview with the network's
boxes, so the camera setup can be checked before a bench session on the robot:

* the 13 MP mode with depth aligned to it starts (the window opens at all);
* boxes land on the ball: the letterboxing into the network's square input is
  centred (a box shifted up or down by the same amount everywhere means it is not);
* the factory calibration fits the 4:3 frame: the node prints
  "calibration not usable" and falls back to the nominal view if it does not;
* the exposure cap cuts motion blur: wave the ball, press `e` to cycle the cap,
  and watch the blur score of the ball's box (higher is sharper).

It cannot check power or USB stability on the robot.

    pip install opencv-python "depthai==2.30.0.0"     # the GUI build of OpenCV, not -headless
    bash object_detection/download_models.sh
    python devtools/oak_desk.py                      # window; q quits
    python devtools/oak_desk.py --headless 30        # no window: print rates for 30 s

Keys: q quit, d depth overlay, w weak boxes on/off, e cycle the exposure cap,
s save the raw frame, the depth image and the boxes to ~/oak_desk/.

Settings come from the same TB4_OAKD_* variables as the node (see its docstring);
the flags below override them. Boxes at or above the model's threshold (what the
navigator would act on) are drawn thick; weaker ones, down to --record-conf,
thin and grey, as the node records them.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location(
    "oakd_ball_node", os.path.join(ROOT, "object_detection", "oakd_ball_node.py"))
OBN = importlib.util.module_from_spec(_spec)
sys.modules["oakd_ball_node"] = OBN                  # dataclasses look the module up by name
_spec.loader.exec_module(OBN)

AE_CAPS_US = (0, 2000, 4000, 8000, 16000)            # `e` cycles these; 0 = no cap
BALL_WORDS = ("ball", "apple", "orange")


# ── pure helpers (tested offline in tests/test_camera.py) ────────────────────
class RateMeter:
    """Events per second over the last `window` seconds."""

    def __init__(self, window=2.0):
        self.window, self.ts = window, deque()

    def tick(self, t):
        self.ts.append(t)
        while self.ts and t - self.ts[0] > self.window:
            self.ts.popleft()

    def rate(self):
        if len(self.ts) < 2 or self.ts[-1] == self.ts[0]:
            return 0.0
        return (len(self.ts) - 1) / (self.ts[-1] - self.ts[0])


def next_cap(current, caps=AE_CAPS_US):
    """The exposure cap after `current` in the cycle (the first one if it is not listed)."""
    return caps[(caps.index(current) + 1) % len(caps)] if current in caps else caps[0]


def is_ball(label):
    label = (label or "").lower()
    return any(w in label for w in BALL_WORDS)


def sharpness(gray, box):
    """Variance of the Laplacian inside box (cx, cy, w, h): a blur score, higher is sharper.
    None if the box is too small to say."""
    import cv2
    x, y, w, h = box
    H, W = gray.shape[:2]
    x0, x1 = max(0, int(x - w / 2)), min(W, int(x + w / 2))
    y0, y1 = max(0, int(y - h / 2)), min(H, int(y + h / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())


def describe(info, cam):
    """One line on what the camera is doing, as the node logs it."""
    pw, ph = info["preview"]
    nw, nh = info["nn_input"]
    return (f"sensor {info['sensor']} isp {info['isp'][0]}x{info['isp'][1]} -> preview {pw}x{ph} "
            f"({math.degrees(cam.hfov):.1f} x {math.degrees(cam.vfov):.1f} deg, fx {cam.fx:.1f}, "
            f"camera {cam.name}); network {nw}x{nh}"
            + (f" letterboxed {info['letterbox']}" if (pw, ph) != (nw, nh) else "")
            + f"; boxes >= {info['device_conf']:.2f}, published >= {info['publish_conf']:.2f}")


def draw(img, rows, cam, info, status, show_weak=True):
    """Boxes and a status bar on the preview (in place). rows are the node's detection dicts."""
    import cv2
    pw, ph = info["preview"]
    for r in rows:
        strong = r["conf"] >= info["publish_conf"]
        if not strong and not show_weak:
            continue
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        p0, p1 = (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2))
        col = ((0, 200, 255) if is_ball(r["label"]) else (0, 220, 0)) if strong else (150, 150, 150)
        if r.get("edge"):
            col = (0, 0, 255) if strong else (90, 90, 160)
        cv2.rectangle(img, p0, p1, col, 2 if strong else 1)
        txt = f"{r['label']} {r['conf']:.2f}" + (f" {r['z']:.2f}m" if r.get("z") else "")
        if r.get("sharp") is not None:
            txt += f" s{r['sharp']:.0f}"
        cv2.putText(img, txt, (p0[0], max(10, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.drawMarker(img, (int(round(cam.cx)), int(round(cam.cy))), (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
    cv2.rectangle(img, (0, ph - 16), (pw, ph), (0, 0, 0), -1)
    cv2.putText(img, status, (3, ph - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def depth_overlay(img, depth, max_m=3.0):
    """The depth image (mm) colour-mapped and blended onto the preview."""
    import cv2
    import numpy as np
    d = cv2.resize(depth, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    v = np.clip(d / (max_m * 1000.0) * 255.0, 0, 255).astype(np.uint8)
    col = cv2.applyColorMap(255 - v, cv2.COLORMAP_JET)
    col[d == 0] = 0
    return cv2.addWeighted(img, 0.55, col, 0.45, 0)


# ── the device ────────────────────────────────────────────────────────────────
def add_control(pipeline):
    """An XLinkIn 'control' to the colour camera, for changing the exposure cap live."""
    import depthai as dai
    cam = next(n for n in pipeline.getAllNodes() if n.getName() == "ColorCamera")
    xin = pipeline.create(dai.node.XLinkIn)
    xin.setStreamName("control")
    xin.out.link(cam.inputControl)


def config_from_args(a):
    cfg = OBN.Config.from_env()
    if a.model:
        cfg.model, cfg.nn_config = a.model, OBN.load_nn_config(a.model)
    for k in ("fps", "sensor", "ae_limit_us", "record_conf", "focus"):
        v = getattr(a, k)
        if v is not None:
            setattr(cfg, k, v)
    if a.isp:
        num, _, den = a.isp.partition("/")
        cfg.isp = (int(num), int(den or 1))
    cfg.usb2 = not a.usb3
    cfg.record = True                     # so the device reports weak boxes as the node does
    return cfg


def run(a):
    import cv2
    import depthai as dai

    cfg = config_from_args(a)
    blob = os.path.join(ROOT, "object_detection", cfg.model + ".blob")
    if not os.path.exists(blob):
        sys.exit(f"error: {blob} is missing (bash object_detection/download_models.sh)")
    if not a.headless:
        try:
            cv2.namedWindow("oak_desk", cv2.WINDOW_AUTOSIZE)
        except cv2.error:
            sys.exit("error: this OpenCV has no GUI (opencv-python-headless?). "
                     "pip uninstall -y opencv-python-headless && pip install opencv-python, "
                     "or run with --headless")

    pipeline, info = OBN.build_pipeline(cfg, blob)
    add_control(pipeline)
    labels = cfg.nn_config["labels"]
    out_dir = os.path.expanduser(a.out)

    with dai.Device(pipeline, dai.UsbSpeed.HIGH if cfg.usb2 else dai.UsbSpeed.SUPER) as dev:
        cam = OBN.camera_geometry(dev.readCalibration(), info)
        print(f"[oak_desk] usb {dev.getUsbSpeed().name}; {describe(info, cam)}", flush=True)
        q = {n: dev.getOutputQueue(n, maxSize=4, blocking=False) for n in ("det", "rgb", "depth")}
        ctl = dev.getInputQueue("control")
        rates = {n: RateMeter() for n in ("rgb", "det", "depth")}
        depths, frames = deque(maxlen=8), deque(maxlen=8)    # (seq, t, data)
        rows, exposure, cap = [], {}, cfg.ae_limit_us
        show_depth, show_weak, saved = False, True, 0
        t_start, t_print, last_frame = time.monotonic(), time.monotonic(), time.monotonic()
        balls = whole = 0
        n_det = 0

        while True:
            now = time.monotonic()
            for m in q["depth"].tryGetAll():
                rates["depth"].tick(now)
                depths.append((m.getSequenceNum(), m.getTimestamp().total_seconds(), m.getFrame()))
            for m in q["rgb"].tryGetAll():
                rates["rgb"].tick(now)
                last_frame = now
                frames.append((m.getSequenceNum(), m.getTimestamp().total_seconds(), m.getCvFrame()))
                exposure = dict(exp_us=int(m.getExposureTime().total_seconds() * 1e6),
                                iso=int(m.getSensitivity()), lens=int(m.getLensPosition()))
            for m in q["det"].tryGetAll():
                rates["det"].tick(now)
                n_det += 1
                t = m.getTimestamp().total_seconds()
                near = min(depths, key=lambda e: abs(e[1] - t)) if depths else None
                frame = next((f for f in frames if f[0] == m.getSequenceNum()), None)
                gray = cv2.cvtColor(frame[2], cv2.COLOR_BGR2GRAY) if frame is not None else None
                dep = near[2] if near is not None and abs(near[1] - t) < 0.15 else None
                rows = [row for row, _ in OBN.detection_rows(m.detections, labels, info, cam, dep)]
                for r in rows:
                    if gray is not None and is_ball(r["label"]):
                        r["sharp"] = sharpness(gray, (r["x"], r["y"], r["w"], r["h"]))
                strong = [r for r in rows if is_ball(r["label"]) and r["conf"] >= info["publish_conf"]]
                balls += bool(strong)
                whole += any(not r["edge"] for r in strong)

            if now - last_frame > 5.0:
                sys.exit("error: no frames for 5 s (USB cable or power?)")

            if now - t_print >= 1.0:
                t_print = now
                print(f"[oak_desk] rgb {rates['rgb'].rate():4.1f} fps  det {rates['det'].rate():4.1f}  "
                      f"depth {rates['depth'].rate():4.1f}  exp {exposure.get('exp_us', 0)} us "
                      f"iso {exposure.get('iso', 0)} cap {cap or 'none'}  "
                      f"ball in {balls}/{n_det} det frames ({whole} whole)", flush=True)
            if a.headless:
                if now - t_start >= a.headless:
                    break
                time.sleep(0.005)
                continue

            if frames:
                img = frames[-1][2].copy()
                if show_depth and depths:
                    img = depth_overlay(img, depths[-1][2])
                status = (f"{rates['rgb'].rate():.1f} fps  exp {exposure.get('exp_us', 0) / 1000:.1f} ms "
                          f"iso {exposure.get('iso', 0)}  cap {cap / 1000 if cap else 'none'} ms  "
                          f"[d]epth [w]eak [e]xp [s]ave [q]uit")
                draw(img, rows, cam, info, status, show_weak)
                cv2.imshow("oak_desk", cv2.resize(img, None, fx=a.scale, fy=a.scale,
                                                  interpolation=cv2.INTER_NEAREST))
            k = cv2.waitKey(5) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("d"):
                show_depth = not show_depth
            if k == ord("w"):
                show_weak = not show_weak
            if k == ord("e"):
                cap = next_cap(cap)
                c = dai.CameraControl()
                c.setAutoExposureEnable()
                if cap:
                    c.setAutoExposureLimit(int(cap))
                else:
                    c.setAutoExposureLimit(33000)          # about one frame: effectively no cap
                ctl.send(c)
                print(f"[oak_desk] exposure cap -> {cap or 'none'} us", flush=True)
            if k == ord("s") and frames:
                os.makedirs(out_dir, exist_ok=True)
                stem = os.path.join(out_dir, time.strftime("%Y%m%d_%H%M%S") + f"_{saved:03d}")
                cv2.imwrite(stem + "_rgb.jpg", frames[-1][2], [cv2.IMWRITE_JPEG_QUALITY, 95])
                if depths:
                    cv2.imwrite(stem + "_depth.png", depths[-1][2])
                with open(stem + ".json", "w") as f:
                    json.dump(dict(dets=rows, exposure=exposure, ae_cap_us=cap, camera=cam.to_dict(),
                                   pipeline=info), f, indent=1)
                saved += 1
                print(f"[oak_desk] saved {stem}_*", flush=True)
    if not a.headless:
        cv2.destroyAllWindows()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--headless", type=float, metavar="SECONDS", default=0,
                   help="no window: print rates and ball counts for this long, then exit")
    p.add_argument("--model", help="blob name in object_detection/ (default: DEFAULT_MODEL)")
    p.add_argument("--fps", type=float)
    p.add_argument("--sensor", help="13MP (default), 12MP, 4K, 1080P")
    p.add_argument("--isp", help="ISP scale, e.g. 1/4")
    p.add_argument("--ae-limit-us", dest="ae_limit_us", type=int, help="exposure cap in us; 0 = none")
    p.add_argument("--focus", type=int, help="manual lens position 0-255 (default autofocus)")
    p.add_argument("--record-conf", dest="record_conf", type=float, help="lowest box confidence shown")
    p.add_argument("--usb3", action="store_true", help="allow USB 3 (the robot runs USB 2)")
    p.add_argument("--scale", type=float, default=2.0, help="window zoom (default 2)")
    p.add_argument("--out", default="~/oak_desk", help="where `s` saves snapshots")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
