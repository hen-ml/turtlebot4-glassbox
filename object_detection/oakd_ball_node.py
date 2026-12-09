#!/usr/bin/env python3
"""OAK-D Lite camera node: the whole 4:3 sensor, detection on the camera, results over USB.

A replacement for the depthai_ros_driver launch (object_detection/oakd_rgbd.launch.py),
selected with TB4_OAKD_PROFILE=wide43 (see CAMERA_PROFILES.md). It publishes on
the same topics, so the navigator needs no setting: it recognises the 4:3 preview
by its size and uses this node's geometry (camera_model.py).

What changes against the driver launch:

* Field of view. The driver's 720P mode shows the network the centre 720x720 of
  a 1280x720 frame: 39.5 deg across and 39.5 deg tall, so a ball closer than
  about half a metre is cut off at the bottom of the image. This node scales the
  whole 4:3 sensor on the camera (13 MP mode, ISP 1/4 -> 1052x780) to the
  preview: about 67 x 53 deg. With today's 416 x 416 blobs the 416 x 312 preview
  is letterboxed into the network's input; a blob with a 4:3 input (for example
  512 x 384) takes the preview as it is.
* USB traffic. Only the preview, a small depth image (320 x 240) and the boxes
  cross the USB 2 link: about 5 MB/s at 10 fps, against about 7-10 MB/s for
  the driver launch at 2 fps (full 1280x720 colour, full-size depth, preview).
* Frame rate and lag. 10 fps by default; the network always takes the newest
  frame (non-blocking input, queue of 1), so a slow frame is dropped, not queued.
* Exposure. Auto-exposure is capped (8 ms by default; ISO rises instead) to cut
  motion blur while turning.
* Stereo. Extended disparity: depth down to about 20 cm instead of about 35 cm.
* Capture times. Every message is stamped with the device's capture time,
  converted to wall time (time.time()), which is what capture_pose expects.
* Recording. While the navigator records a drive (datasets/drive_*/ without
  END.json), raw frames (no boxes drawn) and their detections, exposure and
  depth are saved to <drive>/cam/ at the camera rate, for training and analysis.
* Weak boxes. The network reports boxes down to TB4_OAKD_RECORD_CONF (0.10) and
  all of them are recorded, but only boxes at or above the model's threshold
  (0.3 in nn_base.json) are published, so the navigator sees exactly what it saw
  before: the device's NMS is greedy by score, so a weaker box can never remove
  a stronger one. The weak boxes are the material for an evolved accept() filter
  scored offline against the lidar.

Topics (as the driver launch): /oakd/nn/spatial_detections (vision_msgs/
Detection3DArray; class_id is the label name, bbox in preview px, position in the
camera optical frame from the depth over the box), /oakd/rgb/preview/image_raw
(bgr8), /oakd/stereo/image_raw (16UC1, mm, aligned to the preview's view).
Services /oakd/start_camera and /oakd/stop_camera (std_srvs/Trigger): the
TurtleBot 4 node stops the camera on the dock.

Settings (environment): TB4_OAKD_MODEL (blob name, default object_detection/
DEFAULT_MODEL), TB4_OAKD_FPS (10), TB4_OAKD_SENSOR (13MP), TB4_OAKD_ISP (1/4),
TB4_OAKD_AE_LIMIT_US (8000; 0 = no cap), TB4_OAKD_FOCUS (lens position 0-255;
unset = autofocus), TB4_OAKD_DEPTH (320x240), TB4_OAKD_USB2 (1), TB4_OAKD_RECORD (1),
TB4_OAKD_NN_THREADS (2; 1 frees shaves if the device reports it is short of them),
TB4_OAKD_RECORD_CONF (0.10; the lowest confidence recorded; never above the
published threshold).

Pure helpers at the top are tested offline (tests/test_camera.py); depthai and
ROS are imported only when the node runs.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("TB4_ROOT", os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
import camera_model  # noqa: E402

FRAME_ID = "oakd_rgb_camera_optical_frame"
NN_TOPIC = "/oakd/nn/spatial_detections"
CAM_TOPIC = "/oakd/rgb/preview/image_raw"
DEPTH_TOPIC = "/oakd/stereo/image_raw"


# ── pure helpers (no depthai, no ROS) ─────────────────────────────────────────
def device_to_wall(ts_s, clock_now_s, wall_now):
    """A depthai timestamp (seconds on dai.Clock, the host's steady clock) -> wall time."""
    return wall_now - (clock_now_s - ts_s)


def preview_size_for(nn_w, nn_h):
    """The preview for a network input: the input itself if it is 4:3, else a 4:3
    preview as wide as the input (letterboxed into it)."""
    if nn_h > 0 and abs(nn_w / float(nn_h) - 4.0 / 3.0) < 0.02:
        return int(nn_w), int(nn_h)
    h = int(round(nn_w * 3 / 4.0 / 2.0)) * 2
    return int(nn_w), h


def letterbox(pw, ph, nw, nh):
    """(scale, pad_x, pad_y): a pw x ph image fitted into nw x nh keeping its aspect,
    centred (ImageManip setResizeThumbnail)."""
    s = min(nw / float(pw), nh / float(ph))
    return s, (nw - pw * s) / 2.0, (nh - ph * s) / 2.0


def nn_box_to_preview(xmin, ymin, xmax, ymax, nw, nh, lb, pw, ph):
    """Normalised network-input box -> (cx, cy, w, h) in preview px, clipped to the preview."""
    s, px, py = lb
    x0 = min(max((xmin * nw - px) / s, 0.0), float(pw))
    x1 = min(max((xmax * nw - px) / s, 0.0), float(pw))
    y0 = min(max((ymin * nh - py) / s, 0.0), float(ph))
    y1 = min(max((ymax * nh - py) / s, 0.0), float(ph))
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0


def preview_intrinsics(K, isp_w, isp_h, pw, ph):
    """(fx, fy, cx, cy) of the preview: the ISP frame (intrinsics K) centre-cropped to
    the preview's aspect, then scaled (ColorCamera setPreviewKeepAspectRatio(True))."""
    a = pw / float(ph)
    if isp_w / float(isp_h) > a:
        cw, ch = isp_h * a, float(isp_h)
    else:
        cw, ch = float(isp_w), isp_w / a
    ox, oy = (isp_w - cw) / 2.0, (isp_h - ch) / 2.0
    s = pw / cw
    return K[0][0] * s, K[1][1] * s, (K[0][2] - ox) * s, (K[1][2] - oy) * s


def p25_over_box(depth, window, min_px=10):
    """25th percentile (m) of the valid depth (mm) in window (x0, x1, y0, y1); None if too few."""
    import numpy as np
    x0, x1, y0, y1 = window
    v = depth[y0:y1, x0:x1]
    v = v[v > 0]
    if v.size < min_px:
        return None
    return float(np.percentile(v, 25)) / 1000.0


def optical_point(cam, x_px, y_px, z):
    """Preview pixel at depth z (m) -> (x right, y down, z forward) in the optical frame."""
    return (x_px - cam.cx) / cam.fx * z, (y_px - cam.cy) / cam.fy * z, z


def active_drive(dataset_dir):
    """The drive the navigator is recording (newest datasets/drive_* without END.json), or None."""
    drives = sorted(glob.glob(os.path.join(dataset_dir, "drive_*")))
    if not drives or os.path.exists(os.path.join(drives[-1], "END.json")):
        return None
    return drives[-1]


def sensor_name(s):
    """'13MP' -> 'THE_13_MP', '1352x1012' -> 'THE_1352X1012', '720p' -> 'THE_720_P'."""
    s = s.strip().upper().replace("THE_", "")
    for suf in ("MP", "P"):
        if s.endswith(suf) and not s.endswith("_" + suf) and s[:-len(suf)].isdigit():
            s = s[:-len(suf)] + "_" + suf
    return "THE_" + s


def device_conf(cfg):
    """The network's own threshold: low enough for the recorded weak boxes while
    recording, the published threshold otherwise."""
    pub = cfg.nn_config["conf"]
    return min(pub, cfg.record_conf) if cfg.record else pub


def detection_rows(detections, labels, info, cam, depth=None):
    """The network's detections -> [(row, raw)]: row is the dict recorded in frames.jsonl
    (preview px, rounded), raw is (score, x, y, w, h, z) unrounded. depth (mm, aligned to
    the preview's view) gives z, the 25th percentile over the box, or None."""
    nw, nh = info["nn_input"]
    pw, ph = info["preview"]
    out = []
    for d in detections:
        x, y, w, h = nn_box_to_preview(d.xmin, d.ymin, d.xmax, d.ymax, nw, nh, info["letterbox"], pw, ph)
        if w < 1 or h < 1:
            continue
        label = labels[d.label] if 0 <= d.label < len(labels) else str(d.label)
        z = None
        if depth is not None:
            z = p25_over_box(depth, cam.depth_window(x, y, w, h, depth.shape[1], depth.shape[0]))
        row = dict(label=label, conf=round(float(d.confidence), 3), x=round(x, 1), y=round(y, 1),
                   w=round(w, 1), h=round(h, 1), edge=cam.on_edge(x, y, w, h),
                   z=(round(z, 3) if z else None))
        out.append((row, (float(d.confidence), x, y, w, h, z)))
    return out


def _env_size(s, default):
    try:
        w, h = s.lower().split("x")
        return int(w), int(h)
    except (AttributeError, ValueError):
        return default


@dataclass
class Config:
    model: str
    fps: float = 10.0
    sensor: str = "13MP"
    isp: tuple = (1, 4)
    ae_limit_us: int = 8000
    focus: int | None = None
    depth_size: tuple = (320, 240)
    extended_disparity: bool = True
    usb2: bool = True
    record: bool = True
    nn_threads: int = 2
    record_conf: float = 0.10
    nn_config: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        model = env.get("TB4_OAKD_MODEL") or open(os.path.join(HERE, "DEFAULT_MODEL")).read().strip()
        num, _, den = (env.get("TB4_OAKD_ISP") or "1/4").partition("/")
        focus = env.get("TB4_OAKD_FOCUS")
        return cls(model=model,
                   fps=float(env.get("TB4_OAKD_FPS") or 10.0),
                   sensor=env.get("TB4_OAKD_SENSOR") or "13MP",
                   isp=(int(num), int(den or 1)),
                   ae_limit_us=int(env.get("TB4_OAKD_AE_LIMIT_US") or 8000),
                   focus=(int(focus) if focus not in (None, "") else None),
                   depth_size=_env_size(env.get("TB4_OAKD_DEPTH"), (320, 240)),
                   usb2=(env.get("TB4_OAKD_USB2", "1") != "0"),
                   record=(env.get("TB4_OAKD_RECORD", "1") != "0"),
                   nn_threads=int(env.get("TB4_OAKD_NN_THREADS") or 2),
                   record_conf=float(env.get("TB4_OAKD_RECORD_CONF") or 0.10),
                   nn_config=load_nn_config(model))


def load_nn_config(model):
    """Decode settings and labels: object_detection/<model>.json if it exists (a custom
    model), else the shared COCO-80 nn_base.json."""
    own = os.path.join(HERE, model + ".json")
    with open(own if os.path.exists(own) else os.path.join(HERE, "nn_base.json")) as f:
        cfg = json.load(f)
    meta = cfg["nn_config"]["NN_specific_metadata"]
    return dict(labels=list(cfg["mappings"]["labels"]), classes=int(meta["classes"]),
                coordinates=int(meta.get("coordinates", 4)), anchors=list(meta.get("anchors", [])),
                anchor_masks=dict(meta.get("anchor_masks", {})),
                iou=float(meta.get("iou_threshold", 0.5)), conf=float(meta.get("confidence_threshold", 0.3)))


# ── the device pipeline ───────────────────────────────────────────────────────
def build_pipeline(cfg, blob_path=None, nn_input=None):
    """The depthai pipeline and a dict describing it. `nn_input` (w, h) is read from
    the blob when not given; with blob_path None the network gets no blob (for tests)."""
    import depthai as dai
    if nn_input is None:
        b = dai.OpenVINO.Blob(blob_path)
        dims = next(iter(b.networkInputs.values())).dims      # [W, H, C, N]
        nn_input = (int(dims[0]), int(dims[1]))
    nw, nh = nn_input
    pw, ph = preview_size_for(nw, nh)
    p = dai.Pipeline()

    cam = p.create(dai.node.ColorCamera)
    cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam.setResolution(getattr(dai.ColorCameraProperties.SensorResolution, sensor_name(cfg.sensor)))
    cam.setIspScale(*cfg.isp)
    cam.setPreviewSize(pw, ph)
    cam.setPreviewKeepAspectRatio(True)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam.setFps(cfg.fps)
    if cfg.ae_limit_us:
        cam.initialControl.setAutoExposureLimit(int(cfg.ae_limit_us))
    if cfg.focus is not None:
        cam.initialControl.setManualFocus(int(cfg.focus))

    nn = p.create(dai.node.YoloDetectionNetwork)
    if blob_path is not None:
        nn.setBlobPath(blob_path)
    c = cfg.nn_config
    nn.setConfidenceThreshold(device_conf(cfg))
    nn.setNumClasses(c["classes"])
    nn.setCoordinateSize(c["coordinates"])
    nn.setAnchors(c["anchors"])
    nn.setAnchorMasks(c["anchor_masks"])
    nn.setIouThreshold(c["iou"])
    nn.setNumInferenceThreads(cfg.nn_threads)
    nn.input.setBlocking(False)          # always the newest frame: drop, never queue
    nn.input.setQueueSize(1)
    if (pw, ph) == (nw, nh):
        cam.preview.link(nn.input)
        lb = (1.0, 0.0, 0.0)
    else:
        manip = p.create(dai.node.ImageManip)
        manip.initialConfig.setResizeThumbnail(nw, nh, 0, 0, 0)
        manip.initialConfig.setFrameType(dai.ImgFrame.Type.BGR888p)
        manip.setMaxOutputFrameSize(nw * nh * 3)
        manip.inputImage.setBlocking(False)
        manip.inputImage.setQueueSize(1)
        cam.preview.link(manip.inputImage)
        manip.out.link(nn.input)
        lb = letterbox(pw, ph, nw, nh)

    left = p.create(dai.node.MonoCamera)
    right = p.create(dai.node.MonoCamera)
    for mono, sock in ((left, dai.CameraBoardSocket.CAM_B), (right, dai.CameraBoardSocket.CAM_C)):
        mono.setBoardSocket(sock)
        mono.setResolution(dai.MonoCameraProperties.SensorResolution.THE_480_P)
        mono.setFps(cfg.fps)
    stereo = p.create(dai.node.StereoDepth)
    presets = dai.node.StereoDepth.PresetMode       # DEFAULT replaces HIGH_DENSITY in newer depthai
    stereo.setDefaultProfilePreset(getattr(presets, "DEFAULT", None) or presets.HIGH_DENSITY)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(cfg.extended_disparity)
    stereo.setSubpixel(False)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(*cfg.depth_size)
    left.out.link(stereo.left)
    right.out.link(stereo.right)

    for name, out in (("det", nn.out), ("rgb", cam.preview), ("depth", stereo.depth)):
        x = p.create(dai.node.XLinkOut)
        x.setStreamName(name)
        x.input.setBlocking(False)
        x.input.setQueueSize(2)
        out.link(x.input)
    isp_w, isp_h = cam.getIspSize()
    return p, dict(nn_input=(nw, nh), preview=(pw, ph), letterbox=lb, isp=(isp_w, isp_h),
                   depth=tuple(cfg.depth_size), sensor=sensor_name(cfg.sensor), fps=cfg.fps,
                   publish_conf=c["conf"], device_conf=device_conf(cfg))


def camera_geometry(calib, info):
    """The preview's CameraModel from the device calibration, or the nominal one if
    the colour camera was calibrated at another aspect ratio than the ISP frame."""
    import depthai as dai
    isp_w, isp_h = info["isp"]
    pw, ph = info["preview"]
    try:
        _, cw, ch = calib.getDefaultIntrinsics(dai.CameraBoardSocket.CAM_A)
        if abs(cw / float(ch) - isp_w / float(isp_h)) > 0.01:
            raise ValueError(f"calibrated at {cw}x{ch}, ISP frame {isp_w}x{isp_h}")
        K = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, isp_w, isp_h)
    except Exception as e:  # noqa: BLE001
        print(f"[oakd_ball] calibration not usable ({e}); nominal field of view", flush=True)
        return camera_model.nominal_43(pw, ph)
    fx, fy, cx, cy = preview_intrinsics(K, isp_w, isp_h, pw, ph)
    return camera_model.CameraModel("wide43", pw, ph, fx, fy, cx, cy, "scale")


# ── recording ─────────────────────────────────────────────────────────────────
class FrameRecorder:
    """While the navigator records a drive, save every preview frame (no boxes drawn)
    with the detections made on it, its exposure, and the nearest depth frame, to
    <drive>/cam/. Frames the network skipped are saved too (dets null)."""

    def __init__(self, dataset_dir, meta):
        self.dataset_dir, self.meta = dataset_dir, meta
        self.dir, self.checked = None, 0.0
        self.pending = OrderedDict()          # seq -> (frame, t_cap, exposure, depth)
        self.early = OrderedDict()            # seq -> dets that arrived before their frame

    def _poll(self, now):
        if now - self.checked < 1.0:
            return
        self.checked = now
        drive = active_drive(self.dataset_dir)
        new = os.path.join(drive, "cam") if drive else None
        if new != self.dir:
            self.flush()
            self.dir = new
            if new:
                os.makedirs(new, exist_ok=True)
                with open(os.path.join(new, "meta.json"), "w") as f:
                    json.dump(self.meta, f, indent=1)

    def frame(self, seq, bgr, t_cap, exposure, depth=None):
        self._poll(time.time())
        if not self.dir:
            return
        if seq in self.early:
            self._write(seq, (bgr, t_cap, exposure, depth), self.early.pop(seq))
            return
        self.pending[seq] = (bgr, t_cap, exposure, depth)
        while len(self.pending) > 8:
            s, item = self.pending.popitem(last=False)
            self._write(s, item, None)

    def dets(self, seq, dets):
        item = self.pending.pop(seq, None)
        if item is not None and self.dir:
            self._write(seq, item, dets)
        elif item is None and self.dir:
            self.early[seq] = dets
            while len(self.early) > 8:
                self.early.popitem(last=False)

    def flush(self):
        while self.pending:
            s, item = self.pending.popitem(last=False)
            self._write(s, item, None)

    def _write(self, seq, item, dets):
        import cv2
        bgr, t_cap, exposure, depth = item
        try:
            cv2.imwrite(os.path.join(self.dir, f"f_{seq:07d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if depth is not None:
                cv2.imwrite(os.path.join(self.dir, f"d_{seq:07d}.png"), depth)
            with open(os.path.join(self.dir, "frames.jsonl"), "a") as f:
                f.write(json.dumps(dict(seq=seq, t_cap=round(t_cap, 4), dets=dets, depth=depth is not None,
                                        **exposure)) + "\n")
        except Exception as e:  # noqa: BLE001  recording must never stop the camera
            print(f"[oakd_ball] record failed: {e}", flush=True)


# ── the ROS node ──────────────────────────────────────────────────────────────
def run(cfg):
    import cv2  # noqa: F401  (recording)
    import depthai as dai
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image
    from std_srvs.srv import Trigger
    from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose

    blob = os.path.join(HERE, cfg.model + ".blob")
    rclpy.init()
    node = Node("oakd")
    log = node.get_logger()
    best = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
    rel = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)
    pub_det = node.create_publisher(Detection3DArray, NN_TOPIC, rel)
    pub_rgb = node.create_publisher(Image, CAM_TOPIC, best)
    pub_depth = node.create_publisher(Image, DEPTH_TOPIC, best)
    want = {"on": True}

    def _start(_req, res):
        want["on"] = True
        res.success, res.message = True, "camera on"
        return res

    def _stop(_req, res):
        want["on"] = False
        res.success, res.message = True, "camera off"
        return res
    node.create_service(Trigger, "/oakd/start_camera", _start)
    node.create_service(Trigger, "/oakd/stop_camera", _stop)

    def stamp(msg, t):
        msg.header.stamp.sec = int(t)
        msg.header.stamp.nanosec = int((t - int(t)) * 1e9)
        msg.header.frame_id = FRAME_ID

    def image_msg(arr, enc, t):
        m = Image()
        stamp(m, t)
        m.height, m.width = int(arr.shape[0]), int(arr.shape[1])
        m.encoding, m.is_bigendian = enc, 0
        m.step = int(arr.strides[0])
        m.data = arr.tobytes()
        return m

    def wall(ts):
        return device_to_wall(ts.total_seconds(), dai.Clock.now().total_seconds(), time.time())

    pipeline, info = build_pipeline(cfg, blob)
    labels = cfg.nn_config["labels"]
    nw, nh = info["nn_input"]
    pw, ph = info["preview"]
    log.info(f"pipeline: {info}")
    try:
        while rclpy.ok():
            if not want["on"]:
                rclpy.spin_once(node, timeout_sec=0.2)
                continue
            with dai.Device(pipeline, dai.UsbSpeed.HIGH if cfg.usb2 else dai.UsbSpeed.SUPER) as dev:
                cam = camera_geometry(dev.readCalibration(), info)
                camera_model.save_intrinsics(cam)
                log.info(f"usb {dev.getUsbSpeed().name}; preview {pw}x{ph}, "
                         f"{math.degrees(cam.hfov):.1f} x {math.degrees(cam.vfov):.1f} deg, fx {cam.fx:.1f}; "
                         f"network {nw}x{nh}" + (" (letterboxed)" if (pw, ph) != (nw, nh) else ""))
                rec = FrameRecorder(os.path.join(ROOT, "datasets"),
                                    dict(camera=cam.to_dict(), pipeline=info, model=cfg.model,
                                         ae_limit_us=cfg.ae_limit_us, focus=cfg.focus)) if cfg.record else None
                q = {n: dev.getOutputQueue(n, maxSize=4, blocking=False) for n in ("det", "rgb", "depth")}
                depths = deque(maxlen=8)            # (t_wall, depth mm)
                last_frame_t = time.time()
                while rclpy.ok() and want["on"]:
                    got = False
                    for m in q["depth"].tryGetAll():
                        got = True
                        t = wall(m.getTimestamp())
                        d = m.getFrame()
                        depths.append((t, d))
                        pub_depth.publish(image_msg(d, "16UC1", t))
                    for m in q["rgb"].tryGetAll():
                        got = True
                        last_frame_t = time.time()
                        t = wall(m.getTimestamp())
                        bgr = m.getCvFrame()
                        pub_rgb.publish(image_msg(bgr, "bgr8", t))
                        if rec is not None:
                            near = min(depths, key=lambda e: abs(e[0] - t)) if depths else None
                            rec.frame(m.getSequenceNum(), bgr, t,
                                      dict(exp_us=int(m.getExposureTime().total_seconds() * 1e6),
                                           iso=int(m.getSensitivity()), lens=int(m.getLensPosition())),
                                      near[1] if near is not None and abs(near[0] - t) < 0.1 else None)
                    for m in q["det"].tryGetAll():
                        got = True
                        t = wall(m.getTimestamp())
                        near = min(depths, key=lambda e: abs(e[0] - t)) if depths else None
                        arr = Detection3DArray()
                        stamp(arr, t)
                        dep = near[1] if near is not None and abs(near[0] - t) < 0.15 else None
                        rows = detection_rows(m.detections, labels, info, cam, dep)
                        for row, (score, x, y, w, h, z) in rows:
                            if score < info["publish_conf"]:      # weak box: recorded, not published
                                continue
                            px, py, pz = optical_point(cam, x, y, z) if z else (0.0, 0.0, 0.0)
                            det = Detection3D()
                            det.header = arr.header
                            hyp = ObjectHypothesisWithPose()
                            hyp.hypothesis.class_id = row["label"]
                            hyp.hypothesis.score = score
                            hyp.pose.pose.position.x, hyp.pose.pose.position.y = float(px), float(py)
                            hyp.pose.pose.position.z = float(pz)
                            det.results.append(hyp)
                            det.bbox.center.position.x, det.bbox.center.position.y = float(x), float(y)
                            det.bbox.size.x, det.bbox.size.y = float(w), float(h)
                            arr.detections.append(det)
                        pub_det.publish(arr)
                        if rec is not None:
                            rec.dets(m.getSequenceNum(), [row for row, _ in rows])
                    rclpy.spin_once(node, timeout_sec=0.0)
                    if not got:
                        if time.time() - last_frame_t > 5.0:
                            raise RuntimeError("no frames for 5 s")
                        time.sleep(0.002)
                if rec is not None:
                    rec.flush()
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    cfg = Config.from_env()
    if not os.path.exists(os.path.join(HERE, cfg.model + ".blob")):
        sys.exit(f"error: object_detection/{cfg.model}.blob is missing "
                 "(bash object_detection/download_models.sh)")
    run(cfg)


if __name__ == "__main__":
    main()
