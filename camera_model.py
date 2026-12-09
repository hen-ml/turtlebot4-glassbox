"""Geometry of the image the detector runs on (the "preview"), per camera profile.

Two geometries exist:

* ``legacy``  depthai_ros_driver with the 720P colour mode: the network sees the
              centre 720x720 square of the 1280x720 frame, resized to 416 x 416
              (fx 579.45, about 39.5 deg across and 39.5 deg tall). Stereo depth is
              aligned to the whole 1280x720 frame, so a preview box maps to the
              centre square of the depth image.
* 4:3 views   object_detection/oakd_ball_node.py: the whole 4:3 sensor, scaled on
              the camera to a 4:3 preview (416 x 312 with today's 416 px blobs,
              512 x 384 with a native 4:3 blob), about 67 x 53 deg. Depth is aligned
              to the same view at any 4:3 size, so a box maps by plain scaling.
              The node writes the preview's calibrated intrinsics to
              ``intrinsics_path()`` before it streams; without that file the
              nominal OAK-D Lite field of view is used.

The navigator starts on ``LEGACY`` (unchanged behaviour) and switches when a
preview frame of another size arrives (``for_frame``), so no setting has to be
kept in step between the camera service and the navigator. No ROS imports:
tested offline.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass

EDGE_PX = 3            # a box within this many px of the preview border is cut off by the frame
# OAK-D Lite colour camera (IMX214) through the 12 MP mode, used when the node's
# calibration file is missing: about 67 deg across (69 deg for the full 13 MP width).
NOMINAL_HFOV_43 = math.radians(67.0)


@dataclass(frozen=True)
class CameraModel:
    name: str
    width: int             # preview size in px (what the detector's boxes refer to)
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_map: str         # "centre_square": preview = centre square of a wider depth frame
                           # "scale": preview and depth frame show the same view

    @property
    def hfov(self):
        return 2.0 * math.atan(self.width / 2.0 / self.fx)

    @property
    def vfov(self):
        return 2.0 * math.atan(self.height / 2.0 / self.fy)

    def bearing(self, x_px):
        """Bearing (rad, left positive) of preview column x_px."""
        return -math.atan((x_px - self.cx) / self.fx)

    def on_edge(self, x_px, y_px, w_px, h_px, margin=EDGE_PX):
        """True if the box touches the preview border: the object is cut off."""
        return (x_px - w_px / 2.0 <= margin or x_px + w_px / 2.0 >= self.width - margin or
                y_px - h_px / 2.0 <= margin or y_px + h_px / 2.0 >= self.height - margin)

    def depth_window(self, x_px, y_px, w_px, h_px, W, H):
        """Preview box -> (x0, x1, y0, y1) in a W x H depth image aligned to the colour camera."""
        if self.depth_map == "centre_square":
            sc = H / float(self.height)
            sx = sy = sc
            xoff = (W - H) / 2.0
        else:
            sx, sy = W / float(self.width), H / float(self.height)
            xoff = 0.0
        cx, cy = xoff + x_px * sx, y_px * sy
        hw, hh = (w_px / 2.0) * sx, (h_px / 2.0) * sy
        return (max(0, int(cx - hw)), min(W, int(cx + hw)),
                max(0, int(cy - hh)), min(H, int(cy + hh)))

    def to_dict(self):
        return dict(name=self.name, width=self.width, height=self.height, fx=self.fx, fy=self.fy,
                    cx=self.cx, cy=self.cy, depth_map=self.depth_map)


# From /oakd/rgb/camera_info (fx 1002.91, cx 653.62): fx = 1002.91*416/720,
# cx = (653.62 - 280)*416/720; measured on the robot 2026-11-26 (tb4_claude_nav CAM_FX).
LEGACY = CameraModel("legacy", 416, 416, 579.45, 579.45, 215.86, 208.0, "centre_square")


def nominal_43(width, height):
    """A 4:3 preview with the nominal field of view and the principal point at the centre."""
    fx = (width / 2.0) / math.tan(NOMINAL_HFOV_43 / 2.0)
    return CameraModel("wide43-nominal", int(width), int(height), fx, fx,
                       width / 2.0, height / 2.0, "scale")


def intrinsics_path():
    return os.environ.get("TB4_CAM_INTRINSICS",
                          os.path.join(tempfile.gettempdir(), "tb4_cam_intrinsics.json"))


def load_intrinsics(path=None):
    """The model the camera node wrote, or None if missing or unreadable."""
    try:
        with open(path or intrinsics_path()) as f:
            d = json.load(f)
        return CameraModel(str(d.get("name", "wide43")), int(d["width"]), int(d["height"]),
                           float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]),
                           str(d.get("depth_map", "scale")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_intrinsics(model, path=None):
    path = path or intrinsics_path()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(model.to_dict(), f)
    os.replace(tmp, path)
    return path


def for_frame(width, height, path=None):
    """The camera model for a preview frame of this size: LEGACY for 416 x 416; the
    node's calibrated model when its size matches; the nominal 4:3 view for any
    other 4:3 size; None if the size is not recognised (keep the current model)."""
    width, height = int(width), int(height)
    if (width, height) == (LEGACY.width, LEGACY.height):
        return LEGACY
    cal = load_intrinsics(path)
    if cal is not None and (cal.width, cal.height) == (width, height):
        return cal
    if height > 0 and abs(width / float(height) - 4.0 / 3.0) < 0.02:
        return nominal_43(width, height)
    return None
