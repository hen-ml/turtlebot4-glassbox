#!/usr/bin/env python3
"""Offline tests for the camera profiles: camera_model, the stage-A driver profile,
the 4:3 camera node's helpers and pipeline (object_detection/oakd_ball_node.py),
and the navigator's detection path with a 4:3 preview. No camera, no ROS.

Run:  python3 tests/test_camera.py
The pipeline tests need the depthai Python package (pip install "depthai<3");
they are skipped without it. TB4_TEST_BLOBS=<dir> also builds against real blobs.
"""
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from test_push_to_goal import tb4                    # noqa: E402  (stubs ROS on import)
import camera_model as CM                            # noqa: E402
import capture_pose as CP                            # noqa: E402

spec = importlib.util.spec_from_file_location("oakd_ball_node", os.path.join(ROOT, "object_detection", "oakd_ball_node.py"))
OBN = importlib.util.module_from_spec(spec)
sys.modules["oakd_ball_node"] = OBN                  # dataclasses look the module up by name
spec.loader.exec_module(OBN)

try:
    import depthai as dai                            # noqa: F401
    HAVE_DAI = True
except Exception:                                    # noqa: BLE001
    HAVE_DAI = False


def old_depth_window(x_px, y_px, w_px, h_px, W, H):
    """_p25_depth's window as it was before camera_model (416 centre square of a wider frame)."""
    sc = H / 416.0; xoff = (W - H) / 2.0
    cx = xoff + x_px * sc; cy = y_px * sc
    hw = (w_px / 2.0) * sc; hh = (h_px / 2.0) * sc
    return max(0, int(cx - hw)), min(W, int(cx + hw)), max(0, int(cy - hh)), min(H, int(cy + hh))


class TestLegacyUnchanged(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(CM.LEGACY.fx, tb4.CAM_FX)
        self.assertEqual(CM.LEGACY.fx, CP.PREVIEW_FX)
        self.assertEqual(CM.LEGACY.cx, tb4.CAM_CX)
        self.assertEqual((CM.LEGACY.width, CM.LEGACY.height), (tb4.PREVIEW_PX, tb4.PREVIEW_PX))
        self.assertIs(tb4._cam, CM.LEGACY)            # the navigator starts on the legacy geometry
        self.assertAlmostEqual(math.degrees(CM.LEGACY.hfov), 39.5, delta=0.1)

    def test_depth_window_matches_the_old_code(self):
        for box in ((208, 208, 24, 24), (391, 260, 48, 106), (5, 410, 30, 30), (300.7, 120.2, 77.5, 51.1)):
            for W, H in ((1280, 720), (640, 360)):
                self.assertEqual(CM.LEGACY.depth_window(*box, W, H), old_depth_window(*box, W, H))

    def test_bearing_and_edge_match(self):
        for x in (0.0, 100.0, 215.86, 333.3, 416.0):
            self.assertEqual(CM.LEGACY.bearing(x), -math.atan((x - tb4.CAM_CX) / tb4.CAM_FX))
        for box in ((391, 260, 48, 106), (27, 284, 54, 63), (208, 390, 60, 60), (299, 260, 48, 48), (208, 208, 24, 24)):
            self.assertEqual(CM.LEGACY.on_edge(*box), tb4._box_on_edge(*box))


class TestCameraModel(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.join(tempfile.mkdtemp(), "intr.json")

    def test_for_frame(self):
        self.assertIs(CM.for_frame(416, 416, path=self.tmp), CM.LEGACY)
        nom = CM.for_frame(416, 312, path=self.tmp)          # no calibration file: nominal 4:3
        self.assertEqual((nom.width, nom.height, nom.depth_map), (416, 312, "scale"))
        self.assertAlmostEqual(math.degrees(nom.hfov), 67.0, places=3)
        self.assertIsNone(CM.for_frame(640, 360, path=self.tmp))     # 16:9: not a known geometry
        cal = CM.CameraModel("wide43", 416, 312, 330.0, 331.0, 210.0, 150.0, "scale")
        CM.save_intrinsics(cal, self.tmp)
        self.assertEqual(CM.for_frame(416, 312, path=self.tmp), cal)
        self.assertEqual(CM.for_frame(512, 384, path=self.tmp).name, "wide43-nominal")   # size differs

    def test_scale_depth_window(self):
        m = CM.nominal_43(416, 312)
        self.assertEqual(m.depth_window(208, 156, 416, 312, 320, 240), (0, 320, 0, 240))
        self.assertEqual(m.depth_window(104, 78, 52, 39, 320, 240), (60, 100, 45, 75))

    def test_on_edge_uses_both_sides(self):
        m = CM.nominal_43(416, 312)
        self.assertTrue(m.on_edge(208, 290, 40, 40))          # touches the bottom of a 312 px frame
        self.assertFalse(m.on_edge(208, 250, 40, 40))         # fine in 312, would be fine in 416 too
        self.assertTrue(tb4._box_on_edge(208, 290, 40, 40, size=416, height=312))
        self.assertFalse(tb4._box_on_edge(208, 290, 40, 40))  # the legacy call: 416 square


class TestNodeHelpers(unittest.TestCase):
    def test_preview_and_letterbox(self):
        self.assertEqual(OBN.preview_size_for(416, 416), (416, 312))
        self.assertEqual(OBN.preview_size_for(512, 384), (512, 384))
        self.assertEqual(OBN.letterbox(416, 312, 416, 416), (1.0, 0.0, 52.0))
        self.assertEqual(OBN.letterbox(512, 384, 512, 384), (1.0, 0.0, 0.0))

    def test_nn_box_round_trip(self):
        lb = OBN.letterbox(416, 312, 416, 416)
        x0, y0, x1, y1 = 100.0, 20.0, 160.0, 90.0            # a box in preview px
        n = ((x0 + lb[1]) / 416, (y0 + lb[2]) / 416, (x1 + lb[1]) / 416, (y1 + lb[2]) / 416)
        cx, cy, w, h = OBN.nn_box_to_preview(*n, 416, 416, lb, 416, 312)
        self.assertAlmostEqual(cx, 130.0); self.assertAlmostEqual(cy, 55.0)
        self.assertAlmostEqual(w, 60.0); self.assertAlmostEqual(h, 70.0)
        # a box reaching into the padding is clipped to the image
        cx, cy, w, h = OBN.nn_box_to_preview(0.4, 0.05, 0.6, 0.3, 416, 416, lb, 416, 312)
        self.assertAlmostEqual(cy - h / 2, 0.0)

    def test_preview_intrinsics(self):
        K = [[800.0, 0, 526.0], [0, 800.0, 390.0], [0, 0, 1]]           # ISP 1052 x 780
        fx, fy, cx, cy = OBN.preview_intrinsics(K, 1052, 780, 416, 312)
        self.assertAlmostEqual(fx, 320.0); self.assertAlmostEqual(fy, 320.0)
        self.assertAlmostEqual(cx, 208.0); self.assertAlmostEqual(cy, 156.0)

    def test_clock_and_names(self):
        self.assertAlmostEqual(OBN.device_to_wall(100.0, 100.25, 5000.0), 4999.75)
        self.assertEqual(OBN.sensor_name("13MP"), "THE_13_MP")
        self.assertEqual(OBN.sensor_name("12mp"), "THE_12_MP")
        self.assertEqual(OBN.sensor_name("720P"), "THE_720_P")
        self.assertEqual(OBN.sensor_name("1352x1012"), "THE_1352X1012")
        self.assertEqual(OBN.sensor_name("THE_4_K"), "THE_4_K")

    def test_config_from_env(self):
        c = OBN.Config.from_env({"TB4_OAKD_MODEL": "yolov8s_416_fixed_6shave", "TB4_OAKD_FPS": "12",
                                 "TB4_OAKD_ISP": "1/2", "TB4_OAKD_FOCUS": "130", "TB4_OAKD_DEPTH": "640x480",
                                 "TB4_OAKD_NN_THREADS": "1"})
        self.assertEqual((c.fps, c.isp, c.focus, c.depth_size, c.nn_threads), (12.0, (1, 2), 130, (640, 480), 1))
        self.assertEqual(len(c.nn_config["labels"]), 80)
        self.assertEqual(c.nn_config["labels"][32], "sports ball")
        d = OBN.Config.from_env({"TB4_OAKD_MODEL": "x"})
        self.assertEqual((d.fps, d.sensor, d.isp, d.ae_limit_us, d.focus, d.usb2, d.nn_threads),
                         (10.0, "13MP", (1, 4), 8000, None, True, 2))

    def test_active_drive(self):
        root = tempfile.mkdtemp()
        self.assertIsNone(OBN.active_drive(root))
        a = os.path.join(root, "drive_20261209_100000"); os.makedirs(a)
        self.assertEqual(OBN.active_drive(root), a)
        with open(os.path.join(a, "END.json"), "w") as f:
            f.write("{}")
        self.assertIsNone(OBN.active_drive(root))

    def test_optical_point(self):
        m = CM.CameraModel("t", 416, 312, 320.0, 320.0, 208.0, 156.0, "scale")
        x, y, z = OBN.optical_point(m, 528.0, 156.0, 2.0)
        self.assertAlmostEqual(x, 2.0); self.assertAlmostEqual(y, 0.0); self.assertAlmostEqual(z, 2.0)


class TestFrameRecorder(unittest.TestCase):
    def test_frames_and_detections_are_paired_by_sequence(self):
        try:
            import numpy as np
            import cv2                                # noqa: F401
        except ImportError:
            self.skipTest("needs numpy + cv2")
        root = tempfile.mkdtemp()
        drive = os.path.join(root, "drive_20261209_100000"); os.makedirs(drive)
        rec = OBN.FrameRecorder(root, dict(camera="x"))
        img = np.zeros((312, 416, 3), np.uint8)
        exp = dict(exp_us=8000, iso=400, lens=130)
        rec.frame(1, img, 10.0, exp, np.full((240, 320), 1000, np.uint16))
        rec.dets(1, [dict(label="sports ball")])
        rec.dets(3, [dict(label="person")])           # before its frame
        rec.frame(2, img, 10.1, exp)
        rec.frame(3, img, 10.2, exp)
        rec.flush()
        rows = [json.loads(l) for l in open(os.path.join(drive, "cam", "frames.jsonl"))]
        by = {r["seq"]: r for r in rows}
        self.assertEqual(by[1]["dets"][0]["label"], "sports ball")
        self.assertTrue(by[1]["depth"])
        self.assertIsNone(by[2]["dets"])              # the network skipped it
        self.assertEqual(by[3]["dets"][0]["label"], "person")
        for s in (1, 2, 3):
            self.assertTrue(os.path.exists(os.path.join(drive, "cam", f"f_{s:07d}.jpg")))
        self.assertTrue(os.path.exists(os.path.join(drive, "cam", "meta.json")))


class TestWeakBoxes(unittest.TestCase):
    """The node records boxes down to record_conf but publishes only the model's threshold."""

    def cfg(self, **kw):
        return OBN.Config(model="test", nn_config=OBN.load_nn_config("none"), **kw)

    def test_device_threshold(self):
        self.assertEqual(OBN.device_conf(self.cfg()), 0.10)
        self.assertEqual(OBN.device_conf(self.cfg(record=False)), 0.3)     # nothing to record
        self.assertEqual(OBN.device_conf(self.cfg(record_conf=0.5)), 0.3)  # never above published

    def test_from_env(self):
        c = OBN.Config.from_env({"TB4_OAKD_MODEL": "none", "TB4_OAKD_RECORD_CONF": "0.05"})
        self.assertEqual(c.record_conf, 0.05)
        self.assertEqual(OBN.Config.from_env({"TB4_OAKD_MODEL": "none"}).record_conf, 0.10)

    def test_rows_keep_raw_score_for_the_publish_test(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs numpy")
        info = dict(nn_input=(416, 416), preview=(416, 312), letterbox=OBN.letterbox(416, 312, 416, 416))
        cam = CM.nominal_43(416, 312)
        d = lambda conf, lab=32: _ns(xmin=0.4, ymin=0.4, xmax=0.5, ymax=0.5, confidence=conf, label=lab)
        depth = np.full((240, 320), 1500, np.uint16)
        rows = OBN.detection_rows([d(0.2996), d(0.12, 0), d(0.81), d(0.5, 999)],
                                  OBN.load_nn_config("none")["labels"], info, cam, depth)
        self.assertEqual([r["label"] for r, _ in rows], ["sports ball", "person", "sports ball", "999"])
        self.assertEqual(rows[0][0]["conf"], 0.3)                # rounded in the record...
        pub = [r for r, raw in rows if raw[0] >= 0.3]
        self.assertEqual([r["conf"] for r in pub], [0.81, 0.5])  # ...but 0.2996 is not published
        self.assertAlmostEqual(rows[0][0]["z"], 1.5)
        self.assertAlmostEqual(rows[0][0]["y"], (0.45 * 416 - 52) , places=1)  # letterbox removed
        self.assertIsNone(OBN.detection_rows([d(0.9)], ["a"] * 80, info, cam)[0][0]["z"])

    @unittest.skipUnless(HAVE_DAI, "depthai not installed")
    def test_pipeline_reports_both_thresholds(self):
        _, info = OBN.build_pipeline(self.cfg(), blob_path=None, nn_input=(416, 416))
        self.assertEqual((info["device_conf"], info["publish_conf"]), (0.10, 0.3))


class TestDeskViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = importlib.util.spec_from_file_location("oak_desk", os.path.join(ROOT, "devtools", "oak_desk.py"))
        cls.D = importlib.util.module_from_spec(s)
        s.loader.exec_module(cls.D)

    def test_rate_meter(self):
        m = self.D.RateMeter(window=2.0)
        self.assertEqual(m.rate(), 0.0)
        for i in range(31):
            m.tick(i * 0.1)
        self.assertAlmostEqual(m.rate(), 10.0)               # only the last 2 s count

    def test_exposure_cycle(self):
        self.assertEqual(self.D.next_cap(8000), 16000)
        self.assertEqual(self.D.next_cap(16000), 0)
        self.assertEqual(self.D.next_cap(1234), 0)

    def test_sharpness_and_draw(self):
        try:
            import numpy as np
            import cv2
        except ImportError:
            self.skipTest("needs numpy + cv2")
        img = np.zeros((312, 416, 3), np.uint8)
        img[::4] = 255                                        # stripes: sharp
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (15, 15), 5)
        box = (200, 150, 60, 60)
        self.assertGreater(self.D.sharpness(gray, box), 10 * self.D.sharpness(blur, box))
        self.assertIsNone(self.D.sharpness(gray, (2, 2, 4, 4)))
        info = dict(preview=(416, 312), nn_input=(416, 416), letterbox=(1.0, 0.0, 52.0), isp=(1052, 780),
                    sensor="THE_13_MP", publish_conf=0.3, device_conf=0.1)
        cam = CM.nominal_43(416, 312)
        rows = [dict(label="sports ball", conf=0.8, x=200, y=150, w=40, h=40, edge=False, z=1.2, sharp=55.0),
                dict(label="person", conf=0.15, x=10, y=150, w=20, h=80, edge=True, z=None)]
        out = self.D.draw(np.zeros((312, 416, 3), np.uint8), rows, cam, info, "status")
        self.assertGreater(int(out.sum()), 0)
        self.assertIn("published >= 0.30", self.D.describe(info, cam))
        self.assertIn("letterboxed", self.D.describe(info, cam))

    def test_args_override_env(self):
        a = self.D.parse_args(["--fps", "15", "--isp", "1/3", "--ae-limit-us", "0", "--record-conf", "0.2"])
        cfg = self.D.config_from_args(a)
        self.assertEqual((cfg.fps, cfg.isp, cfg.ae_limit_us, cfg.record_conf, cfg.record), (15.0, (1, 3), 0, 0.2, True))

    @unittest.skipUnless(HAVE_DAI, "depthai not installed")
    def test_control_input_reaches_the_colour_camera(self):
        cfg = OBN.Config(model="test", nn_config=OBN.load_nn_config("none"))
        p, _ = OBN.build_pipeline(cfg, blob_path=None, nn_input=(416, 416))
        self.D.add_control(p)
        self.assertIn("XLinkIn", [n.getName() for n in p.getAllNodes()])


@unittest.skipUnless(HAVE_DAI, "depthai not installed")
class TestPipeline(unittest.TestCase):
    def cfg(self, **kw):
        return OBN.Config(model="test", nn_config=OBN.load_nn_config("none"), **kw)

    def test_letterboxed_for_square_blobs(self):
        p, info = OBN.build_pipeline(self.cfg(), blob_path=None, nn_input=(416, 416))
        self.assertEqual(info["preview"], (416, 312))
        self.assertEqual(info["isp"], (1052, 780))     # 13 MP sensor / 4
        self.assertEqual(info["letterbox"], (1.0, 0.0, 52.0))
        names = [n.getName() for n in p.getAllNodes()]
        self.assertIn("ImageManip", names)
        self.assertEqual(sorted(n for n in names if n == "MonoCamera"), ["MonoCamera", "MonoCamera"])

    def test_native_43_blob(self):
        p, info = OBN.build_pipeline(self.cfg(sensor="12MP"), blob_path=None, nn_input=(512, 384))
        self.assertEqual(info["preview"], (512, 384))
        self.assertEqual(info["isp"], (1014, 760))
        self.assertNotIn("ImageManip", [n.getName() for n in p.getAllNodes()])

    def test_real_blobs(self):
        d = os.environ.get("TB4_TEST_BLOBS")
        if not d:
            self.skipTest("TB4_TEST_BLOBS not set")
        for name in ("yolov5mu_416_5shave", "yolov8s_416_fixed_6shave"):
            path = os.path.join(d, name + ".blob")
            if os.path.exists(path):
                _, info = OBN.build_pipeline(self.cfg(), blob_path=path)
                self.assertEqual(info["nn_input"], (416, 416))
                self.assertEqual(info["preview"], (416, 312))


class TestLaunchProfiles(unittest.TestCase):
    LEGACY = {
        'camera.i_pipeline_type': 'RGBD', 'camera.i_nn_type': 'spatial', 'camera.i_enable_imu': False,
        'camera.i_enable_ir': False, 'camera.i_usb_speed': 'HIGH', 'camera.i_enable_diagnostics': False,
        'nn.i_num_inference_threads': 2, 'nn.i_enable_passthrough': False, 'rgb.i_fps': 2.0,
        'rgb.i_low_bandwidth': False, 'rgb.i_resolution': '720P', 'rgb.i_preview_size': 416,
        'rgb.i_enable_preview': True, 'rgb.i_publish_topic': True, 'stereo.i_fps': 2.0,
        'stereo.i_low_bandwidth': False,
    }

    @classmethod
    def setUpClass(cls):
        for name in ("launch", "launch_ros", "launch_ros.actions", "launch_ros.descriptions"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["launch"].LaunchDescription = lambda xs: xs
        sys.modules["launch_ros.actions"].ComposableNodeContainer = lambda *a, **k: k
        sys.modules["launch_ros.descriptions"].ComposableNode = lambda *a, **k: k
        s = importlib.util.spec_from_file_location("oakd_launch", os.path.join(ROOT, "object_detection", "oakd_rgbd.launch.py"))
        cls.L = importlib.util.module_from_spec(s)
        s.loader.exec_module(cls.L)

    def test_legacy_is_the_study_configuration(self):
        self.assertEqual(self.L.driver_params("legacy"), self.LEGACY)

    def test_fast_changes_only_rate_and_full_colour(self):
        fast = self.L.driver_params("fast", fps=8)
        diff = {k: v for k, v in fast.items() if self.LEGACY.get(k) != v}
        self.assertEqual(diff, {'rgb.i_fps': 8.0, 'stereo.i_fps': 8.0, 'rgb.i_publish_topic': False})
        self.assertTrue(fast['rgb.i_enable_preview'])          # the navigator reads the preview

    def test_profile_names(self):
        old = os.environ.get("TB4_OAKD_PROFILE")
        try:
            os.environ["TB4_OAKD_PROFILE"] = "wide43"
            with self.assertRaises(RuntimeError):
                self.L.profile()
            os.environ.pop("TB4_OAKD_PROFILE")
            self.assertEqual(self.L.profile(), "legacy")
        finally:
            if old is not None:
                os.environ["TB4_OAKD_PROFILE"] = old


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def _det_msg(label, score, x, y, w, h, stamp):
    hyp = _ns(hypothesis=_ns(class_id=label, score=score), pose=_ns(pose=_ns(position=_ns(x=0.0, y=0.0, z=0.0))))
    d = _ns(results=[hyp], bbox=_ns(center=_ns(position=_ns(x=x, y=y)), size=_ns(x=w, y=h)))
    return _ns(header=_ns(stamp=_ns(sec=int(stamp), nanosec=int((stamp % 1) * 1e9))), detections=[d])


class TestNavigatorWith43Preview(unittest.TestCase):
    def setUp(self):
        self._saved = tb4._cam
        os.environ["TB4_CAM_INTRINSICS"] = os.path.join(tempfile.mkdtemp(), "intr.json")

    def tearDown(self):
        tb4._use_camera_geometry(416, 416)
        os.environ.pop("TB4_CAM_INTRINSICS", None)
        self.assertIs(tb4._cam, CM.LEGACY)

    def _nn_cb(self, msg):
        import numpy as np
        fake = types.SimpleNamespace(_depth=None, _depth_hist=CP.Stamped(6))
        fake._p25_depth = types.MethodType(tb4.NavNode._p25_depth, fake)
        depth = np.zeros((240, 320), np.uint16)
        depth[90:150, 120:200] = 1500                 # an object 1.5 m away in the middle of the view
        fake._depth = depth
        tb4.NavNode._nn_cb(fake, msg)
        return tb4._get("detections")

    def test_switch_and_detect(self):
        cal = CM.CameraModel("wide43", 416, 312, 300.0, 300.0, 200.0, 150.0, "scale")
        CM.save_intrinsics(cal)
        tb4._use_camera_geometry(416, 312)
        self.assertEqual(tb4._cam, cal)
        self.assertEqual((tb4._get("cam_w"), tb4._get("cam_h"), tb4._get("cam_profile")), (416, 312, "wide43"))
        n0 = tb4._get("nn_frames")
        import time as _t
        dets = self._nn_cb(_det_msg("sports ball", 0.8, 208.0, 156.0, 40.0, 40.0, _t.time() - 0.1))
        self.assertEqual(tb4._get("nn_frames"), n0 + 1)
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertEqual(d["label"], "sports ball")              # the node sends label names
        self.assertAlmostEqual(d["p25_dist"], 1.5)               # depth mapped by plain scaling
        self.assertAlmostEqual(math.atan2(d["y_loc"], d["x_loc"]), -math.atan((208.0 - 200.0) / 300.0), places=6)
        self.assertEqual(d["fx"], 300.0)
        self.assertFalse(d["edge"])
        # a box at the bottom of the 312 px frame is cut off (in a 416 square it would not be)
        dets = self._nn_cb(_det_msg("sports ball", 0.8, 208.0, 290.0, 40.0, 40.0, _t.time() - 0.1))
        self.assertTrue(dets[0]["edge"])

    def test_ball_sizer_uses_the_sightings_fx(self):
        s = CP.BallSizer(min_n=1)
        dia = s.add(dict(w_px=CP.BOX_K * 300.0 * 0.2 / 1.0, dist=1.0, fx=300.0))
        self.assertAlmostEqual(dia, 0.2)
        dia = s.add(dict(w_px=CP.BOX_K * CP.PREVIEW_FX * 0.2 / 1.0, dist=1.0))   # legacy: no fx in the sighting
        self.assertAlmostEqual(dia, 0.2)


class TestBenchSpinPolicy(unittest.TestCase):
    def test_passes_the_policy_check_and_finishes_inside_a_run(self):
        from evo.policy_api import Obs, clamp_cmd, load_policy
        pol = load_policy(os.path.join(ROOT, "devtools", "bench_spin_policy.py"))
        pol.reset((1.0, 0.0))
        yaw, t, rates, done = 0.0, 0.0, set(), False
        while t < 90.0 and not done:
            obs = Obs(t=t, x=0.0, y=0.0, yaw=yaw, ball=None, goal=(1.0, 0.0), bump=False, v=0.0, w=0.0,
                      scan=None, scan_age=0.0)
            v, w, done = clamp_cmd(pol.act(obs), 0.30, 1.0)
            self.assertEqual(v, 0.0)
            if w:
                rates.add(round(w, 1))
            yaw = (yaw + w * 0.1 + math.pi) % (2 * math.pi) - math.pi
            t += 0.1
        self.assertTrue(done)
        self.assertLess(t, 85.0)
        self.assertEqual(rates, {0.3, 0.6, 1.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
