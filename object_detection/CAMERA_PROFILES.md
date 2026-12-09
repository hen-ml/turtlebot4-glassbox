# Camera profiles (OAK-D Lite)

The camera can run in three ways. `legacy` stays the default, so nothing changes
on a robot until someone chooses otherwise. The navigator needs no setting: it
recognises the profile from the size of the preview frames it receives
(`camera_model.py`) and switches its geometry by itself.

| profile | what runs | preview the navigator sees | field of view | frame rate | tested on the robot |
|---|---|---|---|---|---|
| `legacy` | `oakd_rgbd.launch.py` (depthai_ros_driver), as before | 416 x 416, the centre square of a 1280 x 720 frame | 39.5 x 39.5 deg | 2 fps | yes, this is what every past run used |
| `fast` | the same launch; the full-size colour image is no longer published, colour and stereo run faster | 416 x 416, as legacy | as legacy | `TB4_OAKD_FPS`, default 8 | not yet |
| `wide43` | `oakd_ball_node.py`, which drives the camera with depthai directly | 416 x 312, the whole 4:3 sensor | about 67 x 53 deg | `TB4_OAKD_FPS`, default 10 | not yet |

Why bother: the legacy preview is a square cut from the middle of a 16:9 frame,
so it sees less than 40 degrees from top to bottom, and a ball within about half
a metre of the robot falls below the bottom of the image. The sensor itself is
4:3 and sees about 53 degrees from top to bottom. The 2 fps came from bandwidth
settings (USB 2, with full-size colour and depth leaving the camera), not from
the detector, which runs much faster than that on the camera's own chip. `fast`
removes the traffic nobody reads but keeps everything else; `wide43` also
changes the view, so it changes what the robot sees and should be treated as a
new condition in any experiment.

## Choosing a profile

The profile comes from `TB4_OAKD_PROFILE` if it is set, otherwise from the one
line in `object_detection/DEFAULT_PROFILE`, otherwise `legacy`.

Two things start the camera: the `tb4-oakd` service at boot, and the
navigator's camera self-heal, which reruns `run_oakd.sh` with the navigator's
own environment when frames stop arriving. They must agree, or a self-heal will
quietly bring the camera back in a different profile. Either of these keeps
them together:

- **Edit `DEFAULT_PROFILE` on the robot** (simplest for a trial; don't commit it):

  ```bash
  cd ~/Workspace/turtlebot4-glassbox
  echo fast > object_detection/DEFAULT_PROFILE
  sudo systemctl restart tb4-oakd
  ```

- **Or set the variable in both units** with systemd drop-ins:

  ```bash
  sudo systemctl edit tb4-oakd     # add:  [Service]
  sudo systemctl edit tb4-nav      #       Environment=TB4_OAKD_PROFILE=fast
  sudo systemctl restart tb4-oakd tb4-nav
  ```

From a shell, `TB4_OAKD_PROFILE=fast bash object_detection/run_oakd.sh` works
for a quick look, but a later self-heal will fall back to whatever the
navigator was started with.

**Check it took.**

- The camera log (`journalctl -u tb4-oakd`, or `~/oak_rgbd.log` after
  `run_oakd.sh`) starts with `[oakd] profile   : fast` for the launch. For
  `wide43` the node logs a line that starts `usb HIGH; preview 416x312,` and
  goes on with the field of view, the focal length in pixels and the network
  input.
- The navigator logs `camera geometry: wide43 416x312, ...` when the first 4:3
  frame arrives, and `/state` shows `cam_profile`, `cam_w` and `cam_h`.
- `python3 devtools/camera_bench.py measure check 10` prints the frame rate the
  navigator actually receives.

## Rollback

Put `legacy` back (in `DEFAULT_PROFILE`, or remove the line from both
drop-ins) and restart `tb4-oakd` and `tb4-nav`. The navigator returns to the
legacy geometry as soon as a 416 x 416 frame arrives. Nothing on disk is
converted, and every profile uses the same blobs, so switching is a restart,
not a redeploy.

## Before the first `wide43` run

- **depthai for Python, version 2.** The ROS driver ships the C++ library, not
  the Python one. Jazzy runs on Ubuntu 24.04 with Python 3.12, for which there is
  an ARM wheel:

  ```bash
  python3 -m pip install --user --break-system-packages "depthai==2.30.0.0"
  python3 -c "import depthai; print(depthai.__version__)"
  ```

  `--user` installs into `~/.local`; the other flag only lifts Ubuntu's guard
  against pip installing next to system packages. Version 3 of depthai has a
  different API and will not work with this node.
- **Blobs**, as for any profile: `bash object_detection/download_models.sh`.
- **Disk.** While the navigator records a drive, the node also saves every
  camera frame with its detections, exposure and a small depth image to
  `<drive>/cam/`, for training and analysis. Expect roughly 1 MB/s at 10 fps.
  `TB4_OAKD_RECORD=0` turns this off.
- **Weak boxes.** While recording, the network reports boxes down to
  `TB4_OAKD_RECORD_CONF` (0.10) and every one is saved in `frames.jsonl`, but
  only boxes at the model's threshold or above (0.3) are published. The
  camera's NMS keeps the strongest box first, so a weak box never removes a
  strong one: the navigator sees the same boxes as before. The weak boxes are
  material for a filter tuned offline against the lidar. `meta.json` records
  both thresholds (`pipeline.device_conf`, `pipeline.publish_conf`).

The node's other settings, all optional and read from the environment:

| variable | default | what it does |
|---|---|---|
| `TB4_OAKD_MODEL` | `DEFAULT_MODEL` | which blob to load, as for the launch |
| `TB4_OAKD_FPS` | 10 | camera and stereo frame rate |
| `TB4_OAKD_AE_LIMIT_US` | 8000 | longest exposure in microseconds, to limit blur while turning; 0 removes the cap |
| `TB4_OAKD_FOCUS` | autofocus | fixed lens position, 0-255 |
| `TB4_OAKD_SENSOR`, `TB4_OAKD_ISP` | 13MP, 1/4 | sensor mode and on-camera scaling (1052 x 780 before the preview) |
| `TB4_OAKD_DEPTH` | 320x240 | size of the depth image sent over USB |
| `TB4_OAKD_NN_THREADS` | 2 | inference threads; 1 frees shaves if the camera reports it is short of them |
| `TB4_OAKD_RECORD_CONF` | 0.10 | lowest box confidence recorded (never above the published threshold) |
| `TB4_OAKD_USB2` | 1 | keep the USB 2 limit the launch uses; 0 allows USB 3 |

## Bench session

Compare the profiles with the same numbers before any real run uses a new one.
About an hour, with the robot off the dock on the floor where it normally runs.
`devtools/camera_bench.py` talks to the navigator over HTTP only and appends
every result, labelled with the profile in use, to `~/camera_bench.jsonl`.

For each profile, `legacy` first:

1. Switch and restart as above; wait for the `camera geometry` line or check
   `cam_profile` in `/state`.
2. **Still robot.** Put the ball on taped marks straight ahead at 0.3, 0.5, 1
   and 2 m, and once at 1 m about 25 degrees to one side (outside the legacy
   view, inside the 4:3 one). At each mark:

   ```bash
   python3 devtools/camera_bench.py measure "d=0.5 b=0" 20
   ```

3. **Turning.** Copy `devtools/bench_spin_policy.py` to `policies/current.py`,
   put the ball about 1 m away, mark a ball goal anywhere in the web UI (the
   policy ignores it, but the runner needs one) and say "run the policy". The
   robot turns twice on the spot at 0.3, 0.6 and 1.0 rad/s, about 80 s in all.
   Then:

   ```bash
   python3 devtools/camera_bench.py spin ~/policy_runs/<newest>_current.jsonl
   ```

4. **Stability.** Leave the camera running for ten minutes and look through its
   log for `X_LINK` errors and restarts.

Then `python3 devtools/camera_bench.py summary` prints one table for everything.

What to look at:

- **Frame rate and lag.** Whether `fast` and `wide43` reach their target rates
  over USB 2, and how long a frame takes from capture to the navigator.
- **Finding the ball.** The share of frames with the ball, and with the whole
  ball (not touching the image edge), at each distance. The 0.3 and 0.5 m marks
  and the side mark are where `wide43` should differ most.
- **Distance.** Whether the stereo distance agrees with the tape, and how much
  it varies; `wide43` uses a much smaller depth image.
- **Turning.** Sightings per turn at each rate. More frames per second and a
  shorter exposure should both help at 1.0 rad/s.
- **Stability.** Any `X_LINK` error is a reason to lower the frame rate before
  trying anything else.

## At a desk first (optional)

`devtools/oak_desk.py` runs the `wide43` pipeline on a laptop with the camera
plugged in by USB: no robot, no ROS. It shows the preview with boxes (strong
ones thick, weak ones thin and grey, cut-off ones red), the depth overlay, the
frame rate and exposure, and a blur score on the ball's box; `e` cycles the
exposure cap live. It checks the first three `wide43` items below, but not power
or USB stability on the robot. It needs the GUI build of OpenCV
(`opencv-python`, not `-headless`); `--headless 30` prints rates for 30 s
without a window.

## Not yet checked on hardware

The code is tested offline (`tests/test_camera.py`); these need the camera:

- `fast`: whether setting `rgb.i_publish_topic` to false really stops the
  full-size colour stream from crossing USB, and whether depth at full size
  holds up at 8 fps.
- `wide43`: that the 13 MP mode with 1/4 scaling and depth aligned to it starts
  on this camera; that the letterbox from the 416 x 312 preview into the
  416 x 416 network input is centred, as the box mapping assumes; that the
  factory calibration's aspect matches the 4:3 frame (if not, the node logs
  `calibration not usable` and falls back to nominal values, and the navigator's
  geometry line names `wide43-nominal`); and that power and USB stay stable at
  10 fps.
- Which detector a robot actually runs: `DEFAULT_MODEL` names the blob, and the
  camera log prints the one it loaded.
