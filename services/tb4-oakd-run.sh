#!/usr/bin/env bash
# Foreground OAK-D launcher for systemd (unlike run_oakd.sh which detaches).
# systemd owns the process lifetime + restarts it on failure.
set -euo pipefail

# ROS's setup.bash references unbound vars, so relax -u just for the source.
set +u; source /opt/ros/jazzy/setup.bash; set -u

# Portable workspace root — override with TB4_ROOT (the systemd unit sets the
# WorkingDirectory; this keeps a non-default checkout working too).
ROOT=${TB4_ROOT:-$HOME/Workspace/turtlebot4-glassbox}
export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/fastdds_no_shm.xml"
# Preflight: the blobs are Release assets, not committed. Fail with a clear
# pointer instead of letting depthai die on a missing file. The name comes from
# object_detection/DEFAULT_MODEL — the same source oakd_rgbd.launch.py reads — so this
# check can never pass for a blob the launch is not about to load. To run the
# staged YOLOv8s swap under systemd, add
#   Environment=TB4_OAKD_MODEL=yolov8s_416_fixed_6shave
# to tb4-oakd.service (see object_detection/YOLOV8S_SWAP.md).
MODEL="${TB4_OAKD_MODEL:-$(cat "$ROOT/object_detection/DEFAULT_MODEL")}"
# Camera profile (object_detection/CAMERA_PROFILES.md): legacy (default) and fast
# run the depthai_ros_driver launch; wide43 runs object_detection/oakd_ball_node.py.
# The navigator's camera self-heal relaunches run_oakd.sh with ITS environment, so
# set TB4_OAKD_PROFILE for both units (or edit DEFAULT_PROFILE on the robot).
PROFILE="${TB4_OAKD_PROFILE:-$(cat "$ROOT/object_detection/DEFAULT_PROFILE" 2>/dev/null || echo legacy)}"
export TB4_OAKD_PROFILE="$PROFILE"
case "$PROFILE" in
    legacy|fast|wide43) ;;
    *) echo "error: TB4_OAKD_PROFILE=$PROFILE (legacy, fast or wide43)" >&2; exit 1 ;;
esac
if [ ! -f "$ROOT/object_detection/$MODEL.blob" ]; then
    echo "error: object_detection/$MODEL.blob is missing." >&2
    echo "       Fetch the model blobs first:  bash object_detection/download_models.sh" >&2
    exit 1
fi
# Clear any stale container so the USB handle is free (OAK needs ~12s to release).
pkill -9 -f oakd_rgbd.launch 2>/dev/null || true
pkill -9 -f component_container 2>/dev/null || true
pkill -9 -f oakd_ball_node.py 2>/dev/null || true   # one camera owner, whatever ran before
sleep 12
if [ "$PROFILE" = wide43 ]; then
    exec python3 "$ROOT/object_detection/oakd_ball_node.py"
fi
exec ros2 launch "$ROOT/object_detection/oakd_rgbd.launch.py"
