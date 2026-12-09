#!/usr/bin/env python3
"""Camera bench: compare camera profiles on the robot with the same numbers.

Talks to the navigator over HTTP only (TB4_NAV, default http://127.0.0.1:5000),
like goal_cycle.py: no ros2 command-line tools, which disturb the base when they
join the DDS graph, and `ros2 topic hz` misreads under the no-SHM profile anyway.

    # robot still, ball on a taped mark (repeat per distance / bearing / profile)
    python3 devtools/camera_bench.py measure "d=0.5 b=0" 20
    python3 devtools/camera_bench.py summary            # table of everything measured

    # turning: copy bench_spin_policy.py to policies/current.py on the robot,
    # ball ~1 m away, say "run the policy", then
    python3 devtools/camera_bench.py spin ~/policy_runs/<run>.jsonl

`measure` reads one row per detection message (the navigator counts them in
/state `nn_frames`): the detector's real frame rate, the capture-to-arrival lag,
and in how many frames the ball was found, whole or cut off by the image edge,
with its stereo distance. Results are appended to ~/camera_bench.jsonl
(TB4_BENCH_LOG) with the camera profile, so rows from different profiles and
sessions sit in one file.
"""
import json
import os
import statistics as st
import sys
import time
import urllib.request

NAV = os.environ.get("TB4_NAV", "http://127.0.0.1:5000")
LOG = os.path.expanduser(os.environ.get("TB4_BENCH_LOG", "~/camera_bench.jsonl"))


def state(timeout=3):
    with urllib.request.urlopen(NAV + "/state", timeout=timeout) as r:
        return json.load(r)


def _is_ball(d):
    lbl = (d.get("label") or "").lower()
    return "ball" in lbl or "apple" in lbl


def _q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def measure(label, seconds=20.0, hz=25.0):
    s0 = state()
    n0, t0 = s0.get("nn_frames"), time.time()
    if n0 is None:
        sys.exit("this navigator does not report nn_frames: update the robot code first")
    frames, last_cap = [], s0.get("nn_t_cap")
    while time.time() - t0 < seconds:
        time.sleep(1.0 / hz)
        s = state()
        if s.get("nn_t_cap") == last_cap:
            continue
        last_cap = s.get("nn_t_cap")
        balls = [d for d in s.get("detections") or [] if _is_ball(d)]
        b = min(balls, key=lambda d: d.get("dist") or 9e9) if balls else None
        frames.append(dict(lag=s.get("cam_lag"), ball=b is not None, edge=bool(b and b.get("edge")),
                           dist=(b.get("dist_cap") or b.get("dist")) if b else None))
    s1 = state()
    dt = time.time() - t0
    n_msgs = s1["nn_frames"] - n0
    lags = [f["lag"] for f in frames if f["lag"] is not None]
    dists = [f["dist"] for f in frames if f["dist"] is not None and not f["edge"]]
    row = dict(t=round(t0, 1), label=label, profile=s1.get("cam_profile"), preview=[s1.get("cam_w"), s1.get("cam_h")],
               seconds=round(dt, 1), fps=round(n_msgs / dt, 2), frames_seen=len(frames),
               ball=sum(f["ball"] for f in frames), whole=sum(f["ball"] and not f["edge"] for f in frames),
               lag_med=(round(st.median(lags), 3) if lags else None), lag_p90=(round(_q(lags, 0.9), 3) if lags else None),
               dist_med=(round(st.median(dists), 3) if dists else None),
               dist_sd=(round(st.pstdev(dists), 3) if len(dists) > 1 else None))
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))
    if len(frames) < 0.8 * n_msgs:
        print(f"note: saw {len(frames)} of {n_msgs} detection messages; recall is over the ones seen")
    return row


def summary(path=LOG):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    print(f"{'profile':>14} {'label':>16} {'fps':>5} {'lag':>5} {'ball/frame':>10} {'whole':>6} {'dist':>6} {'sd':>5}")
    for r in rows:
        n = max(r["frames_seen"], 1)
        print(f"{str(r['profile']):>14} {r['label']:>16} {r['fps']:5.1f} {str(r['lag_med']):>5} "
              f"{r['ball'] / n:10.2f} {r['whole'] / n:6.2f} {str(r['dist_med']):>6} {str(r['dist_sd']):>5}")


def spin(path):
    """Sightings per turn at each commanded rate, from a RUN_POLICY log of bench_spin_policy.py."""
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ticks = [r for r in rows if "kind" not in r]
    by_w, prev_age = {}, None
    for r in ticks:
        w = round(abs(r.get("w") or 0.0), 1)
        if w < 0.05:
            continue
        e = by_w.setdefault(w, dict(t=0.0, sightings=0, turned=0.0, w_meas=[]))
        e["t"] += 0.1
        e["turned"] += abs(r.get("w_meas") or 0.0) * 0.1
        e["w_meas"].append(abs(r.get("w_meas") or 0.0))
        b = r.get("ball")
        age = b.get("age") if b else None
        if age is not None and (prev_age is None or age + 1e-3 < prev_age):
            e["sightings"] += 1
        prev_age = age
    print(f"{'w cmd':>6} {'w meas':>7} {'turns':>6} {'sightings':>9} {'per turn':>8}")
    for w, e in sorted(by_w.items()):
        turns = e["turned"] / (2 * 3.14159)
        print(f"{w:6.1f} {st.median(e['w_meas']):7.2f} {turns:6.2f} {e['sightings']:9d} "
              f"{(e['sightings'] / turns if turns > 0.1 else float('nan')):8.1f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("measure", "summary", "spin"):
        sys.exit(__doc__)
    if a[0] == "measure":
        measure(a[1] if len(a) > 1 else "unlabelled", float(a[2]) if len(a) > 2 else 20.0)
    elif a[0] == "summary":
        summary(a[1] if len(a) > 1 else LOG)
    else:
        spin(a[1])
