"""Bench controller for RUN_POLICY: turn in place at a few rates, then stop.

Copy to policies/current.py on the robot, put the ball about 1 m away, and say
"run the policy". Each rate gets two full turns (counter-clockwise), so the ball
crosses the camera's view twice per rate; devtools/camera_bench.py spin <log>
counts the sightings per turn at each rate from the run's ~/policy_runs log.
It never drives forward and ignores the goal, but RUN_POLICY will not start
without one: tick "Ball goal" and click anywhere on the BEV first.
"""

RATES = (0.3, 0.6, 1.0)     # rad/s (RUN_POLICY clamps to 1.0)
TURNS = 2.0
PAUSE = 1.5                 # s still between rates, so each rate starts from rest


class Policy:
    def reset(self, goal):
        self.i = 0
        self.turned = 0.0
        self.prev_yaw = None
        self.pause_until = None

    def act(self, obs):
        if self.prev_yaw is not None:
            d = obs.yaw - self.prev_yaw
            while d > 3.141592653589793:
                d -= 6.283185307179586
            while d < -3.141592653589793:
                d += 6.283185307179586
            self.turned += abs(d)
        self.prev_yaw = obs.yaw
        if self.pause_until is not None:
            if obs.t < self.pause_until:
                return 0.0, 0.0
            self.pause_until = None
        if self.i >= len(RATES):
            return {"v": 0.0, "w": 0.0, "done": True}
        if self.turned >= TURNS * 6.283185307179586:
            self.i += 1
            self.turned = 0.0
            self.pause_until = obs.t + PAUSE
            return 0.0, 0.0
        return 0.0, RATES[self.i]


def make_policy():
    return Policy()
