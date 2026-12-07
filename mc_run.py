"""Monte Carlo runs at the intersection (Stage 1 baseline).

The simulation itself (ego policy, sensor noise, failure check) is copied unchanged
from monte_carlo.py / monte_carlo_100.py. New around it:
- scenario and start-distance windows are command-line arguments (no file edits)
- every run has its own seed, so any single run can be repeated exactly
- one row per run (start state, exit arms, minimum distance), saved in chunks
- start speeds as arguments (--ego-speed, --intruder-speed)
- data-based start states from a file (--starts, drawn beforehand from the density model)

Example (Mac, small test):
    python mc_run.py --scenario north --runs 200 --workers 4 --out ../data/simulation_test
Example (HPC): see hpc/mc_job.sh
"""
import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

ARMS = {"south": 0, "west": 1, "north": 2, "east": 3}
PERTURBATION_SCALE = 0.15         # sensor noise std = 1 / 0.15, as in monte_carlo.py
N_STEPS = 24                      # 1 start observation + 23 steps, as in monte_carlo.py
ENV_SETTINGS = {}                 # filled in each worker by init_worker()


# ---------------------------------------------------------------------------
# Geometry helpers: unchanged copy from monte_carlo.py
# ---------------------------------------------------------------------------
def point_to_segment_distance(p, v, w):
    """Returns the minimum distance between point p and line segment vw."""
    l2 = np.sum((w - v)**2)  # length squared of segment vw
    if l2 == 0:
        return np.linalg.norm(p - v)  # v == w case
    t = max(0, min(1, np.dot(p - v, w - v) / l2))
    projection = v + t * (w - v)  # projection falls on segment
    return np.linalg.norm(p - projection)


def project_polygon(polygon, axis):
    min_p, max_p = None, None
    for p in polygon:
        projected = p.dot(axis)
        if min_p is None or projected < min_p:
            min_p = projected
        if max_p is None or projected > max_p:
            max_p = projected
    return min_p, max_p


def interval_distance(min_a: float, max_a: float, min_b: float, max_b: float):
    """
    Calculate the distance between [minA, maxA] and [minB, maxB]
    The distance will be negative if the intervals overlap
    """
    return min_b - max_a if min_a < min_b else min_a - max_b


def minimum_separating_distance(a, b):
    """
    Computes minimum separating distance between a and b.

    See https://www.codeproject.com/Articles/15573/2D-Polygon-Collision-Detection
    """
    intersecting = True
    for polygon in [a, b]:
        for p1, p2 in zip(polygon, polygon[1:]):
            normal = np.array([-p2[1] + p1[1], p2[0] - p1[0]])
            normal /= np.linalg.norm(normal)
            min_a, max_a = project_polygon(a, normal)
            min_b, max_b = project_polygon(b, normal)

            if interval_distance(min_a, max_a, min_b, max_b) > 0:
                intersecting = False

    if intersecting:
        return 0

    min_distance = float('inf')
    # Check vertex-vertex distances between the two polygons
    for vertex_a in a:
        for vertex_b in b:
            distance = np.linalg.norm(vertex_a - vertex_b)
            min_distance = min(min_distance, distance)

    # Check vertex-edge distances between the two polygons
    for i in range(len(a) - 1):
        p1, p2 = a[i], a[(i + 1)]
        for j in range(len(b) - 1):
            q1, q2 = b[j], b[(j + 1)]
            for point in [np.array(p1), np.array(p2)]:
                min_distance = min(min_distance, point_to_segment_distance(point, np.array(q1), np.array(q2)))
            for point in [np.array(q1), np.array(q2)]:
                min_distance = min(min_distance, point_to_segment_distance(point, np.array(p1), np.array(p2)))

    return min_distance


def desired_gap(ego_vehicle, intruder_vehicle, velocity_disturbance):
    d0 = 25.0
    tau = 5.7
    ab = 15.0

    intruder_velocity = intruder_vehicle.velocity.copy()
    if velocity_disturbance is not None:
        intruder_velocity += velocity_disturbance

    dv = np.dot(ego_vehicle.velocity - intruder_velocity, ego_vehicle.direction)

    d_star = (
        d0 + ego_vehicle.speed * tau + ego_vehicle.speed * dv / (2 * np.sqrt(ab))
    )
    return d_star


def not_zero(x: float, eps: float = 1e-2) -> float:
    if abs(x) > eps:
        return x
    elif x >= 0:
        return eps
    else:
        return -eps


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def init_worker(env_settings):
    """Runs once in every worker process: remember the scenario settings."""
    # gymnasium warns "intersection-v0 is out of date" on every gym.make: would flood the log
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ENV_SETTINGS.update(env_settings)


def make_env():
    env = gym.make("intersection-v0", render_mode='rgb_array')
    env.unwrapped.config.update({"initial_vehicle_count": 1})
    env.unwrapped.config.update({"spawn_probability": 0.0})
    env.unwrapped.config.update(ENV_SETTINGS)       # NEW: scenario + start windows
    env.unwrapped.configure({
        "action": {
            "type": "ContinuousAction",
            "longitudinal": True,
            "lateral": False,
        }})
    return env


def simulate_run(run_seed, start=None):
    """One Monte Carlo run. Same seed -> exactly the same run.
    start: None = uniform start from the windows; or (ego_dist, ego_speed, intr_dist, intr_speed) from a starts file."""
    # NEW: all three random sources get the run's seed
    random.seed(run_seed)                                   # start positions and speeds
    noise_rng = np.random.default_rng(run_seed)             # sensor noise (was torch.randn)
    disturbances = noise_rng.standard_normal((4, N_STEPS)) / PERTURBATION_SCALE

    env = make_env()
    if start is not None:
        # data-based start: a window of width 0 (min = max) gives exactly this value; the env still draws one random
        # number per value, so exits and IDM parameters come from the same random stream as in the uniform runs
        ego_d, ego_v, intr_d, intr_v = (float(v) for v in start)
        env.unwrapped.config.update({"ego_start_distance": (ego_d, ego_d), "ego_start_speed": (ego_v, ego_v),
                                     "intruder_start_distance": (intr_d, intr_d),
                                     "intruder_start_speed": (intr_v, intr_v)})

    # --- from here: the SISL simulation, unchanged except reset(seed=...) ---
    md_crit = 0.1
    tma_crit = 2.0
    origin_value = -1
    target_speed = 4.0
    max_acceleration = 5.0
    delta = 3.0

    obs = np.empty((N_STEPS, 2, 4))
    obs[0] = env.reset(seed=run_seed)[0][:2, 1:5]           # NEW: seed (exit arms, IDM DELTA)

    road = env.unwrapped.road
    intruder_vehicle = road.vehicles[0]
    ego_vehicle = road.vehicles[1]

    # NEW: record the start state in SI units, before anything moves
    start = {
        "ego_x_m": ego_vehicle.position[0], "ego_y_m": ego_vehicle.position[1],
        "ego_speed_ms": ego_vehicle.speed,
        "intr_x_m": intruder_vehicle.position[0], "intr_y_m": intruder_vehicle.position[1],
        "intr_speed_ms": intruder_vehicle.speed,
        "ego_exit": int(ego_vehicle.route[-1][1][1:]),        # "o3" -> 3
        "intr_exit": int(intruder_vehicle.route[-1][1][1:]),
        "intr_delta": intruder_vehicle.DELTA,
    }

    robustness = float('inf')
    for i in range(1, N_STEPS):
        robustness = min(robustness, minimum_separating_distance(ego_vehicle.polygon(),
                                                                 intruder_vehicle.polygon()))

        low_risk = False
        ego_lane_index = ego_vehicle.lane_index
        intruder_lane_index = intruder_vehicle.lane_index
        ego_position = ego_vehicle.position.copy()
        intruder_position = intruder_vehicle.position.copy()
        intruder_position += disturbances[:2, i]
        velocity_disturbance = disturbances[2:, i]

        if (ego_lane_index[0] == intruder_lane_index[1] and
                ego_lane_index[1] == intruder_lane_index[0]):
            low_risk = True     # Case 1
        if (ego_lane_index[:2] == intruder_lane_index[:2]):     # Case 2, on same lane
            if (ego_lane_index[1][0] == 'o' and
                    np.linalg.norm(ego_position) > np.linalg.norm(intruder_position)):
                low_risk = True     # both going out, with intruder behind
            if (ego_lane_index[1][0] == 'i' and
                    np.linalg.norm(ego_position) < np.linalg.norm(intruder_position)):
                low_risk = True     # both going in, with intruder behind
        if (ego_lane_index[1][0] == 'o' and
                ego_lane_index[:2] != intruder_lane_index[:2]):
            low_risk = True     # Case 3
        if (ego_lane_index[0] == intruder_lane_index[1]):
            low_risk = True     # Case 4

        current_speed = ego_vehicle.speed
        a = max_acceleration * (
            1
            - np.power(
                max(current_speed, 0) / target_speed,
                delta,
            )
        )

        if not low_risk:
            d = np.linalg.norm(ego_position - intruder_position)
            a -= max_acceleration * np.power(desired_gap(ego_vehicle, intruder_vehicle, velocity_disturbance) / not_zero(d), 2)
        else:
            a = 0.1 if current_speed < target_speed else 0.0

        obs[i] = env.step(np.array([a]))[0][:2, 1:5]
    # --- end of the SISL simulation ---

    env.close()
    row = {"run_seed": run_seed, **start, "min_dist_m": robustness, "failure": robustness == 0}
    return row, (obs if robustness == 0 else None)       # full trajectory only for failures


# ---------------------------------------------------------------------------
# Many runs, saved in chunks
# ---------------------------------------------------------------------------
def git_info():
    """Code version, so every result file can be traced back to its code."""
    def git(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True,
                                  cwd=Path(__file__).parent).stdout.strip()
        except OSError:
            return "unknown"
    return {"commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no"))}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", choices=ARMS, default="north", help="arm the intruder comes from")
    p.add_argument("--ego-dist", nargs=2, type=float, metavar=("MIN", "MAX"), default=None,
                   help="ego start distance to centre in m (default: original 36 61)")
    p.add_argument("--intruder-dist", nargs=2, type=float, metavar=("MIN", "MAX"), default=None,
                   help="intruder start distance to centre in m (default: original 26 41)")
    p.add_argument("--ego-speed", nargs=2, type=float, metavar=("MIN", "MAX"), default=None,
                   help="ego start speed in m/s (default: original 7 10)")
    p.add_argument("--intruder-speed", nargs=2, type=float, metavar=("MIN", "MAX"), default=None,
                   help="intruder start speed in m/s (default: original 7 9)")
    p.add_argument("--starts", type=Path, default=None,
                   help="data-based start states: .npz with 'starts' (rows: ego_dist, ego_speed, intr_dist, "
                        "intr_speed) and 'meta'; run i of task s uses row s * runs + i; windows/speeds are ignored")
    p.add_argument("--runs", type=int, required=True, help="number of runs in this job")
    p.add_argument("--seed", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
                   help="job seed (default: SLURM array task ID)")
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    p.add_argument("--chunk", type=int, default=10_000, help="runs per saved file")
    p.add_argument("--out", type=Path, required=True, help="results folder")
    return p.parse_args()


def main():
    args = parse_args()
    ego = args.ego_dist or (36, 61)
    intr = args.intruder_dist or (26, 41)
    env_settings = {"intruder_arm": ARMS[args.scenario],
                    "ego_start_distance": args.ego_dist,
                    "intruder_start_distance": args.intruder_dist,
                    "ego_start_speed": args.ego_speed,
                    "intruder_start_speed": args.intruder_speed}

    starts, starts_info = None, None
    if args.starts:
        # data-based starts: one row per run, drawn beforehand from the density model (notebook 06)
        with np.load(args.starts) as f:
            starts = f["starts"]
            starts_meta = json.loads(str(f["meta"]))
        expected = ["ego_dist", "ego_speed", "intr_dist", "intr_speed"]
        if starts_meta.get("columns") != expected:
            raise SystemExit(f"starts file columns must be {expected}, got {starts_meta.get('columns')}")
        need = (args.seed + 1) * args.runs
        if len(starts) < need:
            raise SystemExit(f"starts file has {len(starts)} rows, task {args.seed} needs {need}")
        sha = hashlib.sha256(args.starts.read_bytes()).hexdigest()
        starts_info = {"file": args.starts.name, "sha256": sha, "rows": len(starts), "meta": starts_meta}

    # one folder per setup, e.g. north_ego36-61_intr26-41; speed parts only when set;
    # data-based runs: <scenario>_data_<starts file name>, e.g. north_data_reptwo_starts_north
    if starts is not None:
        name = f"{args.scenario}_data_{args.starts.stem}"
    else:
        name = f"{args.scenario}_ego{ego[0]:g}-{ego[1]:g}_intr{intr[0]:g}-{intr[1]:g}"
        if args.ego_speed:
            name += f"_vego{args.ego_speed[0]:g}-{args.ego_speed[1]:g}"
        if args.intruder_speed:
            name += f"_vintr{args.intruder_speed[0]:g}-{args.intruder_speed[1]:g}"
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "env_settings": env_settings,
            "starts": starts_info,
            "git": git_info(), "host": platform.node(), "python": platform.python_version(),
            "started": datetime.now().isoformat(timespec="seconds")}
    (out_dir / f"seed{args.seed:03d}_meta_{datetime.now():%Y%m%d-%H%M%S}.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)

    t0, done, fails = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(env_settings,)) as executor:
        for first in range(0, args.runs, args.chunk):
            last = min(first + args.chunk, args.runs) - 1
            name = f"seed{args.seed:03d}_runs{first:07d}-{last:07d}"
            path = out_dir / f"{name}.csv"
            if path.exists():                       # already done (e.g. job restarted): skip
                print(f"skip {name} (exists)", flush=True)
                continue

            # run seed = job seed * 1e9 + run number: unique and easy to read back
            seeds = [args.seed * 10**9 + i for i in range(first, last + 1)]
            if starts is None:
                results = list(executor.map(simulate_run, seeds, chunksize=20))
            else:
                row_ids = [args.seed * args.runs + i for i in range(first, last + 1)]   # row in the starts file
                results = list(executor.map(simulate_run, seeds, [tuple(starts[r]) for r in row_ids], chunksize=20))

            rows = pd.DataFrame([r for r, _ in results])
            if starts is not None:
                rows.insert(1, "start_row", row_ids)        # which row of the starts file this run used
            fail_obs = [(r["run_seed"], o) for r, o in results if o is not None]
            if fail_obs:
                np.savez(out_dir / f"{name}_failures.npz",
                         run_seed=np.array([s for s, _ in fail_obs]),
                         obs=np.stack([o for _, o in fail_obs]))
            tmp = path.with_suffix(".tmp")          # write first, then rename: a file that
            rows.to_csv(tmp, index=False, float_format="%.7g")  # exists is always complete
            os.replace(tmp, path)

            done += len(rows)
            fails += int(rows["failure"].sum())
            rate = done / (time.time() - t0)
            print(f"{name}: {int(rows['failure'].sum())} failures | job so far {done} runs, "
                  f"{fails} failures ({fails / done:.2e}) | {rate:.1f} runs/s", flush=True)

    print(f"finished: {done} new runs, {fails} failures, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":       # needed on macOS (worker processes are started fresh)
    main()
