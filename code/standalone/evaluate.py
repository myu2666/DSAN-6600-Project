"""
Held-out evaluation for ACRL (no learning).

Runs a saved SAC policy (deterministic) or uniformly random actions for a fixed
number of episodes. Nothing is trained and nothing is added to a replay buffer.
Writes one CSV row per episode.

Usage (from the standalone/ folder, with Assetto Corsa running the ACRL app,
exactly as for main.py):

    python evaluate.py --model experiments/reward_check_2_resume --episodes 20
    python evaluate.py --random --episodes 20 --seed 0

Output: experiments/eval_<name>.csv (or --out PATH)

Notes
- The environment is built with the same settings as main.py (car, track,
  reward_id=4, 4,000-step limit). [CI3 change] They are now imported from
  main.py (make_env / ENV_KWARGS), so they stay in sync automatically.
- [CI3 change] With terminate_wrong_way=True the environment itself also ends
  a backward crossing as "wrong_way"; this script still reports it as
  "wrapped_backward".
- A lap counts as completed only when the car actually crosses the finish
  line (the game's lap count goes up), the lap was never marked invalid, and
  progress never jumped by more than half a lap in one step. The environment
  itself ends an episode at 99% progress; this script ignores that and keeps
  driving until the line is crossed (or the car gets stuck / hits the step
  limit).
- After 99% progress the environment reports "lap_complete" instead of
  "stuck", so this script keeps its own stuck counter with the same rule
  (stuck_patience steps in a row below stuck_speed) and ends the episode as
  "stuck" either way.
- lap_time_approx_s is the game's current-lap timer at the last sample before
  the crossing, so it can be slightly shorter than the real lap. The car also
  starts from a standstill just past the line, so this first crossing is not a
  full flying lap. For a precise comparison with the built-in AI, use the
  game's own completed-lap time.
- A single-step progress jump of more than half a lap is flagged as
  "wrapped_backward" (the car crossed the start line in reverse) and ends the
  episode as a failure (README 4.6).
"""
import argparse
import csv
import os
import os.path as osp
import time

import numpy as np
import torch
from gymnasium.wrappers import TimeLimit

from ac_socket import ACSocket
from sac.ac_environment import AcEnv
from sac.utils.logx import colorize

# # Same settings as main.py
# MAX_SPEED = 180.0                 # Ferrari 458 GT2
# STEER_SCALE = [-270, 270]
# REWARD_ID = 4
# MAX_EPISODE_STEPS = 4000
# SPLINE_FILE = '../track_data/spline_points.csv'   # Silverstone 1967
#
#
# def make_env():
#     spline_points = np.loadtxt(SPLINE_FILE, delimiter=',')
#     return TimeLimit(AcEnv(max_speed=MAX_SPEED, steer_scale=STEER_SCALE,
#                            spline_points=spline_points, reward_id=REWARD_ID),
#                      max_episode_steps=MAX_EPISODE_STEPS)

# [CI3 change] Import the environment settings straight from main.py, so the
# control interval (50 ms), stuck penalty and wrong-way rule always match training.
# (Observation normalization travels inside model.pt, so nothing to do here.)
from main import MAX_SPEED, STEER_SCALE, MAX_EPISODE_STEPS, ENV_KWARGS, make_env  # noqa: E402,F401


def load_policy(path):
    model_file = osp.join(path, 'model.pt') if osp.isdir(path) else path
    if not osp.isfile(model_file):
        raise FileNotFoundError("No model.pt found at " + model_file)
    # model.pt holds the whole MLPActorCritic object; only load files you created.
    ac = torch.load(model_file, map_location='cpu', weights_only=False)
    ac.eval()
    print(colorize("Loaded model from " + model_file, "green"))
    return ac


def read_telemetry(env):
    """Lap count and current lap time (ms) from the last socket message.
    The environment receives these from the in-game app but does not put them
    in the observation, so they are parsed here the same way AcEnv does."""
    try:
        raw = env.unwrapped._sock.data.decode('utf-8')
        d = dict(item.split(':', 1) for item in raw.split(','))
        return float(d['lap_count']), float(d['lap_time'])
    except Exception:
        return None, None


def wrapped_delta(prev, cur):
    """Progress change in laps, unwrapped across the start/finish line."""
    d = cur - prev
    if d < -0.5:
        d += 1.0
    elif d > 0.5:
        d -= 1.0
    return d


def move_past_start_line(env, observation):
    """Same pre-start handling as SacAgent.train: if the car spawned just
    before the line (progress >= 0.9), creep forward until it crosses it."""
    if observation[0] >= 0.9:
        while observation[0] >= 0.9:
            observation, _, _, _, _ = env.unwrapped.step([0.5, 0.0], ignore_done=True)
            time.sleep(0.5)
        env.unwrapped.controller.perform(-1.0, 0.0)
        time.sleep(1.0)
        env.unwrapped.controller.perform(0.0, 0.0)
    return observation


def run_episode(env, ac, rng_env):
    observation, _ = env.reset()
    observation = move_past_start_line(env, observation)

    start_lap_count, _ = read_telemetry(env)
    start_progress = float(observation[0])
    progress = start_progress
    net, farthest = 0.0, 0.0
    speeds = []
    total_reward, steps = 0.0, 0
    wrapped_backward = False
    ever_invalid = False
    crossed_finish = False
    lap_time_ms = None
    last_lap_time_ms = None
    end_reason = None
    stuck_speed = getattr(env.unwrapped, "stuck_speed", 2.0)
    stuck_patience = getattr(env.unwrapped, "stuck_patience", 100)
    slow_steps = 0
    # offtrack_steps = 0
    # edge_slow_steps = 0
    # crashes = 0
    # first_invalid_pct = -1.0
    # first_invalid_dist = -1.0
    # [eval fix] These counters were commented out but are still used below,
    # which raised UnboundLocalError on the first step. env_penalized was never
    # initialized either (UnboundLocalError when no env penalty was applied).
    offtrack_steps = 0
    edge_slow_steps = 0
    crashes = 0
    first_invalid_pct = -1.0
    first_invalid_dist = -1.0
    env_penalized = False
    t0 = time.time()

    done = False
    while not done:
        if ac is None:
            action = rng_env.action_space.sample()
        else:
            action = ac.act(torch.as_tensor(observation, dtype=torch.float32),
                            deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total_reward += float(reward)
        speeds.append(float(observation[1]))
        slow_steps = slow_steps + 1 if observation[1] < stuck_speed else 0

        raw_jump = float(observation[0]) - progress
        if raw_jump > 0.5:
            wrapped_backward = True
        net += wrapped_delta(progress, float(observation[0]))
        progress = float(observation[0])
        farthest = max(farthest, net)

        if observation[5] == 1.0:
            if not ever_invalid:
                first_invalid_pct = 100.0 * net
                first_invalid_dist = float(observation[9])
            ever_invalid = True
        step_info = info or {}
        # offtrack_steps += int(step_info.get("offtrack_weight", 0.0) > 0.0)
        # [eval fix] the environment sends this value as "offtrack_w"
        offtrack_steps += int(step_info.get("offtrack_w", 0.0) > 0.0)
        edge_slow_steps += int(step_info.get("edge_slow", 0.0) > 0.0)
        crashes += int(step_info.get("crash_kmh", 0.0) > 0.0)

        lap_count, lap_time = read_telemetry(env)
        if (lap_count is not None and start_lap_count is not None
                and lap_count > start_lap_count and not wrapped_backward):
            crossed_finish = True
            lap_time_ms = last_lap_time_ms   # current-lap timer just before the crossing
        if lap_time is not None:
            last_lap_time_ms = lap_time

        env_reason = (info or {}).get("end_reason")
        if env_reason in ("stuck", "stalled", "wrong_way"):
            env_penalized = True
        if crossed_finish:
            done, end_reason = True, "crossed_finish"
        elif wrapped_backward:
            done, end_reason = True, "wrapped_backward"
        elif slow_steps >= stuck_patience:
            # Same stuck rule as training, also applied after 99% progress,
            # where the environment would report "lap_complete" instead
            done, end_reason = True, "stuck"
        elif getattr(env.unwrapped, "_stalled", False):
            done, end_reason = True, "stalled"
        elif truncated:
            done, end_reason = True, "time_limit"
        elif terminated and env_reason == "lap_complete":
            # 99% progress: keep driving until the finish line is actually crossed
            done = False
        else:
            done = terminated
            end_reason = env_reason if terminated else None

    if end_reason == "stuck" and not env_penalized:
        total_reward += float(env.unwrapped.penalty_stuck)
    elif end_reason == "stalled" and not env_penalized:
        total_reward += float(env.unwrapped.penalty_stall)

    # Hold the car still between episodes
    env.unwrapped.controller.perform(0.0, 0.0)

    lap_completed = crossed_finish and not wrapped_backward
    lap_valid = lap_completed and not ever_invalid
    return {
        "steps": steps,
        "episode_reward": round(total_reward, 3),
        "end_reason": end_reason,
        "lap_completed": int(lap_completed),
        "lap_valid": int(lap_valid),
        "lap_time_approx_s": round(lap_time_ms / 1000.0, 3) if (lap_valid and lap_time_ms is not None) else "",
        "ever_invalid": int(ever_invalid),
        "start_progress_pct": round(100 * start_progress, 4),
        "net_progress_pct": round(100 * net, 4),
        "farthest_progress_pct": round(100 * farthest, 4),
        "avg_speed_kmh": round(float(np.mean(speeds)), 3) if speeds else 0.0,
        "max_speed_kmh": round(float(np.max(speeds)), 3) if speeds else 0.0,
        "wall_time_s": round(time.time() - t0, 2),
        # [eval fix] new columns: where the lap first became invalid, off-track share, crashes
        "first_invalid_pct": round(first_invalid_pct, 4),
        "first_invalid_dist_m": round(first_invalid_dist, 3),
        "offtrack_frac": round(offtrack_steps / max(steps, 1), 4),
        "edge_slow_frac": round(edge_slow_steps / max(steps, 1), 4),
        "crashes": crashes,
    }


def main():
    parser = argparse.ArgumentParser(description="Held-out evaluation (no learning).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="run folder containing model.pt (or the model.pt path)")
    group.add_argument("--random", action="store_true", help="uniformly random actions")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="CSV path (default: experiments/eval_<name>.csv)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    name = "random" if args.random else osp.basename(osp.normpath(args.model))
    out = args.out or osp.join("experiments", "eval_%s.csv" % name)
    if osp.exists(out):
        raise FileExistsError(out + " already exists; pass --out to choose another file")
    os.makedirs(osp.dirname(out) or ".", exist_ok=True)

    ac = None if args.random else load_policy(args.model)
    env = make_env()
    env.action_space.seed(args.seed)

    sock = ACSocket()
    with sock.connect():
        env.unwrapped.set_sock(sock)
        rows = []
        with open(out, "w", newline="") as f:
            writer = None
            for e in range(args.episodes):
                print(colorize("Evaluation episode %d/%d (%s)" % (e + 1, args.episodes, name), "yellow"))
                row = {"episode": e + 1, "policy": name, "seed": args.seed}
                row.update(run_episode(env, ac, env))
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()

        completed = sum(r["lap_valid"] for r in rows)
        print(colorize(
            "Done: %d/%d valid laps | median net progress %.3f%% | median avg speed %.2f km/h | saved %s"
            % (completed, len(rows),
               float(np.median([r["net_progress_pct"] for r in rows])),
               float(np.median([r["avg_speed_kmh"] for r in rows])), out), "green"))
        env.close()


if __name__ == "__main__":
    main()
