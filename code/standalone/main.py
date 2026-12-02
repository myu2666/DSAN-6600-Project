import os

import numpy as np
from ac_socket import ACSocket
from gymnasium.wrappers import TimeLimit
from sac.ac_environment import AcEnv
from sac.utils.logx import colorize
from sac.sac import SacAgent


# [CI3 change] Car / track / environment settings at module level, so evaluate.py can
# import exactly the same values instead of keeping its own copy in sync by hand.
MAX_SPEED = 180.0              # Ferrari 458 GT2
STEER_SCALE = [-270, 270]
MAX_EPISODE_STEPS = 4000
SPLINE_FILE = '../track_data/spline_points.csv'   # Silverstone 1967

ENV_KWARGS = {
    "reward_id": 4,
    # Stuck rule (unchanged): 100 consecutive steps below 2 km/h ends the episode.
    "stuck_speed": 2.0,
    "stuck_patience": 100,
    # "penalty_stuck": -40.0,
    # README 4.5 fix 2: make getting stuck clearly worse than driving.
    "penalty_stuck": -100.0,
    # Fixed 50 ms control interval (20 Hz). Previously each step took 17-92 ms
    # depending on overhead. At 50 ms: stuck patience = 5 s, 4,000 steps = 200 s,
    # a lap at the built-in AI's pace (~85 s) = ~1,700 steps.
    "control_interval": 0.05,
    # README 4.6: reversing over the start line ends the episode as a failure
    # ("wrong_way", same penalty as getting stuck) instead of a finished lap.
    "terminate_wrong_way": True,
    # README 3.3: re-press F10 if the car did not respawn at the start.
    "reset_check": True,
    # [CI3 change] (reverted) Only needed when the session spawned the car in the pit
    # box (~4.3%). Started from Content Manager with "Start from: Starting Line" the car
    # spawns on track at ~99.8%, so the default 1% tolerance (pit spawn = failed reset) is right.
    # "reset_max_progress": 0.06,

    "stall_timeout_s": 60.0,
    "stall_min_gain": 0.005,
    "crash_decel": 120.0,
    "penalty_crash_per_kmh": -0.5,
    "max_penalty_crash": -30.0,

    "reward_kwargs": {
        "offtrack_d0": 7.0,
        "offtrack_d1": 15.0,
        "offtrack_fade": 0.7,
        "penalty_offtrack_step": -0.2,
        "w_return": 0.5,
        "edge_d0": 5.0,
        "edge_lowspeed_mult": 1.5,
        "penalty_offtrack": -10.0,
        "invalid_scale": 1.0
    }
}

# Only used when a NEW model is trained (start_steps is set to 0 when resuming).
HYPERPARAMS = {
    "gamma": 0.99,
    "polyak": 0.999,  # 1.0 - tau (soft target update)
    "lr": 1e-3,
    "alpha": 0.2,
    "batch_size": 32,
    "n_episodes": 10000,
    "update_after": 1000,
    "update_every": 50,
    "start_steps": 10000,
    "replay_size": int(1e6),
    "seed": 0,   # [CI3 change] now set here; use different seeds for repeated runs (README 5.3)

    # [CI3 change] Random phase (feedback + README 4.5 fix 3)
    # Throttle/brake drawn from [-0.2, 1.0] instead of [-1, 1]: ~83% of random
    # actions press the throttle, and braking is light.
    "explore_throttle_range": (-0.2, 1.0),
    # Steering kept to half lock while exploring: full lock (270 deg) held for
    # several steps mostly spins the car. Use (-1.0, 1.0) for the full range.
    "explore_steer_range": (-0.5, 0.5),
    # Each random action is held for 5-15 steps (0.25-0.75 s at 50 ms), so a
    # throttle press builds real speed and the buffer sees faster driving.
    "explore_action_repeat": (5, 15),
    # The learned policy still picks a new action every step.
    "policy_action_repeat": 1,

    # [CI3 change] Training-loop fixes
    "update_between_episodes": True,   # README 4.7: never drive blind during updates
    "bootstrap_on_timeout": True,      # step limit is not a real terminal state
    "normalize_obs": True,             # scale inputs to ~[-1, 1] (new models only)
}


def make_env():
    """[CI3 change] Build the environment from the settings above (used by evaluate.py too)."""
    spline_points = np.loadtxt(SPLINE_FILE, delimiter=',')
    return TimeLimit(AcEnv(max_speed=MAX_SPEED, steer_scale=STEER_SCALE,
                           spline_points=spline_points, **ENV_KWARGS),
                     max_episode_steps=MAX_EPISODE_STEPS)


def main():
    """
    The main function of the standalone application.
    It will initialize the environment and the agent, and then run the training loop.
    """
    print(colorize("\n--- Assetto Corsa Reinforcement Learning ---\n",
          "magenta", bold=True))
    if input(colorize("Load previous model? (y/n): ", "gray")) == "y":
        load_path = input(
            colorize("Enter model directory (relative): ", "gray"))
        # Check if load_dir exists and if it is a directory and not empty
        if not os.path.exists(load_path):
            raise FileNotFoundError(
                colorize("Directory does not exist!", "red"))
        if not os.path.isdir(load_path):
            raise NotADirectoryError(
                colorize("Path is not a directory!", "red"))
        if not os.listdir(load_path):
            raise ValueError(colorize("Directory is empty!", "red"))

        # The experiment name is the name of the directory
        exp_name = load_path.split("/")[-1]
        print(colorize("Loading model for experiment '" +
              exp_name + "' from " + load_path + "...", "green"))
    else:
        load_path = None

    exp_name = input(colorize("Enter experiment name: ", "gray"))
    print("")

    # # Car data (Ferrari 458 GT2)
    # max_speed = 180.0
    # steer_scale = [-270, 270]
    #
    # # Track data (Silverstone 1967)
    # spline_points = np.loadtxt(
    #     '../track_data/spline_points.csv', delimiter=',')
    #
    # # Initialize the environment, max_episode_steps is the maximum amount of steps before the episode is truncated
    # # env = TimeLimit(AcEnv(max_speed=max_speed,
    # #                 steer_scale=steer_scale, spline_points=spline_points), max_episode_steps=1000)
    #
    # env = TimeLimit(AcEnv(max_speed=max_speed, steer_scale=steer_scale,
    #                 spline_points=spline_points, reward_id=4),
    #                 max_episode_steps=4000)
    #
    # # Initialize the agent
    # hyperparams = {
    #     "gamma": 0.99,
    #     "polyak": 0.999,  # 1.0 - tau (soft target update)
    #     "lr": 1e-3,
    #     "alpha": 0.2,
    #     "batch_size": 32,
    #     "n_episodes": 10000,
    #     "update_after": 1000,
    #     "update_every": 50,
    #     "start_steps": 10000,
    #     "replay_size": int(1e6)
    # }
    #
    # agent = SacAgent(env, exp_name, load_path, **hyperparams)

    # [CI3 change] Same thing, using the module-level settings above.
    env = make_env()
    agent = SacAgent(env, exp_name, load_path, **HYPERPARAMS)

    # Establish a socket connection
    sock = ACSocket()
    with sock.connect() as conn:

        # Set the socket in the environment
        env.unwrapped.set_sock(sock)

        # Run the training loop
        agent.train()


if __name__ == "__main__":
    """
    Run the main function.
    """
    main()
