import math
import time   # [CI3 change] for the fixed control interval
from typing import Optional
import numpy as np

import gymnasium as gym
from gymnasium import spaces

from ac_controller import ACController
from ac_socket import ACSocket
from sac.utils.logx import colorize
from sac.utils.track_spline import get_heading_error, get_distance_to_center_line

OBS_PROGRESS = 0
OBS_SPEED = 1
OBS_INVALID = 5
OBS_PREV_PROGRESS = 7
OBS_HEADING = 8
OBS_OFFCENTER = 9

EDGE_LOG_DIST = 6.0
EDGE_LOG_SPEED = 10.0

class AcEnv(gym.Env):
    """
    The custom gymnasium environment for the Assetto Corsa game.
    """

    metadata = {"render_modes": [], "render_fps": 0}
    _observations = None
    _invalid_flag = 0.0
    _sock = None

    # def __init__(self, render_mode: Optional[str] = None, max_speed=200.0, steer_scale=[-360, 360], spline_points=[[], []]):
    # def __init__(self, render_mode=None, max_speed=200.0, steer_scale=[-360, 360], spline_points=[[], []], reward_id=4, stuck_speed=2.0, stuck_patience=100, penalty_stuck=-40.0):
    # [CI3 change] New options. Every default below keeps the previous behavior;
    # main.py / evaluate.py switch the new behavior on (see ENV_KWARGS in main.py).
    # - control_interval: seconds between consecutive observations (None = as fast
    #   as possible, the old behavior). See step().
    # - terminate_wrong_way / penalty_wrong_way: README 4.6 (reversing over the
    #   start line counted as a finished lap). penalty_wrong_way=None -> same as
    #   penalty_stuck.
    # - reset_check / reset_max_progress / reset_retries: README 3.3 (an F10 reset
    #   that did not register left the car ~100 m down the track).
    # def __init__(self, render_mode=None, max_speed=200.0, steer_scale=[-360, 360], spline_points=[[], []],
    #              reward_id=4, stuck_speed=2.0, stuck_patience=100, penalty_stuck=-40.0,
    #              control_interval=None, terminate_wrong_way=False, penalty_wrong_way=None,
    #              reset_check=False, reset_max_progress=0.01, reset_retries=3):
    #     # Initialize the controller
    #     self.controller = ACController(steer_scale)
    #     self.max_speed = max_speed
    #     self.reward_id = reward_id

    #     # Observations is a Box with the following data:
    #     # - "track_progress": The progress of the car on the track, in [0.0, 1.0]
    #     # - "speed_kmh": The speed of the car in km/h [0.0, max_speed]
    #     # - "world_loc_x": The world's x location of the car [-2000.0, 2000.0]
    #     # - "world_loc_y": The world's y location of the car [-2000.0, 2000.0]
    #     # - "world_loc_z": The world's z location of the car [-2000.0, 2000.0]
    #     # - "lap_invalid": Whether the current lap is valid [0.0, 1.0]
    #     # - "lap_count": The current lap count [1.0, 2.0]
    #     # - "previous_track_progress": The previous track progress [0.0, 1.0]
    #     # - "heading_error": The difference between the car heading and the heading of the center line point closest to the car [0.0, 2.0 * pi]
    #     # - "dist_offcenter": The distance of the car to the center line
    #     self.observation_space = spaces.Box(
    #         low=np.array(
    #             [0.000, 0.0, -2000.0, -2000.0, -2000.0, 0.0, 1.0, 0.000, 0, 0]),
    #         high=np.array([1.000, max_speed, 2000.0,
    #                       2000.0, 2000.0, 1.0, 2.0, 1.000, 2.0 * math.pi, 500]),
    #         shape=(10,),
    #         dtype=np.float32,
    #     )

    #     # We have a continuous action space, where we have:
    #     # - A brake/throttle value, which is a number in [-1.0, 1.0]
    #     # - A steering angle, which is a number in [-1.000, 1.000]
    #     self.action_space = spaces.Box(
    #         low=np.array([-1.0, -1.000]),
    #         high=np.array([1.0, 1.000]),
    #         shape=(2,),
    #         dtype=np.float32
    #     )

    #     # Set the spline points for the track center line
    #     self.spline_points = spline_points

    #     # Assert that the render mode is valid
    #     assert render_mode is None or render_mode in self.metadata["render_modes"]
    #     self.render_mode = render_mode

    #     self._reward_fns = {1: self._get_reward_1, 2: self._get_reward_2,
    #                       3: self._get_reward_3, 4: self._get_reward_4,
    #                       5: self._get_reward_5}
    #     self.stuck_speed = stuck_speed
    #     self.stuck_patience = stuck_patience
    #     self.penalty_stuck = penalty_stuck
    #     self._stuck_steps = 0

    #     # [CI3 change] new options (see the comment above __init__)
    #     self.control_interval = control_interval
    #     self.terminate_wrong_way = terminate_wrong_way
    #     self.penalty_wrong_way = penalty_stuck if penalty_wrong_way is None else penalty_wrong_way
    #     self.reset_check = reset_check
    #     self.reset_max_progress = reset_max_progress
    #     self.reset_retries = reset_retries
    #     self._last_obs_time = None

    #     # [CI3 change] Fixed per-input (center, scale) used by the networks to map each
    #     # observation to roughly [-1, 1] (only if normalize_obs=True in SacAgent).
    #     # Order matches the observation: progress, speed, x, y, z, lap_invalid,
    #     # lap_count, prev_progress, heading_error (0..pi), dist_offcenter (m).
    #     # Coordinates use 1000 m instead of the 2000 m box bound: Silverstone 1967 lies
    #     # within about +-1000 m. dist_offcenter is scaled by 10 m because normal values
    #     # are 0-20 m (a 0..500 range would squash them all to about -1).
    #     self.obs_norm_center = np.array(
    #         [0.5, max_speed / 2.0, 0.0, 0.0, 0.0, 0.5, 1.5, 0.5, math.pi / 2.0, 10.0], dtype=np.float32)
    #     self.obs_norm_scale = np.array(
    #         [0.5, max_speed / 2.0, 1000.0, 1000.0, 1000.0, 0.5, 0.5, 0.5, math.pi / 2.0, 10.0], dtype=np.float32)
        
    # [CI4 change] New options, all off by default (CI3 behavior); main.py turns them on.
    # - reward_kwargs: extra keyword arguments for the reward function (the off-track,
    #   edge and recovery terms of reward 4 below).
    # - stall_timeout_s / stall_min_gain / penalty_stall: end the episode when the car's
    #   best net progress has not improved by stall_min_gain laps for stall_timeout_s
    #   seconds (pinned against a wall, or grinding along it). penalty_stall=None ->
    #   same as penalty_stuck.
    # - crash_decel / penalty_crash_per_kmh / max_penalty_crash: a step whose speed
    #   drops faster than crash_decel km/h per second is an impact; it costs
    #   penalty_crash_per_kmh per km/h lost, capped at max_penalty_crash.
    def __init__(self, render_mode=None, max_speed=200.0, steer_scale=[-360, 360], spline_points=[[], []],
                 reward_id=4, stuck_speed=2.0, stuck_patience=100, penalty_stuck=-40.0,
                 control_interval=None, terminate_wrong_way=False, penalty_wrong_way=None,
                 reset_check=False, reset_max_progress=0.01, reset_retries=3,
                 reward_kwargs=None,
                 stall_timeout_s=None, stall_min_gain=0.005, penalty_stall=None,
                 crash_decel=None, penalty_crash_per_kmh=-0.5, max_penalty_crash=-30.0):
        # Initialize the controller
        self.controller = ACController(steer_scale)
        self.max_speed = max_speed
        self.reward_id = reward_id


        # Observations is a Box with the following data:
        # - "track_progress": The progress of the car on the track, in [0.0, 1.0]
        # - "speed_kmh": The speed of the car in km/h [0.0, max_speed]
        # - "world_loc_x": The world's x location of the car [-2000.0, 2000.0]
        # - "world_loc_y": The world's y location of the car [-2000.0, 2000.0]
        # - "world_loc_z": The world's z location of the car [-2000.0, 2000.0]
        # - "lap_invalid": Whether the current lap is valid [0.0, 1.0]
        # - "lap_count": The current lap count [1.0, 2.0]
        # - "previous_track_progress": The previous track progress [0.0, 1.0]
        # - "heading_error": The difference between the car heading and the heading of the center line point closest to the car [0.0, 2.0 * pi]
        # - "dist_offcenter": The distance of the car to the center line
        self.observation_space = spaces.Box(
            low=np.array(
                [0.000, 0.0, -2000.0, -2000.0, -2000.0, 0.0, 1.0, 0.000, 0, 0]),
            high=np.array([1.000, max_speed, 2000.0,
                          2000.0, 2000.0, 1.0, 2.0, 1.000, 2.0 * math.pi, 500]),
            shape=(10,),
            dtype=np.float32,
        )


        # We have a continuous action space, where we have:
        # - A brake/throttle value, which is a number in [-1.0, 1.0]
        # - A steering angle, which is a number in [-1.000, 1.000]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.000]),
            high=np.array([1.0, 1.000]),
            shape=(2,),
            dtype=np.float32
        )


        # Set the spline points for the track center line
        self.spline_points = spline_points


        # Assert that the render mode is valid
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode


        self._reward_fns = {1: self._get_reward_1, 2: self._get_reward_2,
                          3: self._get_reward_3, 4: self._get_reward_4,
                          5: self._get_reward_5}
        self.stuck_speed = stuck_speed
        self.stuck_patience = stuck_patience
        self.penalty_stuck = penalty_stuck
        self._stuck_steps = 0


        # [CI3 change] new options (see the comment above __init__)
        self.control_interval = control_interval
        self.terminate_wrong_way = terminate_wrong_way
        self.penalty_wrong_way = penalty_stuck if penalty_wrong_way is None else penalty_wrong_way
        self.reset_check = reset_check
        # [CI4 change] options (see the comment above __init__)
        self.reward_kwargs = dict(reward_kwargs or {})
        self.stall_timeout_s = stall_timeout_s
        self.stall_min_gain = stall_min_gain
        self.penalty_stall = penalty_stuck if penalty_stall is None else penalty_stall
        self.crash_decel = crash_decel
        self.penalty_crash_per_kmh = penalty_crash_per_kmh
        self.max_penalty_crash = max_penalty_crash
        self._reset_ci4_state()
        self.reset_max_progress = reset_max_progress
        self.reset_retries = reset_retries
        self._last_obs_time = None


        # [CI3 change] Fixed per-input (center, scale) used by the networks to map each
        # observation to roughly [-1, 1] (only if normalize_obs=True in SacAgent).
        # Order matches the observation: progress, speed, x, y, z, lap_invalid,
        # lap_count, prev_progress, heading_error (0..pi), dist_offcenter (m).
        # Coordinates use 1000 m instead of the 2000 m box bound: Silverstone 1967 lies
        # within about +-1000 m. dist_offcenter is scaled by 10 m because normal values
        # are 0-20 m (a 0..500 range would squash them all to about -1).
        self.obs_norm_center = np.array(
            [0.5, max_speed / 2.0, 0.0, 0.0, 0.0, 0.5, 1.5, 0.5, math.pi / 2.0, 10.0], dtype=np.float32)
        self.obs_norm_scale = np.array(
            [0.5, max_speed / 2.0, 1000.0, 1000.0, 1000.0, 0.5, 0.5, 0.5, math.pi / 2.0, 10.0], dtype=np.float32)

    def set_sock(self, sock: ACSocket):
        self._sock = sock

    def _update_obs(self):
        """
        Get the current observation from the game over socket.
        """
        # Send a request to the game
        self._sock.update()
        data = self._sock.data

        try:
            # Convert the byte data to a string
            data_str = data.decode('utf-8')

            # Split the string by commas and map values to a dictionary
            data_dict = dict(map(lambda x: x.split(':'), data_str.split(',')))
        except:
            # If the data is invalid, throw error and return empty dict
            print(colorize("Error parsing data, returning empty dict!", "red"))
            return {}

        # throttle = float(data_dict['throttle'])
        # brake = float(data_dict['brake'])
        # steer = float(data_dict['steer'])
        # lap_time = float(data_dict['lap_time'])

        # print(data_dict)
        track_progress = float(data_dict['track_progress'])
        speed_kmh = float(data_dict['speed_kmh'])
        world_loc_x = float(data_dict['world_loc[0]'])
        world_loc_y = float(data_dict['world_loc[1]'])
        world_loc_z = float(data_dict['world_loc[2]'])
        lap_count = float(data_dict['lap_count'])
        previous_track_progress = self._observations[0] if self._observations is not None else 0.000
        velocity_x = float(data_dict['velocity[0]'])
        velocity_z = float(data_dict['velocity[2]'])

        heading_error = get_heading_error(self.spline_points, world_loc_x, world_loc_z, np.array([
            velocity_x, velocity_z]))
        dist_offcenter = get_distance_to_center_line(
            self.spline_points, world_loc_x, world_loc_z)

        # Lap stays invalid as soon as it has been invalid once
        lap_invalid = self._invalid_flag
        if data_dict['lap_invalid'] == 'True':
            lap_invalid = 1.0
        self._invalid_flag = lap_invalid

        # Update the observations
        self._observations = np.array(
            [track_progress, speed_kmh, world_loc_x, world_loc_y, world_loc_z, lap_invalid, lap_count, previous_track_progress, heading_error, dist_offcenter], dtype=np.float32)
        return self._observations

    def _get_info(self):
        """
        Extra information returned by step and reset functions.
        """
        return {}

    # def _get_reward_1(self, penalty_offtrack=-1.0, penalty_lowspeed=-0.4, min_speed=5.0, min_progress=0.0001, penalty_lowprogress=-0.8, progress_weights=[]):
    #     """
    #     A reward considering just speed.
    #     """
    #     speed_reward = self._observations[1] / self.max_speed

    #     # If the car is off track, return a penalty
    #     if self._observations[5] == 1.0:
    #         return penalty_offtrack

    #     # If the car is making too little progress, return a penalty
    #     if self._observations[0] <= self._observations[7] + min_progress:
    #         return penalty_lowprogress

    #     # If the car is moving too slow, return a penalty
    #     if self._observations[1] <= min_speed:
    #         return penalty_lowspeed

    #     # If the car is past a certain progress point, set a weight for the reward
    #     weight = 1.0
    #     progress_point = int(self._observations[0] * 10)
    #     if progress_point >= 1 and progress_point <= 9:
    #         weight = progress_weights[progress_point - 1]

    #     return speed_reward * weight

    # def _get_reward_2(self, penalty_offtrack=-1.0, penalty_lowspeed=-0.4, min_speed=5.0, min_progress=0.0001, penalty_lowprogress=-0.8, progress_weights=[]):
    #     """
    #     A reward considering speed and progress on track.
    #     """
    #     speed_reward = self._observations[1] / self.max_speed
    #     progress_reward = self._observations[0]

    #     # If the car is off track, return a penalty
    #     if self._observations[5] == 1.0:
    #         return penalty_offtrack

    #     # If the car is making too little progress, return a penalty
    #     if self._observations[0] <= self._observations[7] + min_progress:
    #         return penalty_lowprogress

    #     # If the car is moving too slow, return a penalty
    #     if self._observations[1] <= min_speed:
    #         return penalty_lowspeed

    #     # If the car is past a certain progress point, set a weight for the reward
    #     weight = 1.0
    #     progress_point = int(self._observations[0] * 10)
    #     if progress_point >= 1 and progress_point <= 9:
    #         weight = progress_weights[progress_point - 1]

    #     return (progress_reward + speed_reward) * weight

    # def _get_reward_3(self, penalty_offtrack=-1.0, penalty_lowspeed=-0.4, min_speed=5.0, min_progress=0.0001, penalty_lowprogress=-0.8, progress_weights=[]):
    #     """
    #     A reward just considering delta progress on track.
    #     """
    #     progress = self._observations[0]
    #     previous_progress = self._observations[7]
    #     delta_progress = progress - previous_progress

    #     # If the car is off track, return a penalty
    #     if self._observations[5] == 1.0:
    #         return penalty_offtrack

    #     # If the car is making too little progress, return a penalty
    #     if self._observations[0] <= self._observations[7] + min_progress:
    #         return penalty_lowprogress

    #     # If the car is moving too slow, return a penalty
    #     if self._observations[1] <= min_speed:
    #         return penalty_lowspeed

    #     # If the car is past a certain progress point, set a weight for the reward
    #     weight = 1.0
    #     progress_point = int(self._observations[0] * 10)
    #     if progress_point >= 1 and progress_point <= 9:
    #         weight = progress_weights[progress_point - 1]

    #     return delta_progress * weight

    # def _get_reward_4(self, penalty_offtrack=-1.0, penalty_lowspeed=-0.4, min_speed=5.0, min_progress=0.0001, penalty_lowprogress=-0.8, progress_weights=[]):
    #     """
    #     A reward considering speed and delta progress on track.
    #     """
    #     speed_reward = self._observations[1] / self.max_speed
    #     progress = self._observations[0]
    #     previous_progress = self._observations[7]
    #     delta_progress = progress - previous_progress

    #     # If the car is off track, return a penalty
    #     if self._observations[5] == 1.0:
    #         return penalty_offtrack

    #     # If the car is making too little progress, return a penalty
    #     if self._observations[0] <= self._observations[7] + min_progress:
    #         return penalty_lowprogress

    #     # If the car is moving too slow, return a penalty
    #     if self._observations[1] <= min_speed:
    #         return penalty_lowspeed

    #     # If the car is past a certain progress point, set a weight for the reward
    #     weight = 1.0
    #     progress_point = int(self._observations[0] * 10)
    #     if progress_point >= 1 and progress_point <= 9:
    #         weight = progress_weights[progress_point - 1]

    #     return (delta_progress + speed_reward) * weight

    #def _get_reward_5(self, weight_wrongdir=1.0, weight_offcenter=1.0, weight_extra_offcenter=1.0, weight_lowspeed=1.0, min_speed=10.0, extra_offcenter_penalty=False):
    #    """
    ##    A reward considering speed, angle and distance from center of track.
    #    :return: The reward.
    #    """
    #    speed = self._observations[1]  # speed in the forward direction
    #    theta = self._observations[8]
    #    dist_offcenter = self._observations[9]
    #
    #    # reward = math.cos(theta) * speed - abs(speed * math.sin(theta)) - abs(2 * speed * math.sin(theta) * dist_offcenter)
    #    reward = math.cos(theta) - abs(math.sin(theta)) - \
    #        abs(dist_offcenter) + speed / self.max_speed
    #    if extra_offcenter_penalty:
    #        reward -= (weight_extra_offcenter * abs(dist_offcenter))
    #
    #   return reward

        """Methods to paste into AcEnv. They use self._observations and self.max_speed,
    which AcEnv already has, plus three per-episode attributes reset in reset()."""

    # Per-episode state used by the rewards (reset in reset(), see bottom section)
    _invalid_penalized = False   # one-time off-track penalty already applied?
    _best_checkpoint = None      # highest checkpoint reached this episode (reward 2)



    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def _delta_progress(self, max_step=0.005):
        """Progress made this step as a fraction of a lap.

        Handles the 1 -> 0 wrap at the finish line, and clips glitches
        (resets, teleports) so one bad sample can't produce a huge reward.
        For scale: at 150 km/h on a 4.7 km track with ~42 ms steps,
        a normal step is about 0.0004.
        """
        d = float(self._observations[OBS_PROGRESS]
                  - self._observations[OBS_PREV_PROGRESS])
        if d < -0.5:      # crossed the finish line going forward
            d += 1.0
        elif d > 0.5:     # crossed the finish line going backward
            d -= 1.0
        return float(np.clip(d, -max_step, max_step))

    def _invalid_event(self):
        """True only on the FIRST step the lap becomes invalid in this episode.

        The original rewards returned -1 on every step after the flag was set
        (the flag is sticky), which left the agent nothing to learn from for
        the rest of the episode. Penalize the event once instead.
        """
        if self._observations[OBS_INVALID] == 1.0 and not self._invalid_penalized:
            self._invalid_penalized = True
            return True
        return False

    def _positive_scale(self, progress_weights, invalid_scale):
        """Multiplier for positive rewards: per-section weight x validity scale.

        progress_weights: None/empty -> 1.0 everywhere, otherwise exactly 9
        weights for lap sections 10-20%, ..., 90-100%. (The original default
        was [], which raised IndexError as soon as progress reached 10%.)
        invalid_scale: positive rewards are multiplied by this once the lap is
        invalid, so cutting the track still costs something after the one-time
        penalty without wiping out the learning signal.
        """
        weight = 1.0
        if progress_weights:
            if len(progress_weights) != 9:
                raise ValueError("progress_weights needs exactly 9 values "
                                 "(lap sections 10%..100%), got %d"
                                 % len(progress_weights))
            section = int(self._observations[OBS_PROGRESS] * 10)
            if 1 <= section <= 9:
                weight = progress_weights[section - 1]
        if self._observations[OBS_INVALID] == 1.0:
            weight *= invalid_scale
        return weight

    def _forward_speed(self):
        """Speed while making forward progress along the lap; 0 otherwise.
        Used so that reversing or spinning in place doesn't count as 'fast'."""
        return float(self._observations[OBS_SPEED]) if self._delta_progress() > 0 else 0.0

    def _low_speed_penalty(self, min_speed, penalty):
        """Graded low-speed penalty: `penalty` at 0 km/h, shrinking linearly
        to 0 at `min_speed`. Unlike the original flat penalty, speeding up
        always helps, so there is a gradient out of standing still.
        Uses FORWARD speed: otherwise reversing at 30 km/h would avoid the
        penalty and score better than standing still."""
        speed = self._forward_speed()
        if speed >= min_speed:
            return 0.0
        return penalty * (1.0 - speed / min_speed)

    def _ramp(self, d, d_start, d_end):
        """Return 0 below d_start, 1 above d_end, and interpolate linearly between."""
        if d_end <= d_start:
            return float(d >= d_start)
        return float (np.clip((d - d_start) / (d_end - d_start), 0.0, 1.0))

    def _offcenter(self):
        return float(self._observations[OBS_OFFCENTER])
    
    def _reset_ci4_state(self):
        self._stall_net = 0.0
        self._stall_best = 0.0
        self._stall_time = 0.0
        self._stalled = False
        self._prev_speed = None
        self._prev_offcenter = None
        self._last_offtrack_w = 0.0

    # ------------------------------------------------------------------
    # Reward 1: speed
    # ------------------------------------------------------------------
    def _get_reward_1(self, penalty_offtrack=-5.0, penalty_lowspeed=-0.4,
                      min_speed=20.0, invalid_scale=0.5, progress_weights=None):
        """Speed, counted only while the car moves forward along the lap.

        Fixes vs. original:
        - Speed only counts when progress increases, so driving backward or in
          circles earns nothing.
        - Flat -0.8 low-progress penalty (which treated 0 km/h and 30 km/h the
          same) replaced by a graded low-speed penalty.
        - Off-track: one-time penalty instead of -1 on every remaining step.
        - progress_weights=None works (original crashed at 10% of the lap).
        """
        d_prog = self._delta_progress()
        speed_reward = (float(self._observations[OBS_SPEED]) / self.max_speed
                        if d_prog > 0 else 0.0)

        reward = speed_reward * self._positive_scale(progress_weights, invalid_scale)
        reward += self._low_speed_penalty(min_speed, penalty_lowspeed)
        if self._invalid_event():
            reward += penalty_offtrack
        return reward

    # ------------------------------------------------------------------
    # Reward 2: reaching new parts of the lap (checkpoints) + speed
    # ------------------------------------------------------------------
    def _get_reward_2(self, n_checkpoints=100, checkpoint_bonus=1.0, w_speed=0.2,
                      penalty_offtrack=-5.0, penalty_lowspeed=-0.4, min_speed=20.0,
                      invalid_scale=0.5, progress_weights=None):
        """Keeps the original idea (reward getting further around the lap)
        without paying for absolute position on every step.

        The original added the absolute progress (0-1) every step, so a car
        sitting at 80% earned 0.8/step just for being there. Here the lap is
        split into `n_checkpoints` and the car is paid once, the first time it
        reaches each new checkpoint in an episode, plus a small forward-speed term.
        """
        progress = float(self._observations[OBS_PROGRESS])
        checkpoint = int(progress * n_checkpoints)

        # Lazy init on the first rewarded step of the episode. (sac.py may move
        # the car with ignore_done=True right after reset; those steps have no
        # reward, so initializing here avoids counting them.)
        if self._best_checkpoint is None:
            self._best_checkpoint = checkpoint

        reward = 0.0
        if checkpoint > self._best_checkpoint:
            new = min(checkpoint - self._best_checkpoint, 2)  # guard against glitches
            reward += checkpoint_bonus * new
            self._best_checkpoint = checkpoint

        d_prog = self._delta_progress()
        if d_prog > 0:
            reward += w_speed * float(self._observations[OBS_SPEED]) / self.max_speed

        reward *= self._positive_scale(progress_weights, invalid_scale)
        reward += self._low_speed_penalty(min_speed, penalty_lowspeed)
        if self._invalid_event():
            reward += penalty_offtrack
        return reward

    # ------------------------------------------------------------------
    # Reward 3: progress only
    # ------------------------------------------------------------------
    def _get_reward_3(self, progress_scale=1000.0, time_penalty=-0.05,
                      penalty_offtrack=-5.0, invalid_scale=0.5,
                      progress_weights=None):
        """Progress made this step, scaled up, plus a small time penalty.

        Fixes vs. original:
        - Delta progress is scaled by `progress_scale` (about 0.4/step at
          150 km/h instead of 0.0004), so it is no longer ~2,000x smaller than
          the penalties.
        - Going backward is negative automatically; no low-progress gate needed.
        - A small per-step time penalty makes a faster lap (fewer steps) worth
          more and makes standing still slightly negative.
        """
        d_prog = self._delta_progress()
        reward = progress_scale * d_prog
        if reward > 0:
            reward *= self._positive_scale(progress_weights, invalid_scale)
        reward += time_penalty
        if self._invalid_event():
            reward += penalty_offtrack
        return reward

    # ------------------------------------------------------------------
    # Reward 4: progress + speed  (recommended starting point)
    # ------------------------------------------------------------------
    # def _get_reward_4(self, progress_scale=1000.0, w_speed=0.2,
    #                   penalty_lowspeed=-0.4, min_speed=20.0,
    #                   penalty_offtrack=-5.0, invalid_scale=0.5,
    #                   progress_weights=None):
    #     """Scaled progress plus a small forward-speed term and a graded
    #     low-speed penalty. Progress is the main signal; the speed term helps
    #     early in training when progress per step is tiny.

    #     In the original, delta progress (~0.0004) was negligible next to the
    #     speed term, so it behaved like reward 1 with flat penalties.
    #     """
    #     d_prog = self._delta_progress()
    #     progress_reward = progress_scale * d_prog
    #     speed_reward = (w_speed * float(self._observations[OBS_SPEED]) / self.max_speed
    #                     if d_prog > 0 else 0.0)

    #     positive = max(progress_reward, 0.0) + speed_reward
    #     reward = positive * self._positive_scale(progress_weights, invalid_scale)
    #     reward += min(progress_reward, 0.0)          # backward progress, unscaled
    #     reward += self._low_speed_penalty(min_speed, penalty_lowspeed)
        
    #     if self._invalid_event():
    #         reward += penalty_offtrack
    #     
    #     return reward
    # def _get_reward_4(self, progress_scale=1000.0, w_speed=0.2,
    #             penalty_lowspeed=-0.4, min_speed=20.0,
    #             penalty_offtrack=-5.0, invalid_scale=0.5,
    #             progress_weights=None,
    #             offtrack_d0=None, offtrack_d1=15.0, offtrack_fade=0.7,
    #             penalty_offtrack_step=0.0, w_return=0.0,
    #             edge_d0=None, edge_lowspeed_mult=0.0):
    #     d = self._offcenter()                       # distance to nearest reference-line point
    #     w_off = 0.0 if offtrack_d0 is None else self._ramp(d, offtrack_d0, offtrack_d1)

    #     positive = max(progress_reward, 0.0) + speed_reward
    #     positive *= 1.0 - offtrack_fade * w_off     # never below 30%: moving on grass > stopping
    #     d_prog = self._delta_progress()
    #     progress_reward = progress_scale * d_prog
    #     speed_reward = (w_speed * float(self._observations[OBS_SPEED]) / self.max_speed
    #                     if d_prog > 0 else 0.0)
    #     reward = positive * self._positive_scale(progress_weights, invalid_scale)
    #     reward += min(progress_reward, 0.0)
    #     low_speed = self._low_speed_penalty(min_speed, penalty_lowspeed)
    #     if edge_d0 is not None and offtrack_d0 is not None:
    #         low_speed *= 1.0 + edge_lowspeed_mult * self._ramp(d, edge_d0, offtrack_d0)
    #     reward += low_speed
    #     reward += penalty_offtrack_step * w_off
    #     if w_return and offtrack_d0 is not None and self._prev_offcenter is not None:
    #         span = offtrack_d1 - offtrack_d0
    #         phi_prev = float(np.clip(self._prev_offcenter - offtrack_d0, 0.0, span))
    #         phi_now = float(np.clip(d - offtrack_d0, 0.0, span))
    #         reward += w_return * (phi_prev - phi_now)
        
    #     if self._invalid_event():
    #         reward += penalty_offtrack
    #     return reward

    def _get_reward_4(self, progress_scale=1000.0, w_speed=0.2,
                      penalty_lowspeed=-0.4, min_speed=20.0,
                      penalty_offtrack=-5.0, invalid_scale=0.5,
                      progress_weights=None,
                      offtrack_d0=None, offtrack_d1=15.0, offtrack_fade=0.7,
                      penalty_offtrack_step=0.0, w_return=0.0,
                      edge_d0=None, edge_lowspeed_mult=0.0):
        """Scaled progress plus a small forward-speed term and a graded
        low-speed penalty. Progress is the main signal; the speed term helps
        early in training when progress per step is tiny.


        In the original, delta progress (~0.0004) was negligible next to the
        speed term, so it behaved like reward 1 with flat penalties.
        """
        # [CI4 change] Optional off-track terms (all off with the defaults, which give
        # exactly the CI3 reward). d = distance to the nearest reference-line point.
        # - w_off ramps 0 -> 1 between offtrack_d0 and offtrack_d1 (how far off track).
        # - Positive rewards shrink to (1 - offtrack_fade) at full w_off, never to 0,
        #   so driving forward on the grass still beats stopping there.
        # - penalty_offtrack_step * w_off per step while off track.
        # - w_return: potential-based term, + w_return per metre moved back toward the
        #   track (and the same - per metre moved away) inside [d0, d1]. Going out and
        #   back in sums to zero, so it cannot be farmed, but it rewards steering back.
        # - The low-speed penalty is multiplied by up to (1 + edge_lowspeed_mult) as the
        #   car gets from edge_d0 to offtrack_d0, so slowing down or crawling next to
        #   the grass costs more than doing it on the track.
        d = self._offcenter()
        w_off = 0.0 if offtrack_d0 is None else self._ramp(d, offtrack_d0, offtrack_d1)
        self._last_offtrack_w = w_off


        d_prog = self._delta_progress()
        progress_reward = progress_scale * d_prog
        speed_reward = (w_speed * float(self._observations[OBS_SPEED]) / self.max_speed
                        if d_prog > 0 else 0.0)


        positive = max(progress_reward, 0.0) + speed_reward
        positive *= 1.0 - offtrack_fade * w_off                    # [CI4 change]
        reward = positive * self._positive_scale(progress_weights, invalid_scale)
        reward += min(progress_reward, 0.0)          # backward progress, unscaled
        # reward += self._low_speed_penalty(min_speed, penalty_lowspeed)
        low_speed = self._low_speed_penalty(min_speed, penalty_lowspeed)
        if edge_d0 is not None and offtrack_d0 is not None:       # [CI4 change]
            low_speed *= 1.0 + edge_lowspeed_mult * self._ramp(d, edge_d0, offtrack_d0)
        reward += low_speed
        reward += penalty_offtrack_step * w_off                     # [CI4 change]
        if w_return and offtrack_d0 is not None and self._prev_offcenter is not None:
            span = offtrack_d1 - offtrack_d0                        # [CI4 change]
            phi_prev = float(np.clip(self._prev_offcenter - offtrack_d0, 0.0, span))
            phi_now = float(np.clip(d - offtrack_d0, 0.0, span))
            reward += w_return * (phi_prev - phi_now)
        if self._invalid_event():
            reward += penalty_offtrack
        return reward

    # ------------------------------------------------------------------
    # Reward 5: heading + centerline + speed  (currently active)
    # ------------------------------------------------------------------
    def _get_reward_5(self, weight_wrongdir=1.0, weight_offcenter=0.1,
                      max_offcenter=20.0, weight_extra_offcenter=0.1,
                      extra_offcenter_penalty=False, weight_lowspeed=0.4,
                      min_speed=10.0, w_progress=0.0, penalty_offtrack=-5.0):
        """Same terms as the original, fixed so standing still is no longer
        the best option.

        Fixes vs. original:
        - Heading credit is scaled by how fast the car moves
          (0 when stopped, full at `min_speed` and above). Our zero-speed fix
          returns heading error 0 for a stopped car, which used to earn the
          maximum heading score of +1 every step.
        - Centerline penalty is scaled down (1.0 -> 0.1) and capped at
          `max_offcenter`, so it can't swamp the other terms. Originally a car
          ~5 m off the reference line lost ~5/step before doing anything.
        - `weight_lowspeed` and `min_speed` were accepted but never used; they
          now drive a graded low-speed penalty.
        - Optional progress term (`w_progress`, e.g. 1000). Off by default to
          stay close to the original; turning it on gives a combined reward.
        - One-time off-track penalty (the original ignored the invalid flag).
        """
        speed = float(self._observations[OBS_SPEED])
        theta = float(self._observations[OBS_HEADING])
        offcenter = min(abs(float(self._observations[OBS_OFFCENTER])), max_offcenter)

        moving = min(speed / min_speed, 1.0) if min_speed > 0 else 1.0
        heading_reward = weight_wrongdir * moving * (math.cos(theta) - abs(math.sin(theta)))

        reward = heading_reward - weight_offcenter * offcenter + speed / self.max_speed
        if extra_offcenter_penalty:
            reward -= weight_extra_offcenter * offcenter
        reward += self._low_speed_penalty(min_speed, -weight_lowspeed)
        if w_progress:
            reward += w_progress * self._delta_progress()
        if self._invalid_event():
            reward += penalty_offtrack
        return reward

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """
        Reset the environment to initiate a new episode.
        :param seed: The seed for the environment's random number generator
        :param options: The options for the environment
        :return: The initial observation and info
        """
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        # Reset the controller
        self.controller.reset_car()

        # Get the initial observations from the game
        self._invalid_flag = 0.0
        self._invalid_penalized = False   # NEW
        self._best_checkpoint = None      # NEW (reward 2)
        self._stuck_steps = 0             # NEW
        self._reset_ci4_state()
        observation = self._update_obs()

        # [CI3 change] Check that the F10 respawn actually happened (README 3.3).
        # A fresh car sits ~0.15% into the lap; >= 0.9 means it spawned just before
        # the line, which SacAgent.train already handles. Anything else means the
        # reset did not register, so try again a few times.
        if self.reset_check:
            for attempt in range(self.reset_retries):
                progress = float(observation[0])
                if progress <= self.reset_max_progress or progress >= 0.9:
                    break
                print(colorize("Reset check: car is at %.2f%% of the lap, resetting again (%d/%d)"
                               % (100 * progress, attempt + 1, self.reset_retries), "red"))
                self.controller.reset_car()
                self._observations = None   # so previous_track_progress starts fresh
                observation = self._update_obs()

        self._last_obs_time = time.time()   # [CI3 change] control interval reference
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray, ignore_done: bool = False):
        """
        Perform an action in the environment and get the results.
        :param action: The action to perform
        :return: The observation, reward, terminated, truncated, info
        """
        # Perform the action in the game
        # print("action", action)
        self.controller.perform(action[0], action[1])

        # [CI3 change] Fixed control interval (README 3.3: step time was not fixed,
        # 17-92 ms). Hold the action until `control_interval` seconds have passed
        # since the previous observation, then observe. Each transition then
        # covers the same amount of driving, so progress-per-step rewards, the
        # stuck patience (in steps) and the step limit mean the same thing in
        # every run, in training and in evaluate.py.
        if self.control_interval is not None and self._last_obs_time is not None:
            wait = self.control_interval - (time.time() - self._last_obs_time)
            if wait > 0:
                time.sleep(wait)

        # Get the new observations
        observation = self._update_obs()
        # self._last_obs_time = time.time()   # [CI3 change]

        now = time.time()
        step_dt = 0.0 if self._last_obs_time is None else min(now - self._last_obs_time, 1)
        self._last_obs_time = now

        speed = float(observation[OBS_SPEED])
        crash_kmh = 0.0
        if (not ignore_done and self.crash_decel is not None
            and self._prev_speed is not None
            and step_dt > 0):
            drop = (self._prev_speed - speed)
            if drop / step_dt > self.crash_decel:
                crash_kmh = drop
        self._prev_speed = speed

        # Progress goal (100% of the track, with 0.99 to account for errors)
        progress_goal = 0.99

        lap_invalid = observation[5]
        lap_count = observation[6]
        track_progress = observation[0]

        # if ignore_done:
        #     terminated = False
        # else:
        #     terminated = lap_count > 1.0 or track_progress >= progress_goal

        # # Truncated gets updated based on timesteps by TimeLimit wrapper
        # truncated = False

        # # Get the reward and info
        # reward = None
        # info = None
        # if not ignore_done:
        #     reward = self._get_reward_5()
        #     info = self._get_info()

        # if ignore_done:
        #     terminated = False
        #     lap_done = stuck = False
        # else:
        #     lap_done = lap_count > 1.0 or track_progress >= progress_goal
        #     # Count consecutive slow steps; end the episode if the car stays stuck
        #     if observation[1] < self.stuck_speed:
        #         self._stuck_steps += 1
        #     else:
        #         self._stuck_steps = 0
        #     stuck = self._stuck_steps >= self.stuck_patience
        #     terminated = lap_done or stuck
        if ignore_done:
            terminated = False
            lap_done = stuck = wrong_way = False
            stalled = False
        else:
            # [CI3 change] README 4.6: rolling backward over the start line makes
            # progress wrap from ~0.00 to ~0.99 in one step, which used to count as a
            # finished lap. Detect that jump and (optionally) end the episode as a
            # failure instead.
            prev_progress = observation[OBS_PREV_PROGRESS]
            crossed_backward = (track_progress - prev_progress) > 0.5
            if self.terminate_wrong_way:
                lap_done = lap_count > 1.0 or (track_progress >= progress_goal and not crossed_backward)
                wrong_way = bool(crossed_backward)
            else:
                lap_done = lap_count > 1.0 or track_progress >= progress_goal
                wrong_way = False
            # Count consecutive slow steps; end the episode if the car stays stuck
            if observation[1] < self.stuck_speed:
                self._stuck_steps += 1
            else:
                self._stuck_steps = 0
            stuck = self._stuck_steps >= self.stuck_patience
            # terminated = lap_done or stuck or wrong_way
            
            d_net = float(track_progress - prev_progress)
            if d_net < -0.5:
                d_net += 1.0
            elif d_net > 0.5:
                d_net -= 1.0
            self._stall_net += d_net
            if self._stall_net > self._stall_best + self.stall_min_gain:
                self._stall_best = self._stall_net
                self._stall_time = 0.0
            else:
                self._stall_time += step_dt
            stalled = (self.stall_timeout_s is not None and self._stall_time >= self.stall_timeout_s)
            self._stalled = bool(stalled)
            terminated = lap_done or stuck or wrong_way or stalled

        truncated = False

        reward = None
        info = None
        # if not ignore_done:
        #     reward = self._reward_fns[self.reward_id]()
        #     if stuck and not lap_done:
        #         reward += self.penalty_stuck
        #     info = {"end_reason": "lap_complete" if lap_done
        #             else "stuck" if stuck else None}
        if not ignore_done:
            reward = self._reward_fns[self.reward_id](**self.reward_kwargs)
            if wrong_way:
                reward += self.penalty_wrong_way          # [CI3 change]
            elif stuck and not lap_done:
                reward += self.penalty_stuck
            elif stalled and not lap_done:
                reward += self.penalty_stall
            if crash_kmh > 0.0:
                reward += max(self.penalty_crash_per_kmh * crash_kmh, self.max_penalty_crash)
            info = {"end_reason": "wrong_way" if wrong_way
                    else "lap_complete" if lap_done
                    else "stuck" if stuck
                    else "stalled" if stalled else None,
                    "offtrack_w": self._last_offtrack_w,
                    "lap_invalid": float(lap_invalid),
                    "offcenter": float(observation[OBS_OFFCENTER]),
                    "edge_slow": float(speed < EDGE_LOG_SPEED\
                                       and observation[OBS_OFFCENTER] >= EDGE_LOG_DIST),
                    "crash_kmh": crash_kmh}
        self._prev_offcenter = float(observation[OBS_OFFCENTER])
        

        return observation, reward, terminated, truncated, info

    def render(self):
        """
        Render the environment; a PyGame renderer is not needed for AC.
        """
        print(colorize("Rendering not supported for this environment!", "red"))

    def close(self):
        """
        Close the environment and the socket connection.
        """
        self._sock.end_training()
        self._sock.on_close()
