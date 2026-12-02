from copy import deepcopy
import itertools
from gymnasium import Env
import numpy as np
import torch
from torch.optim import Adam
import time
import sac.core as core
from sac.utils.logx import EpisodeLogger, colorize
import os.path as osp

class ReplayBuffer:
    """
    A simple FIFO experience replay buffer for SAC agents.
    """

    def __init__(self, obs_dim, act_dim, size):
        """
        Initialize a replay buffer.
        """

        self.obs_buf = np.zeros(core.combined_shape(
            size, obs_dim), dtype=np.float32)
        self.obs2_buf = np.zeros(core.combined_shape(
            size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros(core.combined_shape(
            size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.done_buf = np.zeros(size, dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, obs, act, rew, next_obs, done):
        """
        Append one timestep of agent-environment interaction to the buffer.
        """

        self.obs_buf[self.ptr] = obs
        self.obs2_buf[self.ptr] = next_obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr+1) % self.max_size
        self.size = min(self.size+1, self.max_size)

    def sample_batch(self, batch_size=32):
        """
        Sample a batch of experiences from the buffer.
        """

        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = dict(obs=self.obs_buf[idxs],
                     obs2=self.obs2_buf[idxs],
                     act=self.act_buf[idxs],
                     rew=self.rew_buf[idxs],
                     done=self.done_buf[idxs])
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}


class SacAgent():
    """
    Soft Actor-Critic (SAC)

    Args:
        env_fn : An OpenAI Gym environment.

        exp_name : Name for the experiment.

        load_path (str): Path to load the model from. (or None to not load)

        ac_kwargs (dict): Any kwargs appropriate for the ActorCritic object.

        seed (int): Seed for random number generators.

        n_episodes (int): Number of episodes to run and train agent.

        replay_size (int): Maximum length of replay buffer.

        gamma (float): Discount factor. (Always between 0 and 1.)

        polyak (float): Interpolation factor in polyak averaging for target 
            networks. Target networks are updated towards main networks 
            according to:

            .. math:: \\theta_{\\text{targ}} \\leftarrow 
                \\rho \\theta_{\\text{targ}} + (1-\\rho) \\theta

            where :math:`\\rho` is polyak. (Always between 0 and 1, usually 
            close to 1.)

        lr (float): Learning rate (used for both policy and value learning).

        alpha (float): Entropy regularization coefficient. (Equivalent to 
            inverse of reward scale in the original SAC paper.)

        batch_size (int): Minibatch size for SGD.

        start_steps (int): Number of steps for uniform-random action selection,
            before running real policy. Helps exploration.

        update_after (int): Number of env interactions to collect before
            starting to do gradient descent updates. Ensures replay buffer
            is full enough for useful updates.

        update_every (int): Number of env interactions that should elapse
            between gradient descent updates. Note: Regardless of how long 
            you wait between updates, the ratio of env steps to gradient steps 
            is locked to 1.

        save_freq (int): How often (in terms of gap between episodes) to save
            the current policy and value function.

        step_duration_limit (int): The maximum duration of a single step in the environment in ms.
            [CI3 change] Actually used as SECONDS (it is compared with time.time()
            differences and passed to time.sleep). Prefer AcEnv(control_interval=...),
            which paces the step at the right point (between action and observation).

        [CI3 change] New options. Every default keeps the previous behavior; main.py
        turns the new behavior on.

        explore_throttle_range (tuple): (low, high) for the throttle/brake axis during
            the random phase. Old: (-1, 1), i.e. braking half the time. Feedback /
            README 4.5: bias toward throttle, e.g. (-0.2, 1.0).

        explore_steer_range (tuple): (low, high) for steering during the random phase.

        explore_action_repeat (tuple): (min, max) number of steps each random action is
            held. A new hold length is drawn for every new random action. Old: (1, 1).
            Holding the throttle lets the car actually build speed, so the replay
            buffer contains examples of fast driving (feedback).

        policy_action_repeat (int): Steps each policy action is held (1 = old behavior).

        update_between_episodes (bool): README 4.7. Run the gradient updates after each
            episode (car braked and stationary) instead of every `update_every` steps
            while the car keeps driving with a stale action. Same 1 update per env step.

        bootstrap_on_timeout (bool): Store only `terminated` (stuck / lap / wrong way)
            as `done` in the replay buffer. Hitting the step limit (`truncated`) is not
            a real end of the task, so the critic should still bootstrap from the next
            state there. Old: done = terminated or truncated.

        normalize_obs (bool): Give a NEW model fixed observation normalization (see
            core.py and AcEnv.obs_norm_*). Loaded models keep whatever they were saved with.
    """

    # def __init__(self, env: Env, exp_name, load_path=None, ac_kwargs=dict(hidden_sizes=[256]*2), seed=0, n_episodes=50,
    #              replay_size=int(1e6), gamma=0.99, polyak=0.995, lr=1e-3, alpha=0.2, batch_size=100, start_steps=10000,
    #              update_after=1000, update_every=50, save_freq=1, step_duration_limit=None):
    def __init__(self, env: Env, exp_name, load_path=None, ac_kwargs=dict(hidden_sizes=[256]*2), seed=0, n_episodes=50,
                 replay_size=int(1e6), gamma=0.99, polyak=0.995, lr=1e-3, alpha=0.2, batch_size=100, start_steps=10000,
                 update_after=1000, update_every=50, save_freq=1, step_duration_limit=None,
                 explore_throttle_range=(-1.0, 1.0), explore_steer_range=(-1.0, 1.0),
                 explore_action_repeat=(1, 1), policy_action_repeat=1,
                 update_between_episodes=False, bootstrap_on_timeout=False, normalize_obs=False):
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
        self.polyak = polyak
        self.start_steps = start_steps
        self.batch_size = batch_size
        self.update_after = update_after
        self.update_every = update_every
        self.save_freq = save_freq
        self.n_episodes = n_episodes
        self.step_duration_limit = step_duration_limit

        # [CI3 change] new options (see the docstring above)
        self.explore_throttle_range = tuple(explore_throttle_range)
        self.explore_steer_range = tuple(explore_steer_range)
        self.explore_action_repeat = tuple(explore_action_repeat)
        self.policy_action_repeat = max(1, int(policy_action_repeat))
        self.update_between_episodes = update_between_episodes
        self.bootstrap_on_timeout = bootstrap_on_timeout
        self.normalize_obs = normalize_obs
        self._held_action = None     # action currently being repeated
        self._hold_left = 0          # steps left to repeat it

        # Setup the logger
        logger = EpisodeLogger(exp_name=exp_name)
        self.logger = logger

        # Load / save
        if load_path is not None:
            # TODO: Fix this
        #     logger.save_config(locals())
            self.start_steps = start_steps = 0
        # else:
        #     logger.save_config(locals())
        logger.save_config(locals())

        # Set the amount of threads to the amount that's available
        torch.set_num_threads(torch.get_num_threads())

        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Action limit for clamping: critically, assumes all dimensions share the same bound!
        act_limit = env.action_space.high[0]

        # Create actor-critic module and target networks
        if load_path is not None:
            # ac = torch.load(load_path)
            # main.py passes the run folder; the model is model.pt inside it
            model_file = osp.join(load_path, 'model.pt') if osp.isdir(load_path) else load_path
            if not osp.isfile(model_file):
                raise FileNotFoundError("No model.pt found at " + model_file)
            # model.pt holds the whole MLPActorCritic object, not just weights,
            # so PyTorch >= 2.6 needs weights_only=False. Only load model files you created.
            ac = torch.load(model_file, map_location='cpu', weights_only=False)
            print(colorize("Loaded model from " + model_file, "green"))
            # [CI3 change] say whether the loaded model normalizes its inputs
            if getattr(ac.pi, 'obs_center', None) is None:
                print(colorize("Loaded model has no observation normalization "
                               "(saved before the CI3 changes); continuing without it.", "yellow"))
        else:
            # ac = core.MLPActorCritic(
            #     env.observation_space, env.action_space, **ac_kwargs)
            # [CI3 change] optionally build the networks with input normalization.
            # (Copy the dict: the default ac_kwargs is shared between calls.)
            model_kwargs = dict(ac_kwargs)
            if normalize_obs:
                model_kwargs['obs_center'] = env.unwrapped.obs_norm_center
                model_kwargs['obs_scale'] = env.unwrapped.obs_norm_scale
            ac = core.MLPActorCritic(
                env.observation_space, env.action_space, **model_kwargs)
        self.ac = ac
        ac_targ = deepcopy(ac)
        self.ac_targ = ac_targ

        # Freeze target networks with respect to optimizers (only update via polyak averaging)
        for p in ac_targ.parameters():
            p.requires_grad = False

        # List of parameters for both Q-networks (save this for convenience)
        # q_params = itertools.chain(ac.q1.parameters(), ac.q2.parameters())
        # [CI3 change] Bug fix: itertools.chain is a one-shot iterator. Adam(q_params)
        # below used it up, so the "freeze Q-networks" loops in _update() iterated
        # over nothing and never froze anything. A list can be iterated every time.
        q_params = list(itertools.chain(ac.q1.parameters(), ac.q2.parameters()))
        self.q_params = q_params

        # Experience buffer
        obs_dim = env.observation_space.shape
        act_dim = env.action_space.shape[0]
        self.replay_buffer = ReplayBuffer(
            obs_dim=obs_dim, act_dim=act_dim, size=replay_size)

        # Count variables (protip: try to get a feel for how different size networks behave!)
        var_counts = tuple(core.count_vars(module)
                           for module in [ac.pi, ac.q1, ac.q2])

        # Set up optimizers for policy and q-function
        self.pi_optimizer = Adam(ac.pi.parameters(), lr=lr)
        self.q_optimizer = Adam(q_params, lr=lr)

        # Set up model saving
        logger.setup_pytorch_saver(ac)

        logger.log(
            '\nNumber of parameters: \t pi: %d, \t q1: %d, \t q2: %d\n' % var_counts)

    def _compute_loss_q(self, data):
        """
        Compute the Q-losses for the Q-networks.
        :param data: The data to use for the loss computation
        """
        o, a, r, o2, d = data['obs'], data['act'], data['rew'], data['obs2'], data['done']

        q1 = self.ac.q1(o, a)
        q2 = self.ac.q2(o, a)

        # Bellman backup for Q functions
        with torch.no_grad():
            # Target actions come from *current* policy
            a2, logp_a2 = self.ac.pi(o2)

            # Target Q-values
            q1_pi_targ = self.ac_targ.q1(o2, a2)
            q2_pi_targ = self.ac_targ.q2(o2, a2)
            q_pi_targ = torch.min(q1_pi_targ, q2_pi_targ)
            backup = r + self.gamma * \
                (1 - d) * (q_pi_targ - self.alpha * logp_a2)

        # MSE loss against Bellman backup
        loss_q1 = ((q1 - backup)**2).mean()
        loss_q2 = ((q2 - backup)**2).mean()
        loss_q = loss_q1 + loss_q2

        # Useful info for logging
        q_info = dict(Q1Vals=q1.detach().numpy(),
                      Q2Vals=q2.detach().numpy())

        return loss_q, q_info

    def _compute_loss_pi(self, data):
        """
        Compute the pi loss for the policy.
        :param data: The data to use for the loss computation
        """
        o = data['obs']
        pi, logp_pi = self.ac.pi(o)
        q1_pi = self.ac.q1(o, pi)
        q2_pi = self.ac.q2(o, pi)
        q_pi = torch.min(q1_pi, q2_pi)

        # Entropy-regularized policy loss
        loss_pi = (self.alpha * logp_pi - q_pi).mean()

        # Useful info for logging
        pi_info = dict(LogPi=logp_pi.detach().numpy())

        return loss_pi, pi_info

    def _update(self, data):
        """
        Perform a single update of the SAC model.
        :param data: The data to use for the update
        """
        # First run one gradient descent step for Q1 and Q2
        self.q_optimizer.zero_grad()
        loss_q, q_info = self._compute_loss_q(data)
        loss_q.backward()
        self.q_optimizer.step()

        # Record things
        self.logger.store(LossQ=loss_q.item(), **q_info)

        # Freeze Q-networks so you don't waste computational effort
        # computing gradients for them during the policy learning step.
        for p in self.q_params:
            p.requires_grad = False

        # Next run one gradient descent step for pi.
        self.pi_optimizer.zero_grad()
        loss_pi, pi_info = self._compute_loss_pi(data)
        loss_pi.backward()
        self.pi_optimizer.step()

        # Unfreeze Q-networks so you can optimize it at next DDPG step.
        for p in self.q_params:
            p.requires_grad = True

        # Record things
        self.logger.store(LossPi=loss_pi.item(), **pi_info)

        # Finally, update target networks by polyak averaging.
        with torch.no_grad():
            for p, p_targ in zip(self.ac.parameters(), self.ac_targ.parameters()):
                # NB: We use an in-place operations "mul_", "add_" to update target
                # params, as opposed to "mul" and "add", which would make new tensors.
                p_targ.data.mul_(self.polyak)
                p_targ.data.add_((1 - self.polyak) * p.data)

    def _get_action(self, observation, deterministic=False):
        """
        Get an action from the actor-critic.
        :param observation: The observation to get an action for
        :param deterministic: Whether to use a deterministic policy (default: False)
        """
        return self.ac.act(torch.as_tensor(observation, dtype=torch.float32), deterministic)

    # [CI3 change] Biased, held random actions for the random phase (feedback).
    def _sample_explore_action(self):
        """
        One random action for the random phase (first start_steps steps).
        - Throttle/brake is drawn from explore_throttle_range (biased toward throttle).
        - Steering is drawn from explore_steer_range.
        - Each new random action is held for a random number of steps drawn from
          explore_action_repeat, so a throttle press lasts long enough to build speed.
        Uses np.random, which is seeded in __init__.
        """
        if self._hold_left <= 0 or self._held_action is None:
            t_lo, t_hi = self.explore_throttle_range
            s_lo, s_hi = self.explore_steer_range
            r_lo, r_hi = self.explore_action_repeat
            self._held_action = np.array([np.random.uniform(t_lo, t_hi),
                                          np.random.uniform(s_lo, s_hi)], dtype=np.float32)
            self._hold_left = np.random.randint(int(r_lo), int(r_hi) + 1)
        self._hold_left -= 1
        return self._held_action.copy()

    def _policy_action(self, observation):
        """[CI3 change] Policy action, held for policy_action_repeat steps (1 = no repeat)."""
        if self.policy_action_repeat <= 1:
            return self._get_action(observation)
        if self._hold_left <= 0 or self._held_action is None:
            self._held_action = self._get_action(observation)
            self._hold_left = self.policy_action_repeat
        self._hold_left -= 1
        return np.array(self._held_action, copy=True)

    def _run_updates(self, n_updates):
        """[CI3 change] Run n_updates gradient updates (shared by both update schedules)."""
        for _ in range(n_updates):
            batch = self.replay_buffer.sample_batch(self.batch_size)
            self._update(data=batch)

    def _log_mean(self, key):
        """
        [CI3 change] Log the mean of a stored diagnostic, or NaN if nothing was stored
        this episode (e.g. LossQ before updates start). Also clears the stored values;
        before this change Q1Vals/Q2Vals/LossQ/LossPi/LogPi were stored on every update
        but never logged or cleared, so they piled up in memory for the whole run.
        """
        vals = self.logger.episode_dict.get(key, [])
        if len(vals) == 0:
            value = float('nan')
        elif isinstance(vals[0], np.ndarray):
            value = float(np.mean(np.concatenate([np.ravel(v) for v in vals])))
        else:
            value = float(np.mean(vals))
        self.logger.log_tabular(key, value)
        self.logger.episode_dict[key] = []

    def train(self):
        """
        Perform SAC training on the environment.
        """
        start_time = time.time()
        total_steps = 0

        logger = self.logger
        env = self.env

        dist_highscore = 0

        # Main loop: collect experience in env and update/log each episode
        for e in range(self.n_episodes):
            print(colorize("Starting episode: " + str(e +
                  1) + "/" + str(self.n_episodes), "yellow"))
            ep_start_time = time.time()
            observation, _ = env.reset()
            ep_reward, ep_steps = 0, 0
            done = False

            # [CI3 change] per-episode bookkeeping for the new log columns
            self._held_action, self._hold_left, hold_mode = None, 0, None
            ep_random_steps = 0
            ep_net_prog, ep_farthest = 0.0, 0.0
            end_reason = None
            last_step_time = None

            ep_offtrack_steps, ep_edge_slow_steps, ep_crashes = 0, 0, 0
            ep_invalid, invalid_at_prog, invalid_dist = 0.0, -1.0, -1.0

            # We store the array speed, x, y, z, of the car in a numpy array for every step
            drive_data = [[observation[1], observation[2],
                           observation[3], observation[4]]]

            while not done:
                step_start_time = time.time()

                # Check if the location is too close to 1.0 when the episode has just started, this means the car started before the start/finish line
                if observation[0] >= 0.9 and ep_steps == 0:
                    while observation[0] >= 0.9:
                        observation, _, _, _, _ = env.unwrapped.step([0.5, 0.0], ignore_done=True)
                        time.sleep(0.5)
                    env.unwrapped.controller.perform(-1.0, 0.0)
                    time.sleep(1.0)
                    env.unwrapped.controller.perform(0.0, 0.0)
                    continue

                # Uniform-random action sampling for the first start_steps steps (before running real policy)
                # This is to encourage exploration
                # if total_steps > self.start_steps:
                #     action = self._get_action(observation)
                # else:
                #     action = env.action_space.sample()
                # [CI3 change] Random phase: throttle-biased random actions, each held
                # for several steps (feedback). With the old defaults
                # (ranges (-1, 1), repeat (1, 1)) this is the same uniform sampling
                # as env.action_space.sample().
                if total_steps > self.start_steps:
                    if hold_mode != 'policy':
                        self._held_action, self._hold_left, hold_mode = None, 0, 'policy'
                    action = self._policy_action(observation)
                else:
                    if hold_mode != 'random':
                        self._held_action, self._hold_left, hold_mode = None, 0, 'random'
                    action = self._sample_explore_action()
                    ep_random_steps += 1

                # Step the env
                # observation_, reward, terminated, truncated, _ = env.step(action)
                observation_, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                ep_steps += 1
                done = terminated or truncated

                # Store step reward and delta progress
                logger.store(StepReward=reward)
                logger.store(DeltaProg=(observation_[0] - observation[0]))

                # [CI3 change] Net progress (unwrapped across the start/finish line; README
                # uses this instead of EpDist), end reason, and real time per step.
                d_prog = float(observation_[0] - observation[0])
                if d_prog < -0.5:
                    d_prog += 1.0
                elif d_prog > 0.5:
                    d_prog -= 1.0
                ep_net_prog += d_prog
                ep_farthest = max(ep_farthest, ep_net_prog)

                step_info = info or {}
                ep_offtrack_steps += int(step_info.get("offtrack_w", 0.0) > 0.0)
                ep_edge_slow_steps += int(step_info.get("edge_slow", 0.0) > 0.0)
                ep_crashes += int(step_info.get("crash_kmh", 0.0) > 0.0)
                if step_info.get("lap_invalid", 0.0) == 1.0 and ep_invalid == 0.0:
                    ep_invalid = 1.0
                    invalid_at_prog = ep_net_prog
                    invalid_dist = float(step_info.get("offcenter", -1.0))

                if done:
                    end_reason = (info or {}).get("end_reason") or ("time_limit" if truncated else None)
                now = time.time()
                if last_step_time is not None:
                    logger.store(StepTime=now - last_step_time)
                last_step_time = now

                # Store experience to replay buffer
                # self.replay_buffer.store(observation, action,
                #                          reward, observation_, done)
                # [CI3 change] Only a real end of the task stops bootstrapping. Hitting
                # the step limit (truncated) is not caused by the state, so treating it
                # as terminal teaches the critic that those states are worth ~0.
                buffer_done = terminated if self.bootstrap_on_timeout else done
                self.replay_buffer.store(observation, action,
                                         reward, observation_, buffer_done)

                # Super critical, easy to overlook step: make sure to update
                # most recent observation!
                observation = observation_
                total_steps += 1

                # We store the speed, x, y, z, of the car in an array for every step
                drive_data.append(
                    [observation[1], observation[2], observation[3], observation[4]])

                # if total_steps >= self.update_after and total_steps % self.update_every == 0:
                #     for j in range(self.update_every):
                #         batch = self.replay_buffer.sample_batch(
                #             self.batch_size)
                #         self._update(data=batch)
                # [CI3 change] The in-loop schedule is kept only for update_between_episodes=False.
                # README 4.7: the game keeps running during these updates (~1 s), so the car
                # drives with a stale action the agent cannot see.
                if (not self.update_between_episodes
                        and total_steps >= self.update_after and total_steps % self.update_every == 0):
                    self._run_updates(self.update_every)
                    last_step_time = None   # don't count the update pause as step time

                # if self.step_duration_limit is not None:
                #     # Stall the program if the episode was too short
                #     step_duration = time.time() - step_start_time
                #     if step_duration < self.step_duration_limit:
                #         print(colorize("Step duration not reached yet, stalling for " + str(self.step_duration_limit -
                #                                                                             step_duration) + "ms...", "yellow"))
                #         time.sleep(self.step_duration_limit - step_duration)
                # [CI3 change] Same logic without printing a line on every single step.
                # (Prefer AcEnv(control_interval=...), see the docstring.)
                if self.step_duration_limit is not None:
                    step_duration = time.time() - step_start_time
                    if step_duration < self.step_duration_limit:
                        time.sleep(self.step_duration_limit - step_duration)

            # [CI3 change] README 4.7, fix 1: update after the episode, with the car braked
            # and standing still, so it never drives blind. One update per environment
            # step taken since update_after, i.e. the same ratio as before.
            n_updates, update_time = 0, 0.0
            if self.update_between_episodes:
                env.unwrapped.controller.perform(-1.0, 0.0)   # brake and hold while updating
                if total_steps >= self.update_after:
                    n_updates = total_steps - max(self.update_after, total_steps - ep_steps)
                    t_up = time.time()
                    self._run_updates(n_updates)
                    update_time = time.time() - t_up
                env.unwrapped.controller.perform(0.0, 0.0)

            # Drive data to numpy arrays
            speed = np.array([x[0] for x in drive_data])
            avg_speed = np.mean(speed)
            x_path = np.array([x[1] for x in drive_data])
            y_path = np.array([x[2] for x in drive_data])
            z_path = np.array([x[3] for x in drive_data])

            # Save the drive data to a JSON file
            logger.save_drive_data(e, speed, x_path, y_path, z_path)

            # Update the highscore
            if observation[0] > dist_highscore:
                dist_highscore = observation[0]

            # Save model
            if e % self.save_freq == 0 or (e == self.n_episodes-1):
                logger.save_state({'env': env}, save_env=False, itr=None)

            # Log info about episode
            logger.log_tabular('Episode', e + 1)
            logger.log_tabular('EpReward', ep_reward)
            logger.log_tabular('EpSteps', ep_steps)
            logger.log_tabular('EpDist', observation[0])
            logger.log_tabular('EpAvgSpeed', avg_speed)
            logger.log_tabular('DistHigh', dist_highscore)
            logger.log_tabular('StepReward', with_min_and_max=True)
            logger.log_tabular('DeltaProg', with_min_and_max=True)
            logger.log_tabular('TotalSteps', total_steps)
            # logger.log_tabular('Q1Vals', with_min_and_max=True)
            # logger.log_tabular('Q2Vals', with_min_and_max=True)
            # logger.log_tabular('LogPi', with_min_and_max=True)
            # logger.log_tabular('LossPi', average_only=True)
            # logger.log_tabular('LossQ', average_only=True)
            logger.log_tabular('EpTime', time.time()-ep_start_time)
            logger.log_tabular('TotalTime', time.time()-start_time)
            # [CI3 change] New columns, appended after the old ones so existing
            # analysis scripts that read columns by name keep working.
            logger.log_tabular('EndReason', end_reason)             # stuck / lap_complete / wrong_way / time_limit
            logger.log_tabular('EpNetProg', ep_net_prog)            # net progress this episode (laps)
            logger.log_tabular('EpFarthest', ep_farthest)           # farthest net progress (laps)
            logger.log_tabular('RandomFrac', ep_random_steps / max(ep_steps, 1))  # share of random-phase actions
            self._log_mean('StepTime')                              # mean seconds per env step (control interval check)
            logger.log_tabular('NumUpdates', n_updates)
            logger.log_tabular('UpdateTime', update_time)
            self._log_mean('LossQ')
            self._log_mean('LossPi')
            self._log_mean('Q1Vals')
            self._log_mean('LogPi')

            logger.log_tabular('OfftrackFrac', ep_offtrack_steps / max(ep_steps, 1))
            logger.log_tabular('EdgeSlowFrac', ep_edge_slow_steps / max(ep_steps, 1))
            logger.log_tabular('Crashes', ep_crashes)
            logger.log_tabular('LapInvalid', ep_invalid)
            logger.log_tabular('InvalidAtProg', invalid_at_prog)
            logger.log_tabular('InvalidDist', invalid_dist)

            logger.episode_dict['Q2Vals'] = []   # not logged; just stop it piling up
            logger.dump_tabular()

        # Close the environment
        self.env.close()
