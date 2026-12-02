# Teaching SAC to Drive a Lap in Assetto Corsa

Semester project for DSAN 6600: Deep Learning and Neural Networks.

We train a Soft Actor-Critic (SAC) agent to drive a Ferrari 458 GT2 around Silverstone 1967 in the racing simulator Assetto Corsa, starting from the open-source [ACRL](https://github.com/Jurredr/ACRL) setup. The agent sees only telemetry (lap progress, speed, position, heading and distance from a reference line) and controls a virtual gamepad. The goal was **one valid lap from a standing start**, learned only by driving.

**Final result.** No checkpoint completed a valid lap. On 20 held-out episodes each, the CI2 baseline never moved (0.03% of a lap), the CI3 model with our data-centric extension drove a median 97.6% of the lap and crossed the finish line 5 times, but the game marked all 20 of its laps invalid. Our final reward change, which penalized leaving the track and crashing, helped *training* episodes past the first corner, but the final checkpoint did worse on held-out runs: it left the track about 5.5% into the lap and usually stopped by 8%. The project's main findings are about why: what the replay buffer contains decided whether SAC learned to drive at all, and gains measured on training episodes did not carry over to held-out runs.

## At a Glance

| Rubric item | Where to look |
| --- | --- |
| Story from Check-In 1 to the final model | [2. Project Timeline](#2-project-timeline); write-ups for [Check-In 1](check-in-1.md), [Check-In 2](check-in-2.md), [Check-In 3](check-in-3.md) |
| Problem and motivation | [1. Problem and Motivation](#1-problem-and-motivation) |
| Environment, data, how to run training and evaluation | [4. Setup and Reproducibility](#4-setup-and-reproducibility) |
| Small demo path (no game needed) | [4.4 Quick Demo](#44-quick-demo-no-game-needed): [`notebooks/results_demo.ipynb`](notebooks/results_demo.ipynb) |
| Data and evaluation protocol | [5. Data and Evaluation](#5-data-and-evaluation) |
| Models: CI2 baseline, CI3 extension, final reward | [6. Models](#6-models) |
| Results and comparisons | [7. Results](#7-results) |
| Failure analysis | [8. Failure Analysis](#8-failure-analysis) |
| Limitations and future work | [9. Limitations](#9-limitations), [10. Future Work](#10-future-work) |

### Headline numbers (held-out evaluation, 20 episodes per model, deterministic policy)

| Metric | CI2 baseline | CI3 model | Final model |
| --- | --- | --- | --- |
| Valid laps (main goal) | 0 / 20 | 0 / 20 | 0 / 20 |
| Crossed the finish line | 0 / 20 | 5 / 20 | 0 / 20 |
| Laps marked invalid by the game | 0 / 20 (never moved) | 20 / 20 | 20 / 20 |
| Median net progress per episode | 0.03% | 97.6% | 7.9% |
| Best farthest progress | 0.03% | 99.97% | 52.0% |
| Median average speed | 0.8 km/h | 73.4 km/h | 33.6 km/h |
| Training steps (one seed) | 149,038 | 140,541 | 612,689 |

![Held-out evaluation of the three checkpoints](figures/final_eval_comparison.png)

*Farthest progress in each of the 20 held-out episodes per model. Red diamonds: episodes that crossed the finish line on a lap the game had already marked invalid.*

## 1. Problem and Motivation

AI opponents largely decide how challenging and fun a racing simulator feels. Unlike chess or Go, racing needs continuous control of steering, throttle and brake in real time, and one small mistake can ruin a corner or invalidate a lap. We wanted to see how far an agent that learns only by driving can get, with the compute of a student laptop.

| Stage | Goal | Measure | Outcome |
| --- | --- | --- | --- |
| **1. Complete a lap (main goal)** | From the standard start, drive to the finish line without the game ever marking the lap invalid | Valid-lap rate on held-out episodes | Not reached (0 / 20 for every checkpoint) |
| **2. Catch the built-in AI (stretch goal)** | Close the gap to Assetto Corsa's built-in AI in the same car and track (1:25.454, set on faster tires) | Median valid lap time | Not attempted |

**Scope.** One car (Ferrari 458 GT2), one track (Silverstone 1967), practice session, no opponents, fixed conditions, one training seed per run.

## 2. Project Timeline

| Check-in | Question | What we did | What we learned | Write-up |
| --- | --- | --- | --- | --- |
| **CI1** (Sept 30) | Can ACRL run, and what should we measure? | Proposal, data audit of the public ACRL setup, five-episode pilot, evaluation plan | The pipeline runs; we set "valid lap rate" as the main metric | [check-in-1.md](check-in-1.md) |
| **CI2** (Oct 28) | Does SAC learn with the ACRL reward? | Overnight baseline run (570 episodes) and a revised-reward run; seven bugs found and fixed | The policy learned to stand still (3.4 → 0.8 km/h); the replay buffer held almost no driving, and updates paused control mid-episode | [check-in-2.md](check-in-2.md) |
| **CI3** (Nov 18) | Does changing the training data fix it? | Data-centric extension (structured exploration + observation normalization) plus shared fixes; held-out evaluation; ablation | The car drives most of the lap (median 97.6%), but every lap is invalid | [check-in-3.md](check-in-3.md) |
| **Final** (Dec) | Can reward shaping keep the car on the track? | Off-track, recovery and crash terms; progress-based stall rule; 613k training steps; held-out evaluation | Training episodes improved at the first corner, but the final checkpoint did worse on held-out runs | This README |

## 3. Repository Layout

| Path | Contents |
| --- | --- |
| `README.md` | This report (final write-up) |
| `check-in-1.md`, `check-in-2.md`, `check-in-3.md` | Earlier write-ups as submitted |
| [`code/`](code/) | Final code: in-game app, training and evaluation scripts, two trained checkpoints |
| [`notebooks/results_demo.ipynb`](notebooks/results_demo.ipynb) | Rendered notebook that rebuilds the main tables and figures from `logs/` |
| [`figures/`](figures/) | All plots in the write-ups |
| [`logs/`](logs/) | `progress.txt` of every run discussed and the held-out evaluation CSVs |
| [`slides/`](slides/) | Final presentation, with and without backup slides: HTML with playable videos (images in `slides/assets/`, videos from `videos/`) and PDF copies |
| [`videos/`](videos/) | Screen recordings: a held-out run of the final model and an Assetto Corsa gameplay clip used on the title slide |

```
code/
├── ACRL.py                         # In-game app (runs inside Assetto Corsa): sends telemetry, F10 respawn
├── LICENSE                         # GPL-3.0, inherited from upstream ACRL
├── track_data/spline_points.csv    # Reference path of Silverstone 1967 (from upstream ACRL)
└── standalone/
    ├── requirements.txt
    ├── main.py                     # Settings, hyperparameters; start or resume training
    ├── evaluate.py                 # Held-out evaluation (no learning), writes a CSV
    ├── ac_controller.py            # Virtual Xbox controller (vgamepad)
    ├── ac_socket.py                # Socket server the in-game app connects to
    ├── test_gamepad.py             # Checks that inputs reach the game
    ├── sac/
    │   ├── ac_environment.py       # Gymnasium environment: observation, reward, episode end rules
    │   ├── sac.py                  # SAC agent, replay buffer, training loop, logging
    │   ├── core.py                 # Actor and critic networks (with input normalization)
    │   └── utils/                  # Reference-path geometry, logging
    └── experiments/
        ├── ci3_track_start_resume/model.pt     # CI3 checkpoint (held-out: 97.6% median progress)
        └── almost_final_1_resume_2/model.pt    # Final checkpoint
```

Changes against upstream ACRL are marked in the code with `[CI3 change]`, `[CI4 change]` or `[eval fix]`, with the old code kept as comments.

## 4. Setup and Reproducibility

### 4.1 Environment

| Component | What we used |
| --- | --- |
| OS | Windows 11 (x64 laptop, and Windows 11 ARM in VMware Fusion on a MacBook Air M5, 32 GB) |
| Game | Assetto Corsa (Steam) with [Content Manager](https://acstuff.club/app/) to start sessions |
| Python | 3.11 for training and evaluation; the in-game app runs on Assetto Corsa's own Python 3.3 |
| Packages | [`code/standalone/requirements.txt`](code/standalone/requirements.txt): `torch`, `numpy`, `gymnasium`, `vgamepad`, `matplotlib`, `joblib`, `mpi4py`, `keyboard`, `cmake` |
| Gamepad driver | `vgamepad` installs the ViGEmBus driver on first install (accept the prompt) |
| Compute | CPU only. Training runs in real time with the game: about 60 ms per step, so 100k steps take about 2–2.5 hours |

```
cd code/standalone
pip install -r requirements.txt
```

### 4.2 Data

There is no static dataset: all data comes from the agent driving in the game. The only external file is the reference path of the track, [`code/track_data/spline_points.csv`](code/track_data/spline_points.csv), taken from [upstream ACRL](https://github.com/Jurredr/ACRL/tree/master/track_data). Every run writes its own data to `code/standalone/experiments/<run name>/`:

| File | Contents |
| --- | --- |
| `progress.txt` | One row per episode: reward, steps, progress, speed, end reason, losses, off-track share, crashes, lap-invalid flag |
| `drive_data.json` | Speed and x/y/z position at every step (used for trajectory plots; large, not committed) |
| `model.pt` | The actor-critic, saved after every episode |
| `config.json` | All settings of the run |

The logs of every run discussed here are in [`logs/`](logs/), so all reported numbers can be checked without the game.

### 4.3 Game Setup (once)

1. Follow the [upstream ACRL setup](https://github.com/Jurredr/ACRL#readme) for the in-game app, then replace its `ACRL.py` with [`code/ACRL.py`](code/ACRL.py) (in `assettocorsa/apps/python/ACRL/`) and enable the **ACRL** app in Content Manager (Settings → Apps).
2. If the app log shows `No module named '_socket'`, copy `_socket.pyd` and `select.pyd` from a Python 3.3 64-bit install into `assettocorsa/apps/python/ACRL/third_party/stdlib64/`.
3. In Content Manager, set up a **Practice** session: Silverstone 1967, Ferrari 458 GT2, medium tires, **start from the starting line**, automatic gear shifting and automatic clutch on. Limiting the game to 30 FPS keeps the step time stable on a laptop.
4. Start the session, press **Drive**, and keep the game window visible. The app connects to the Python side automatically and locks the top-down camera while the agent drives.
5. Optional: `python test_gamepad.py` checks that throttle, brake and steering reach the car.

### 4.4 Quick Demo (no game needed)

[`notebooks/results_demo.ipynb`](notebooks/results_demo.ipynb) is committed with its outputs. It rebuilds the held-out comparison table and figure, the baseline failure, the CI3 ablation, the final-reward comparison and the final failure analysis from `logs/`.

```
pip install pandas matplotlib jupyter
cd notebooks
jupyter notebook results_demo.ipynb      # then Run All (about 10 seconds)
```

**Short demo with the game** (about 5 minutes): with the session from 4.3 running, evaluate a committed checkpoint for three episodes:

```
cd code/standalone
python evaluate.py --model experiments/ci3_track_start_resume --episodes 3 --out experiments/demo_ci3.csv
python evaluate.py --model experiments/almost_final_1_resume_2 --episodes 3 --out experiments/demo_final.csv
```

### 4.5 Training

```
cd code/standalone
python main.py
```

`main.py` asks two questions: `Load previous model? (y/n)` and the experiment name. All settings are at the top of `main.py` (`ENV_KWARGS` for the environment and reward, `HYPERPARAMS` for SAC). A new run starts with 10,001 random actions before the policy takes over.

- **Resume** a run: answer `y`, give the run folder (for example `experiments/almost_final_1_resume`), and a **new** experiment name (reusing a name overwrites its logs). Only the networks are restored: the replay buffer, optimizers and step counter start fresh.
- **Stop** a run: close the Python window. The model is saved after every finished episode; the episode in progress is lost.
- **Budget**: our final model took 612,689 steps (about 14 hours) over three runs.

### 4.6 Evaluation

```
python evaluate.py --model experiments/<run name> --episodes 20
python evaluate.py --random --episodes 20 --seed 0          # random-action reference
```

`evaluate.py` loads `model.pt`, drives with the deterministic (mean) action, runs no gradient updates and keeps no replay buffer. It writes one row per episode to `experiments/eval_<run name>.csv` and prints a summary (`Done: 0/20 valid laps | median net progress ...`). Twenty episodes take up to about 80 minutes.

**Troubleshooting.** If the car does not move, click the game window so it has focus. If the evaluation stops with an error, restart the game before rerunning: the in-game app does not reconnect after its socket closes.

## 5. Data and Evaluation

### 5.1 Task as a reinforcement-learning problem

| Item | Definition |
| --- | --- |
| Observation (10 values) | Lap progress, speed, world x/y/z, lap-invalid flag, lap count, previous lap progress, heading error, distance from the reference path |
| Action (2 values in [−1, 1]) | Combined throttle/brake, steering |
| Step | Action held until at least 50 ms have passed since the last observation; measured 60–80 ms in practice |
| Episode start | F10 respawn at the start line; the car is driven over the line before the episode begins |
| Episode end | Stuck (100 steps below 2 km/h), no new progress for 60 s (final runs), reversing over the start line, or 4,000 steps |

### 5.2 Evaluation protocol

Training episodes come from a stochastic policy whose weights change every episode, so all models are compared on separate held-out episodes.

| Item | Setting |
| --- | --- |
| Tool | `evaluate.py` (no learning, nothing enters a replay buffer) |
| Episodes | 20 per checkpoint |
| Policy | Deterministic mean action |
| Checkpoint | Last `model.pt` of each run, fixed before evaluation |
| Seeds | One training seed (0) per model |
| Valid lap | The game's lap count goes up because the car crossed the finish line going forward, and the game never marked the lap invalid |

| Metric | Role |
| --- | --- |
| Valid-lap rate | Main metric |
| Finish-line crossings, net and farthest progress | Progress before a valid lap is reached |
| Where the lap first became invalid (% of lap, distance from the reference path) | Failure analysis (added for the final evaluation) |
| Average speed, end reason, crashes, off-track share | Secondary |

## 6. Models

All models use the same SAC setup: actor MLP 10 → 256 → 256 with a tanh-squashed Gaussian, two critic MLPs 12 → 256 → 256 → 1 with Polyak-averaged targets (0.999), Adam (learning rate 1e-3), γ = 0.99, fixed entropy weight α = 0.2, batch 32, replay buffer 10⁶. About 208,000 trainable parameters.

### 6.1 CI2 baseline

ACRL's SAC with a revised progress + speed reward (`reward_id = 4`) and stuck termination. Random warm-up actions were uniform in [−1, 1] and drawn every step; gradient updates ran every 50 steps while the car kept driving. Details: [check-in-2.md](check-in-2.md).

### 6.2 CI3 extension: data-centric changes

| Part | Change | Why |
| --- | --- | --- |
| Structured exploration | Warm-up throttle/brake drawn from [−0.2, 1] instead of [−1, 1], steering from [−0.5, 0.5], each action held 5–15 steps | Uniform actions braked half the time and never held the throttle, so the buffer had almost no driving (2.1 km/h median) |
| Observation normalization | Each input mapped to about [−1, 1] with fixed constants stored in `model.pt` | Raw coordinates (±1,000 m) swamped the other inputs |

Shared fixes applied to every condition from CI3 on: updates between episodes with the car braked, stuck penalty −40 → −100, reversing over the line ends the episode, F10 reset check, 50 ms minimum step, no terminal flag at the step limit, and a bug that left the critics unfrozen during the policy update. Details: [check-in-3.md](check-in-3.md).

### 6.3 Final reward: staying on the track

CI3 laps were all invalid, so the final runs reward staying on the track (`ENV_KWARGS` in `main.py`, implemented in `AcEnv._get_reward_4` and `AcEnv.step`):

| Term | Setting |
| --- | --- |
| Off-track fade | Beyond 7 m from the reference path, positive reward fades linearly to 30% at 15 m |
| Off-track step penalty | Up to −0.2 per step, scaled by the same 7–15 m ramp |
| Return term | +0.5 per meter moved back toward the track within 7–15 m (and −0.5 per meter moved away), so going out and back sums to zero |
| Edge low-speed penalty | The low-speed penalty grows up to 2.5× between 5 and 7 m |
| Lap-invalid penalty | −10 once (was −5), positive rewards no longer halved afterwards |
| Crash penalty | −0.5 per km/h lost in a step that decelerates faster than 120 km/h/s, at most −30 |
| Stall rule | End the episode (−100) after 60 s without 0.5% of new lap progress |

**A bug we found and fixed.** In the first run with these settings (`ci5_run_20261128`), `AcEnv.step` called the reward function without its settings and never added the crash penalty, so that run trained with all of the terms above switched off except the stall rule. Two log columns were also always constant. We fixed all three, kept the bug run as an exploratory comparison (7.4), and trained the final model with the fixed code: `almost_final_1` (100,550 steps) → `almost_final_1_resume` (387,960) → `almost_final_1_resume_2` (124,179).

## 7. Results

### 7.1 Held-out comparison

See the [headline table](#headline-numbers-held-out-evaluation-20-episodes-per-model-deterministic-policy) and figure at the top. Evaluation results: [CI2](logs/eval/eval_reward_check_2_resume.csv), [CI3](logs/eval/eval_ci3_track_start_resume.csv), [final](logs/eval/eval_almost_final_1_resume_2.csv).

- **CI2 → CI3.** Median progress rose from 0.03% to 97.6% and the car crossed the finish line for the first time. This mixes the extension with the shared fixes, so it measures how far the project moved, not the extension alone.
- **CI3 → final.** Median progress fell from 97.6% to 7.9%, and the final model never crossed the line. In 17 of 20 episodes its lap became invalid by 7% of the lap. The difference is far larger than the spread between episodes of either model, so the regression of this checkpoint is clear, but with one training seed per model we cannot say how much of it comes from the reward change versus the long, twice-resumed training.

### 7.2 Why the CI2 baseline failed

Over the 570-episode overnight run, median speed fell from 3.4 to 0.8 km/h while reward rose slightly: the original reward did not pay for progress, so moving only added risk. About 60% of the car's movement also happened while the agent was paused for gradient updates. ([check-in-2.md, Section 4](check-in-2.md#4-failure-analysis))

![Baseline learning curves](figures/overnight_learning_curves.png)

### 7.3 CI3 ablation: structured exploration

Same code, normalization and budget (about 39k steps); only the random warm-up differs. Training logs only, and the two runs used machines with different step times (about 80 vs. 62 ms).

| | Structured exploration | Uniform actions |
| --- | --- | --- |
| Random-phase median speed | 31.6 km/h | 2.7 km/h |
| Policy-phase median speed | 34.0 km/h | 23.7 km/h |
| Policy-phase median farthest progress | 12.4% | 11.6% |

Structured exploration changed what the replay buffer contained far more than it changed the later policy within this budget.

### 7.4 Final reward: training episodes (exploratory)

The bug run (terms off) and the final runs (terms on) share code and settings otherwise. This compares training episodes, one seed each, with different budgets, and the final runs were resumed twice with an empty buffer, so it is exploratory, not a controlled ablation.

| Training episodes driven by the policy | Terms off (bug run) | Terms on (final runs) |
| --- | --- | --- |
| Episodes | 198 | 366 |
| Ended at the first corner (12–13% of the lap) | 41% | 7% |
| Got past the first corner (> 13.5%) | 17% | 46% |
| Crashes per episode | 3.2 | 1.7 |
| Lap marked invalid | 99% | 90% |
| Best farthest progress | 55% | 68% |

![First-corner comparison](figures/final_first_corner.png)

In training, the new terms did what they were designed for at the first corner: fewer episodes died there and crashes almost halved. Overall progress, however, flattened after about 200k steps at a median of about 15% of the lap, and no training episode completed a lap in 613k steps.

![Final reward training curve](figures/final_training_curve.png)

## 8. Failure Analysis

| Failure | Evidence | Likely cause |
| --- | --- | --- |
| **Baseline stands still** (CI2) | Speed 3.4 → 0.8 km/h over 570 episodes; held-out progress 0.03% | Reward without a progress term; random phase that rarely drove; agent blind during updates |
| **Every CI3 lap invalid** | 20 / 20 held-out laps invalid while reaching 97% of the lap | Reward charged leaving the track only once (−5) and then halved positive rewards: small next to the progress earned by driving on |
| **Training stalls at the 12.5% corner** (CI3 reward) | 41% of policy episodes in the bug run end at 12–13% of the lap; in the CI3 runs many stopped at the same spot, against a wall that juts out at the corner exit | Car reaches the first right-hander too fast; the observation has no look-ahead of upcoming curvature |
| **Final model leaves the track early on held-out runs** | 17 / 20 laps invalid at a median 5.5% of the lap, 7.8 m from the reference path; 13 / 20 episodes stop at 7–9% | The deterministic policy drifts wide on the opening straight. The lap becomes invalid just past the 7 m point where our off-track penalty begins, so the shaping started acting only after the damage was done. After leaving the track the car rarely recovers (17 stuck, 2 stalled) |
| **Training gains did not transfer** | Training: 46% of episodes past the first corner. Held-out: median 8%, 13 / 20 stopping before the corner | Training episodes mix many intermediate policies and sampled actions (α = 0.2); we did not select the checkpoint by held-out performance |
| **Silent reward bug** | `ci5_run_20261128` trained with the new terms off; found only by reading the code after the run | Reward components were not logged per step, so nothing in the logs showed the terms were zero |

Additional evidence for the CI3 failures (trajectories, stuck locations, examples) is in [check-in-3.md, Section 6](check-in-3.md#6-failure-analysis).

## 9. Limitations

- **One seed per run.** Every comparison rests on one training run per condition; we could not measure seed-to-seed variation.
- **Confounded comparisons.** CI2 → CI3 changed the extension and the shared fixes together. The final-reward comparison uses training episodes with different budgets, and the final model was resumed twice with an empty replay buffer each time.
- **Real-time training on laptops.** About 60 ms per step and CPU only limited each model to 140k–613k steps. Runs used two machines (about 60 vs. 80 ms per step), which changes how much driving one step covers.
- **One car, one track, fixed conditions.** Results say nothing about other cars, tracks or weather.
- **Evaluation details.** The validity flag comes from the game's cut detection. Twenty held-out episodes per model cannot separate small differences. Where a CI3 lap first became invalid was not recorded; we added that column only for the final evaluation.
- **Manual steps.** Starting a session (pressing Drive) and restarting the game after the socket closes are manual, which makes long unattended runs fragile.

## 10. Future Work

1. **Select checkpoints by held-out evaluation**, run every few hours during training, instead of using the last checkpoint.
2. **Penalize the step where the lap becomes invalid** using the game's flag directly, rather than a fixed distance from a reference path that does not match the track edge everywhere.
3. **Log every reward component** per episode, so a term that is silently zero shows up immediately.
4. **Add a look-ahead input** (curvature of the next 100–200 m) so the policy can anticipate corners.
5. **Tune the entropy weight automatically** and evaluate the same checkpoint with sampled and mean actions to separate exploration noise from policy quality.
6. **Run several seeds** for the two key comparisons (CI2 vs. CI3, and the final reward on vs. off), with the same machine and budget.

## Demo Artifacts

| Artifact | Where |
| --- | --- |
| Rendered results notebook | [`notebooks/results_demo.ipynb`](notebooks/results_demo.ipynb) |
| Short screencast of a held-out run | [`videos/Assetto Corsa 2026-12-02 15-59-07.mp4`](videos/Assetto%20Corsa%202026-12-02%2015-59-07.mp4): final model, held-out run, top-down camera (about 33 s) |
| Presentation slides | Final presentation with playable videos: [`slides/final_presentation.html`](slides/final_presentation.html) (8 main slides) and [`slides/final_presentation_with_backup.html`](slides/final_presentation_with_backup.html) (adds 5 backup slides for Q&A). GitHub shows HTML as source, so download or clone the repository and open the file in a browser (arrow keys move between slides; click a video to play it). Static copies without video: [`final_presentation.pdf`](slides/final_presentation.pdf), [`final_presentation_with_backup.pdf`](slides/final_presentation_with_backup.pdf) |

## AI Disclosure

Claude (Anthropic) was used to edit the README structure, to help with plotting scripts, to analyze the logs, and to suggest debugging ideas and code fixes. All results come from our own training runs, and the numbers and figures were checked against the files in `logs/`.
