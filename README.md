# World's Hardest Game AI

[![CI](https://github.com/duyhale95/Using-Reinforcement-Learning-To-Solving-World-Hardest-Game/actions/workflows/ci.yml/badge.svg)](https://github.com/duyhale95/Using-Reinforcement-Learning-To-Solving-World-Hardest-Game/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MIT License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

This project trains a PyTorch agent to navigate a tile-based game with moving enemies and ordered checkpoints. It compares **DQN and Double DQN** using a shared dueling network, 22 engineered observations, and the same replay and reward pipeline. Three levels support keyboard play and agent training. The archived experiments cover Level 1.

Double DQN reached **37/50 wins (74%) at episode 9,000**, then fell to **3/50 (6%) at episode 10,000**. DQN recorded **18/50 (36%) at episode 10,000**, its best logged evaluation. The [results](#level-1-experimental-results) explain which entries agree with their per-game data.

![A Double DQN agent navigates moving enemies on Level 1](artifacts/media/double_dqn_level1_demo.gif)

[Watch the full Level 1 demo (MP4)](artifacts/media/double_dqn_level1_demo.mp4)

## Quickstart

Run the commands from the repository root. The verification environment used Python 3.13, PyTorch 2.7, Pygame 2.6.1, and PyTMX 3.32. A desktop display is needed for keyboard play and normal rendered playback. Headless training and evaluation initialize no Pygame display.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` and install the same requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python -m hardest_game --help
python -m hardest_game human Level1
python -m hardest_game train Level1 DQN --episodes 1 --eval-interval 1
python -m hardest_game models
python -m hardest_game play Level1 DQN --games 1 --render
python -m hardest_game play Level1 DQN --games 1 --record artifacts/local/level1.mp4
python -m hardest_game plot artifacts/results/Double_DQN_Level1_results.json artifacts/local/double_dqn_replot.png
```

Use the arrow keys to move in keyboard mode. Escape, Backspace, or closing the window exits the selected level. Select `Level2` or `Level3` to play another map. The training command creates the checkpoint used in the playback examples. For a longer experiment, select `DQN` or `Double_DQN` and set `--episodes`, `--eval-interval`, and `--eval-games` as needed. Defaults are 3,000 additional episodes, an evaluation every 300 episodes, and 50 games per evaluation. The trainer evaluates at least 20 games even if a lower count is supplied.

Training writes to `artifacts/local/` by default and resumes from the latest checkpoint for the selected algorithm and level in that directory. Use `--output artifacts/local/<experiment>` for a separate run. Use `play --best` for a best snapshot when one exists, or `play --checkpoint <path>` for a checkpoint in a custom run directory. Relative paths resolve against the checkout root.

**Pretrained weights.** Trained `.pth` weight files are not included in this repository; archived Level 1 replay buffers, results, plots, TensorBoard logs, and the gameplay demo live under `artifacts/`. Run `train` to generate local checkpoints under `artifacts/local/checkpoints/`, or pass `--checkpoint <path>` to `play`. Levels 2 and 3 are implemented and ready for training, while archived metrics and media cover Level 1.

### Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m compileall -q hardest_game tests
pytest -q
```

The test suite runs headlessly and uses temporary directories for checkpoints and generated plots. GitHub Actions runs the same checks on Python 3.12 with CPU-only PyTorch.

## Architecture

```mermaid
flowchart LR
    Maps["TMX maps and tilesets"] --> Env["Pygame level simulation"]
    Keys["Keyboard controls"] --> Human["Human play"]
    Maps --> Human
    Env --> State["22 float32 features"]
    State --> Online["Online dueling Q-network"]
    Online --> Policy["Epsilon-greedy or greedy policy"]
    Policy -->|one-hot action| Env
    Env -->|reward, score, terminal flag| Shaping["Training reward shaping"]
    State --> Replay["Uniform, priority and success replay"]
    Shaping --> Replay
    Replay --> Update["DQN or Double DQN Bellman update"]
    Online --> Update
    Target["Target dueling Q-network"] --> Update
    Update -->|Adam update| Online
    Online -->|soft parameter update| Target
    Online --> Eval["Greedy evaluation"]
    Eval --> Output["Checkpoints, JSON and training plots"]
```

## Environment and control

The full simulation can be modeled as an MDP. Its state includes player position and heading, enemy positions and patrol directions, the current target, the step counter, visited cells, and movement history. A cardinal action changes the player position, then the environment emits a reward, score and terminal flag. The discount is `0.99`. The network observes a compact projection of the full state. Enemy velocity and patrol phase, elapsed time, and reward history are hidden from that observation, so the 22 inputs are a partially observed representation.

The AI selects one action per step. Screen coordinates increase rightward and downward. The 32×32 player rectangle advances 10 pixels per step with no acceleration, inertia, idle action or diagonal action.

| Index | One-hot | Direction | Position change |
| --- | --- | --- | --- |
| 0 | `[1, 0, 0, 0]` | Right | `(+10, 0)` |
| 1 | `[0, 1, 0, 0]` | Down | `(0, +10)` |
| 2 | `[0, 0, 1, 0]` | Left | `(−10, 0)` |
| 3 | `[0, 0, 0, 1]` | Up | `(0, −10)` |

PyTMX reads three orthogonal 21×11 maps with 64×64 tiles. Each occupied tile on the `Wall` layer contributes an axis-aligned collider. Pygame handles rectangle overlap against walls, 28×28 enemy hitboxes, and 32×32 AI targets. The default playfield is 1,320×720 pixels. Each AI step moves the player and checks timeout, enemy overlap, wall overlap, and target overlap in that order. Enemy patrols advance after reward calculation on nonterminal steps. Rendering retains that order and caps display updates at 60 Hz. Headless mode parses the same tile geometry and advances patrols without loading display surfaces or sleeping for frames. Pygame selects the host SDL driver, and an explicitly configured driver still works.

| Level | AI start | AI objective | Enemy movement per nonterminal step |
| --- | --- | --- | --- |
| 1 | `(128, 530)` | Six ordered targets. `(340, 530)` → `(340, 400)` → `(704, 320)` → `(896, 320)` → `(914, 200)` → `(1106, 200)`. | Four horizontal patrollers, 4 px per step, bounds `x=345…935`. |
| 2 | `(260, 332)` | Six ordered targets. `(340, 404)` → `(512, 436)` → `(772, 372)` → `(896, 355)` → `(1006, 340)` → `(1138, 285)`. | Twelve vertical patrollers, 2 px per step, bounds `y=155…484`. |
| 3 | `(675, 375)` | One target at `(590, 210)`. Collecting it sets the score to 10 and ends the episode. | Six clockwise rectangular patrollers, 5 px per step, clamped at `x=608…800`, `y=285…480`. |

Horizontal and vertical patrols reverse when the starting coordinate is already outside a bound, which allows one step of overshoot. Rectangular patrols clamp at corners and change direction for the following step. AI episodes run a single level at a time. Keyboard play uses a 37×37 player, 5 px per axis at up to 20 Hz, and one finish rectangle per map. Enemy contact resets the player to the keyboard-mode spawn. [Environment modules](hardest_game/environment) · [Keyboard play](hardest_game/ui/human.py)

## Observation vector

Let `(x,y)` be the player’s top-left position and `(dx,dy)` the target’s top-left position relative to it. A collision probe places a hypothetical 32×32 player rectangle at its sample point. For these explicit probes, all levels check the wall and bounds without testing enemies. The 20 px probe stride differs from the 10 px action stride. Enemy proximity enters through features 16 and 17.

| Index | Feature | Calculation and range | What it tells the policy |
| --- | --- | --- | --- |
| 0 | Danger right | Collision at `(x+20,y)`, 0 or 1 | Obstacle to the right |
| 1 | Danger down | Collision at `(x,y+20)`, 0 or 1 | Obstacle below |
| 2 | Danger left | Collision at `(x−20,y)`, 0 or 1 | Obstacle to the left |
| 3 | Danger up | Collision at `(x,y−20)`, 0 or 1 | Obstacle above |
| 4 | Facing right | Current heading is right, 0 or 1 | Most recent movement direction |
| 5 | Facing down | Current heading is down, 0 or 1 | Most recent movement direction |
| 6 | Facing left | Current heading is left, 0 or 1 | Most recent movement direction |
| 7 | Facing up | Current heading is up, 0 or 1 | Most recent movement direction |
| 8 | Target left | `dx < 0`, 0 or 1 | Target lies to the left |
| 9 | Target right | `dx > 0`, 0 or 1 | Target lies to the right |
| 10 | Target up | `dy < 0`, 0 or 1 | Target lies above |
| 11 | Target down | `dy > 0`, 0 or 1 | Target lies below |
| 12 | Horizontal distance | `min(abs(dx)/1000, 1)` | Remaining horizontal travel |
| 13 | Vertical distance | `min(abs(dy)/500, 1)` | Remaining vertical travel |
| 14 | Euclidean distance | `min(hypot(dx,dy)/500, 1)` | Straight-line distance |
| 15 | Progress | `min(score/6, 1)` | Checkpoint fraction for Levels 1 and 2, saturated on Level 3 victory |
| 16 | Nearest enemy distance | Minimum Euclidean distance to an enemy hitbox center, capped at 200 px, divided by 100. Range `[0,2]`, with 2 for an empty enemy list. | Closest hazard |
| 17 | Local enemy density | Count centers with both axis distances strictly below 60 px, divide by 4 and cap at 1 | Nearby enemy concentration |
| 18 | Free directions | Number of the four unblocked cardinal probes divided by 4 | Immediate space to maneuver |
| 19 | Path efficiency | For each integer `i` in `range(1, min(floor((abs(dx)+abs(dy))/20), 5))`, probe at `(x,y) + 20i·(sign(dx),sign(dy))`. Return `max(0, 1−0.2·blocked)`. Attainable range `[0.2,1]`. | Obstructions in a short, target-facing line of samples |
| 20 | Area control | Fraction of the nine unblocked points in the centered 3×3 grid at 20 px spacing, including the center | Local open space |
| 21 | Heading alignment | 0.8 if the heading points toward the target on its active axis, 0.5 otherwise | Whether continuing in the same direction closes one component of the gap |

Equal target coordinates make both indicators on that axis zero. The path score is a local heuristic and the enemy density uses current positions. The implementation does no route search or velocity extrapolation. [Observation encoder](hardest_game/rl/observations.py)

## Q-learning and the dueling network

Bellman optimality expresses the optimal action value as expected immediate reward plus discounted optimal continuation value.

$$
Q^*(s,a)=\mathbb{E}\left[r+\gamma(1-d)\max_b Q^*(s',b)\mid s,a\right].
$$

Here $d=1$ for a terminal transition. DQN replaces the tabular action-value function with a neural network and fits bootstrapped targets on batches drawn from experience replay. Online parameters $\theta$ receive gradient updates. Target parameters $\bar\theta$ supply the bootstrap values.

$$
y_{\mathrm{DQN}}=r+0.99(1-d)\max_b Q_{\bar\theta}(s',b)
$$

$$
a^*=\arg\max_b Q_\theta(s',b), \qquad
y_{\mathrm{DDQN}}=r+0.99(1-d)Q_{\bar\theta}(s',a^*).
$$

DQN takes the maximum of the same estimates it uses to evaluate the next action. Maximizing noisy estimates can bias the target upward. Double DQN selects the action with the online network and evaluates it with the target network, which reduces that coupling. Both targets reduce to $r$ on terminal transitions.

Both variants use the same model. Each shared linear layer is followed by LayerNorm, ReLU and dropout. The value and advantage streams have separate parameters.

| Network section | Layers |
| --- | --- |
| Shared feature extractor | `22 → 256 → 128`. Dropout 0.3 after the first ReLU and 0.2 after the second. |
| Value stream $V(s)$ | `128 → 128 → 64 → 1`. First hidden layer has LayerNorm, ReLU and dropout 0.1. Second hidden layer has ReLU. |
| Advantage stream $A(s,a)$ | `128 → 128 → 64 → 4`, with the same normalization, activations and dropout as the value stream. |

The output layers are linear. The model subtracts the mean advantage across the four actions for each observation before adding the scalar value.

$$
Q(s,a)=V(s)+\left(A(s,a)-\frac{1}{4}\sum_{b=0}^{3}A(s,b)\right).
$$

Linear weights use Xavier normal initialization with biases set to 0.01. LayerNorm scales start at 1 and biases at 0. The historical constructor’s fourth positional argument activates optional `NoisyLinear` parameters and buffers, which remain in serialized state dictionaries. The forward pass goes through the ordinary value and advantage streams, so these tensors contribute no exploration noise.

Adam uses a fixed learning rate of **0.0005** with no learning-rate scheduler. Both trainers use mean-squared error. DQN copies the detached prediction vector, replaces the sampled action’s entry with its Bellman target, and averages over all four outputs. Double DQN gathers just the sampled action’s prediction, averages its squared error across samples, and clips the global gradient norm to **1.0**. Target computations are detached. The target network is initialized with a hard copy, then scheduled evaluation episodes that are also divisible by `max(eval_interval // 2, 100)` apply a soft update with $\tau=0.005$, unless training stops at that evaluation.

$$
\bar\theta \leftarrow (1-0.005)\bar\theta + 0.005\theta.
$$

Dropout is active during training, including target computation. Current evaluation switches the online network to evaluation mode, which disables dropout, and restores its previous mode after the rollout. [Model](hardest_game/rl/model.py) · [Bellman updates](hardest_game/rl/updates.py) · [Training loop](hardest_game/rl/training.py)

## Reward shaping

Let $t$ be the current step, $s$ the score, $T$ the timeout limit at that step, and $[z]_+=\max(0,z)$. The timeout is evaluated using the score before collecting a target on that step. Timeout and collision rewards replace the base reward and terminate immediately.

| Reward term | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- |
| Base step cost | −0.003 | −0.001 | −0.0025 |
| Timeout limit $T$ | `1500 + 150·s` | `3000 + 200·s` | `floor(650 + old_distance/200)` |
| Timeout at $t>T$ | −8 | −30 | −8 |
| Enemy overlap | −12 | −20 | −11 |
| Wall or bounds overlap | −6 | −25 | −6 |
| Target collection | +60 and score +1 | +100 and score +1 | Score +10 and terminal victory reward below |
| Victory | On target 6, add $350+0.6[T-t]_++0.25[900-t]_+$ to the step and collection rewards | On target 6, add $500+0.8[T-t]_++0.3[1200-t]_++150$ to the step and collection rewards | On target overlap, set reward to $190+0.2[T-t]_++0.1[600-t]_++45$ |

On steps that continue, the remaining terms are additive:

- **Distance progress.** Write $d_o$ and $d_n$ for the Euclidean distances before and after moving. Levels 1 and 3 add $6(d_o-d_n)/\max(d_o,1)$ when distance decreases and subtract $(d_n-d_o)/\max(d_o,1)$ otherwise. Level 2 adds $\min(5,(d_o-d_n)/10)$ on approach and subtracts $\min(0.5,(d_n-d_o)/50)$ on retreat. When Levels 1 or 2 advance to a new target, the before distance still refers to the collected target and the after distance refers to the new one.
- **First visits.** Levels 1 and 3 add 0.8 on entering a previously unvisited 100×100 cell. Level 2 adds 0.2 for a new 40×40 cell and subtracts 0.1 for revisiting a cell once more than 20 distinct cells have been visited.
- **Stationary and oscillating behavior.** Levels 1 and 3 subtract 4 for no position change and 2.5 for a cardinal reversal after at least four recorded moves. Level 2 subtracts 2 for no change and 1.5 if the last six moves alternate A–B–A–B–A–B with distinct A and B, or the last two moves reverse direction, also after six recorded moves. The movement history holds ten entries and resets per episode. The stationary penalties are defensive under the current movement rules.
- **Level 1 area bonuses.** Inclusive `x,y` intervals, evaluated in order with the first match winning. `[300,500]×[200,500]` adds 1, `[500,750]×[200,500]` adds 2, `[750,950]×[200,500]` adds 3, and `[950,1200]×[150,350]` adds 5.
- **Level 1 enemy proximity.** Nearest distance ≥80 px adds 0.4, ≥60 px adds 0.2, and <40 px subtracts 1.5. Average distance ≥100 px adds 0.3, or ≥80 px adds 0.1. There is a separate 0.5 bonus at `600≤x≤700` when the nearest enemy is at least 70 px away.
- **Level 2 positioning.** Nearest enemy distance in `[80,120]` adds 0.3, `[50,80)` adds 0.1, <40 subtracts 0.5, and >200 subtracts 0.1. The minimum of `x, w−x, y, h−y` adds 0.1 in `[100,200]` and subtracts 0.2 below 50 px.
- **Level 3 area bonuses.** First matching inclusive zone wins. `[300,580]×[200,500]` adds 1, `[580,650]×[280,420]` adds 2, `[650,750]×[280,500]` adds 1.5, `[750,850]×[280,500]` adds 2.5, and `[500,650]×[200,300]` adds 3.
- **Level 3 enemy proximity.** Nearest distance ≥75 px adds 0.35, ≥55 px adds 0.2, and <40 px subtracts 1.2. Average distance ≥95 px adds 0.25, or ≥75 px adds 0.15. A further 0.4 applies in `[580,630]×[270,430]` or `[780,820]×[340,490]` when the nearest enemy is at least 65 px away.

A second shaping pass operates on the raw environment reward before inserting a transition into replay. Any **positive** reward earns another $0.5s$, plus 2 when $t<50$ or 1 when $50\le t<100$. This applies to positive movement rewards as well as collections. After step 200, score zero costs an additional 0.1 per step. A terminal transition gains 10 at score ≥6, 5 at score ≥4, or 2 at score ≥2, using the first matching threshold. A late failure can therefore retain a progress bonus. [Level 1 rewards](hardest_game/environment/level1.py) · [Level 2 rewards](hardest_game/environment/level2.py) · [Level 3 rewards](hardest_game/environment/level3.py)

## Exploration, replay, and evaluation

- **Epsilon-greedy exploration.** Epsilon starts at 0.5 and is floored at 0.01. On an exploratory step, the agent chooses uniformly from the four wall-probed directions that are free. It falls back to a uniform draw over all actions if the set is empty. Exploitation takes the largest online Q value. Every 100 episodes, epsilon is multiplied by 0.95, 0.97, 0.985, 0.99 or 0.995 for the most recent evaluation win rate strictly above 25%, 15%, 5%, 1%, or at most 1%, respectively. Before the first evaluation, the win rate for this schedule is zero.
- **Replay.** A transition stores `(state, one-hot action, shaped reward, next state, done)`. All transitions go into a FIFO buffer of 200,000. Shaped reward above 5, or a positive terminal reward, also enters a 30,000-entry priority buffer. All transitions from an episode scoring at least 4 enter a 20,000-entry success buffer. The agent requests a batch of 32 every second environment step and 128 at episode end. Once the main buffer holds at least the requested size, half is sampled uniformly from it and up to half from the concatenated priority and success pools, without replacement within each draw. A sparse auxiliary pool produces a smaller batch. A transition can appear through more than one pool. Priority is reward-based and sampling within each pool is uniform, with no TD-error weights or importance correction.
- **Evaluation.** Greedy rollouts run from reset until termination or 1,001 steps. The win thresholds are score ≥6 on Levels 1 and 2 and score ≥1 on Level 3. Level 3 awards 10 when the single goal is reached. The JSON stores per-game scores, steps of winning games, mean score, win rate and mean win length. An uninterrupted evaluation with fixed weights and these fixed starts can repeat the same trajectory across games.
- **Snapshots.** Latest weights and uniform replay are saved at evaluation, including the final requested episode when it falls between scheduled evaluations. A strictly higher win rate than the stored best creates a `_BEST` weights/replay pair and a best-stats JSON. Training stops when a new best reaches at least 60%. The checkpoint keeps the original `model_state_dict`, `target_model_state_dict`, `n_games` and `epsilon` fields. The CPU loader also supports the historical model-only wrapper and a matching raw state dictionary. Resume reloads the online and target weights, episode counter, epsilon, uniform replay and result history. Adam state, RNG state, and auxiliary replay pools start fresh.
- **Experiment outputs.** Matplotlib produces curves for episode scores with a 100-episode moving average, evaluation win rate, mean score, and mean steps on wins. The historical TensorBoard directory holds ten event files. Three contain `Loss` and/or `Episode Reward` scalars, and seven contain only the event header. The current training command writes JSON and PNG outputs. Optional TensorBoard viewing uses `python -m pip install tensorboard` followed by `tensorboard --logdir artifacts/tensorboard`. Playback can encode its first rendered rollout as an MP4 with OpenCV using Pygame’s surface converted from RGB to BGR. [Replay and checkpoint code](hardest_game/rl/agent.py) · [Evaluation code](hardest_game/rl/evaluation.py) · [Plotting code](hardest_game/rl/reporting.py)

## Level 1 experimental results

The table separates training scores from greedy evaluation results. Training wins are computed by counting scores of 6 in the archived `episode_scores` arrays. Both best and latest rows agree with their per-game score and win-step arrays. Mean steps per win are rounded to two decimals.

| Archived metric | DQN | Double DQN |
| --- | ---: | ---: |
| Training scores in the JSON history | 10,000 | 10,000 |
| Logged evaluation rounds | 10 | 10 |
| Training episodes with score 6 | 151 | 1,436 |
| Mean score across all logged training episodes | 0.6721 | 2.6397 |
| Maximum training score | 6 | 6 |
| Best evaluation episode | 10,000 | 9,000 |
| Best evaluation wins | 18/50 | 37/50 |
| Best evaluation win rate | 36% | 74% |
| Mean score at best evaluation | 3.70 | 5.38 |
| Mean steps per win at best evaluation | 132.33 | 130.65 |
| Latest evaluation episode | 10,000 | 10,000 |
| Latest evaluation wins | 18/50 | 3/50 |
| Latest evaluation win rate | 36% | 6% |
| Mean score at latest evaluation | 3.70 | 2.36 |
| Mean steps per win at latest evaluation | 132.33 | 151.33 |

[DQN results](artifacts/results/DQN_Level1_results.json) · [DQN best stats](artifacts/results/DQN_Level1_best_stats.json) · [Double DQN results](artifacts/results/Double_DQN_Level1_results.json) · [Double DQN best stats](artifacts/results/Double_DQN_Level1_best_stats.json)

| Episode | DQN win rate and mean score | Double DQN win rate and mean score |
| ---: | ---: | ---: |
| 6,000 | 0%, 0.40 | 10%, 3.26 |
| 7,000 | 4%, 1.40 | 18%, 3.76 |
| 8,000 | 12%, 2.74 | 38%, 3.62 |
| 9,000 | 16%, 2.48 | 74%, 5.38 |
| 10,000 | 36%, 3.70 | 6%, 2.36 |

Double DQN’s best snapshot had 19 more wins than DQN’s best, a 38-percentage-point gap across the two 50-game evaluations. At the common 10,000-episode endpoint, DQN led by 30 points and 1.34 checkpoints per game. That reversal makes best and latest snapshots materially different. The runs also differ in loss scaling and gradient clipping. These two archives cannot isolate the effect of the Double DQN target rule, and the win-rate drop has no established cause.

The first five Double DQN evaluations have internally inconsistent fields. At episode 1,000 the summary reports 6 wins and a 4.56 mean, while the 50 scores contain one win and average 1.36. At episodes 2,000–5,000 each summary reports 4/50 wins, a 9.6% win rate, and a 4.104 mean. The arrays contain zero wins and average 1.16 in those rows, and 4/50 itself equals 8%. Early win-step means also disagree with their arrays. The archived curves retain those reported values. The DQN JSON records that its history was trimmed from 20,000 episodes. The Double DQN JSON identifies a 1,000-episode session starting at 9,000 and retains all 10,000 training scores.

The original evaluator selected greedily but left the network in training mode, allowing dropout to affect action selection. The current evaluator disables dropout. The historical experiments have no recorded seed, independent reruns, or held-out levels in the supplied result files, and pretrained weights are not archived in this repository. The numbers describe the archived Level 1 experiments.

### Archived curves

**DQN through episode 10,000**

![Archived DQN Level 1 training scores, win rate, mean score, and steps to win](artifacts/plots/DQN_Level1_training.png)

**Double DQN through episode 9,000**

The image ends at the best evaluation. The episode-10,000 decline appears in the JSON.

![Archived Double DQN Level 1 training scores, win rate, mean score, and steps to win](artifacts/plots/Double_DQN_Level1_training.png)

## Repository structure

```text
.
├── .gitattributes
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── LICENSE
├── README.md
├── requirements-dev.txt
├── requirements.txt
├── assets/
│   ├── arial.ttf
│   └── Tiles/                 # TMX maps, TSX tilesets, and PNG textures
├── hardest_game/
│   ├── __main__.py            # human, train, play, models, plot
│   ├── paths.py
│   ├── environment/           # Shared physics, patrols, and three levels
│   ├── rl/                    # Model, features, replay, updates, and reporting
│   └── ui/                    # Keyboard controls and human play
├── tests/                     # Headless environment, learning, and CLI tests
└── artifacts/
    ├── media/                # Level 1 Double DQN GIF and MP4
    ├── plots/                # Original Level 1 curves
    ├── replay/               # Four saved buffers of 100,000 transitions each
    ├── results/              # Run histories and best-evaluation summaries
    └── tensorboard/          # Historical event files
```

The generated `artifacts/local/` directory is ignored by Git. Existing artifacts are kept under their respective archive directories.

## Engineering takeaways and future work

- The 22 inputs keep the network small and make its inputs inspectable. Enemy velocity or a short observation history would help resolve states with similar positions and different patrol timing.
- Dense positional rewards provide guidance before the first checkpoint. Because area bonuses repeat each step, they can also reward remaining in a productive-looking region. An ablation of zone bonuses, visitation rewards and replay sampling would show which components drive completion.
- A controlled comparison would hold loss scaling and gradient clipping constant, run multiple seeded trials with explicit evaluation scenarios, and publish checkpoint hashes alongside per-game metrics. Levels 2 and 3 provide targets for testing transfer and measuring how the policy handles different patrol geometry.

## License

[MIT License](LICENSE), with the original Patrick Loeber copyright notice.
