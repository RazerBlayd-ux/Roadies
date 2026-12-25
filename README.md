# Roadies

Roadies is a top-down driving simulator built with Pygame and PyTorch. Drive through four lanes of two-way traffic, train a car with Proximal Policy Optimization (PPO), or compare how different policies handle the same traffic scenarios.

Cars, bikes, trucks, auto-rickshaws and SUVs follow rule-based traffic logic. They adjust their speed, overtake slower vehicles and merge back into traffic. The learning agent controls one car and earns rewards for making forward progress while maintaining a safe gap.

[Mid Evaluation Report (PDF)](mid-evaluation-report.pdf) · [Quick start](#quick-start) · [Run the trained agent](#run-the-trained-agent) · [Controls](#controls) · [Training](#training) · [Evaluation](#evaluation) · [Checkpoint comparison](#checkpoint-comparison) · [Performance](#performance) · [Tests](#code-and-tests)

## Quick start

Run the commands from the repository root, where `main.py` and `requirements.txt` are located. Use Python 3.10 or newer with compatible PyTorch and pygame-ce packages. Training uses CUDA when PyTorch detects it and falls back to the CPU otherwise.

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, use `.\venv\Scripts\python.exe` in place of `python` after creating the environment. If you already have a working environment, skip its creation.

**Linux and macOS**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The simulator starts in manual mode. Press **P** to hand control to a randomly initialised agent. Driving in the simulator does not update the policy.

### Run the trained agent

The repository includes [ppo_500.pt](checkpoints/ppo_500.pt), a PPO agent trained for 500 cycles. After installing the dependencies, run this command from the repository root to watch it drive. No training or separate download is required.

```bash
python main.py --agent --checkpoint checkpoints/ppo_500.pt --seed 1001
```

Use `python main.py --agent` to watch an untrained policy. The optional `--seed` sets the initial traffic scenario. The agent samples its actions, so repeating the traffic seed alone can produce different drives.

## Controls

| Key | Action |
| --- | --- |
| W / ↑ | Accelerate |
| S / ↓ | Brake, then reverse in manual mode |
| A / D or ← / → | Steer |
| P | Switch between manual and agent control |
| Space | Pause or resume |
| R | Restart with the same traffic seed |
| N | Start a new traffic scenario |
| F | Recover the car in a forward lane |
| H / V | Toggle collision boxes / vehicle speeds |
| X | In agent mode, replace the in-memory policy with fresh weights and restart the road. Saved files stay unchanged. |
| Esc | Exit |

## Training

### Check the setup

Run one training cycle with four parallel simulations and evaluate the saved checkpoint on two episodes.

```bash
python -m training.train --cycles 1 --fast --output checkpoints/trial.pt --save-at 1
python -m evaluation.evaluate --checkpoint checkpoints/trial_1.pt --episodes 2 --seed 1001 --output reports/trial.html
```

Open `reports/trial.html` in a browser to inspect the results. To compare single and parallel simulations, [measure rollout speed](#measure-rollout-speed).

### Train from scratch

Use a separate output name to keep the bundled agent intact. This run starts with fresh weights.

```bash
python -m training.train --cycles 500 --fast --output checkpoints/run1.pt --save-at 100 250 500
```

Each cycle collects 2,048 decisions **in total** across the simulations, then updates the policy. The full run collects 1,024,000 decisions. Omit `--fast` to use a single simulation. Saving snapshots during the run keeps the same Adam optimiser active throughout.

| Output | Contents |
| --- | --- |
| `checkpoints/run1.pt` | Latest weights and cycle count, updated after each cycle |
| `checkpoints/run1_100.pt`, `checkpoints/run1_250.pt`, `checkpoints/run1_500.pt` | Snapshots for comparison |
| `reports/run1_performance.csv` | One row per completed training episode |
| `reports/run1_performance.html` | Self-contained training dashboard |

Training creates `checkpoints/` automatically. The default output `checkpoints/ppo.pt` is already included, so specify a new filename with `--output`. Bare filenames also go in `checkpoints/`. Create any other output directory before running the command. Training refuses to overwrite existing checkpoints. For another run, choose a new name such as `--output checkpoints/run2.pt`.

### Continue from a checkpoint

```bash
python -m training.train --checkpoint checkpoints/ppo_500.pt --cycles 100 --fast --output checkpoints/continued.pt --save-at 550 600
```

`--cycles` counts **additional** cycles. `--save-at` uses **absolute** cycle numbers. This example starts at cycle 500 and writes snapshots at 550 and 600. Loading a checkpoint restores the weights and cycle count and starts a fresh optimiser.

## Evaluation

The command below evaluates the bundled agent without changing its weights. Omit `--checkpoint` to evaluate `checkpoints/ppo.pt`. By default, the CSV and HTML reports go in `reports/`.

```bash
python -m evaluation.evaluate --checkpoint checkpoints/ppo_500.pt --episodes 100 --seed 1001 --output reports/eval_500.html
```

This runs 100 episodes using traffic seeds 1001 through 1100. Each traffic seed also determines an action-sampling seed. The evaluator prints summary statistics and writes `reports/eval_500.html` and `reports/eval_500.csv`.

Read **collision rate** alongside **forward progress**. A slow car can reach the 30-second time limit while covering little ground. The CSV distinguishes total path length (`max_distance_m`) from net forward movement (`forward_m`). Use `end_reward` for the episode's final cumulative reward.

## Checkpoint comparison

The repository includes all three snapshots in [checkpoints/](checkpoints/). Run the following command after installation to compare `ppo_100.pt`, `ppo_250.pt` and `ppo_500.pt` on matching traffic and action seeds. The comparison uses these fixed filenames even if you train a separate `run1` model.

```bash
python -m evaluation.compare_checkpoints --episodes 100 --seed 1001
```

The resulting 300 episodes produce the following files under `reports/comparison/`.

- `comparison.pdf` and `comparison.png` show cumulative reward, distance, forward progress, speed, duration and collision rate.
- `summary.csv` contains one row per checkpoint.
- Each checkpoint has its own episode CSV and interactive HTML report.

To redraw the graphs from existing CSVs, run the first command below. To evaluate a new set of seeds without overwriting earlier results, run the second.

```bash
python -m evaluation.compare_checkpoints --plot-only
python -m evaluation.compare_checkpoints --episodes 100 --seed 2001 --output reports/comparison_2001
```

## How the agent works

| Component | Implementation |
| --- | --- |
| Observation | 100 values covering the agent's speed, lateral position, heading and steering, plus eight features for each of up to 12 nearby vehicles |
| Actions | Nine combinations of accelerate, coast or brake with left, straight or right steering |
| Timing | 60 physics steps and 10 agent decisions per simulated second |
| Network | Shared 256- and 128-unit layers, followed by separate 64-unit actor and critic branches |
| Optimisation | Clipped PPO with generalised advantage estimation, 10 epochs per update and mini-batches of 64 |
| Reward | Forward progress and a speed bonus, with penalties for unsafe gaps, oncoming-lane use, steering into road edges and unnecessary stops |
| Episode end | A collision ends the episode with a −25 reward. Three seconds stopped on a clear road ends it with −5. The time limit is 30 seconds. |

The agent reads simulator state directly. The evaluation metrics describe behaviour in this simulated environment.

## Performance

Training and evaluation run headlessly. They use the same traffic and collision logic as interactive driving and load no vehicle sprites. Existing checkpoints work without conversion or retraining.

### Measure rollout speed

Run both commands on the same machine to compare one simulation with four parallel simulations.

```bash
python -m training.train --benchmark
python -m training.train --benchmark --fast
```

Each command collects 2,048 decisions and prints the total decisions per second across all simulations. Higher is faster. The timer excludes worker startup, PPO updates and checkpoint writes. Neither command changes weights or writes reports.

### What changed

- The simulator checks axis-aligned bounds before running the Separating Axis Theorem on rotated vehicle boxes. It identifies vehicles using the opposing lane once per simulation step.
- The renderer loads sprites on demand and caches scaled images and dashboard labels.
- During driving and evaluation, the agent runs only the shared layers and actor. Training still uses both the actor and critic.
- PPO computes generalised advantage estimates (GAE) across parallel roads in a single backward pass on the CPU, then returns the results to the training device.

### Local benchmark results

| Workload | Before | After |
| --- | ---: | ---: |
| 3,600 physics steps | 724 ms | 436 ms |
| 100 dashboard draws | 187 ms | 127 ms |
| 2,000 policy decisions | 694 ms | 581 ms |
| GAE for 2,048 decisions across four roads, CPU training | 12.8 ms | 1.2 ms |
| GAE for 2,048 decisions across four roads, CUDA training | 75.4 ms | 2.4 ms |

These medians measure individual operations on one Windows machine. Full training time also depends on hardware, worker communication and network updates.

The 100-, 250- and 500-cycle checkpoints produced identical evaluation CSVs before and after optimisation on traffic seeds 1001–1005. The regression suite also checks that simulation defers sprite loading and that parallel GAE respects episode boundaries.

## Code and tests

| Path | Purpose |
| --- | --- |
| [checkpoints/](checkpoints/) | Latest weights (`ppo.pt`) and snapshots at cycles 100, 250 and 500 |
| [main.py](main.py) | Traffic behaviour, collision detection, driving episodes and interactive controls |
| [rendering/road_view.py](rendering/road_view.py) | Road rendering and dashboard |
| [vehicles/](vehicles/) and [assets/](assets/) | Vehicle models and sprites |
| [agents/agent.py](agents/agent.py) | Actor-critic network, rollout buffer, PPO updates and hyperparameters |
| [agents/roads.py](agents/roads.py) | Single and parallel simulation workers |
| [agents/performance.py](agents/performance.py) | CSV and HTML reporting |
| [training/train.py](training/train.py), [evaluation/evaluate.py](evaluation/evaluate.py) and [evaluation/compare_checkpoints.py](evaluation/compare_checkpoints.py) | Training, evaluation and comparison commands |

Run the [vehicle, agent and reporting tests](tests/) from the repository root.

```bash
python -m pytest -q tests
```
