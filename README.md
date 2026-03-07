# LunarSwarm-RL

Multi-agent reinforcement learning with emergent role specialisation under communication constraints.

Six autonomous drones learn to construct a lunar base blueprint under dynamic hazards — solar radiation events and telegraphed crater collapses — with finite materials and distance-limited communication. Transport and repair roles emerge from the learned policy rather than being assigned.

---

## Research contribution

Standard MARL benchmarks (MAPPO, QMIX) treat communication as either fully open or fully absent. This project imposes a hard bandwidth budget **K** via a binary gate with straight-through estimation, forcing the swarm to learn *which* agents to communicate with, not just *what* to say. Role differentiation is measured via t-SNE of learned message embeddings across training, showing specialisation emerging from a homogeneous, weight-shared policy.

---

## Project structure

```
lunar-swarm/
│
├── lunar_env/          # Environment package (gridworld, hazards, observations, reward)
│   ├── __init__.py      # Public API: LunarEnv, EnvConfig, Action, CellType, DroneStatus
│   ├── env.py           # Core LunarEnv class (reset/step)
│   ├── config.py        # EnvConfig dataclass
│   ├── types.py         # core types (Action, Drone, hazards, etc.)
│   ├── initialisation.py# Init helpers (terrain, drones, blueprint)
│   ├── actions.py       # Movement + interaction logic
│   ├── hazards.py       # Solar/crater hazard logic + disable mechanics
│   ├── observation.py   # Observation building + encoding
│   ├── episode.py       # Episode termination, reward + info dict
│   └── utils.py         # Spatial helpers + validation
├── policy/             # Policy package: actor, critic, comms, config
│   ├── __init__.py     # Public API: PolicyConfig, LunarSwarmPolicy
│   ├── actor.py        # Actor network (shared weights, attention comms)
│   ├── critic.py       # Centralised critic network
│   ├── router.py       # Message routing for comms
│   ├── components.py   # Shared NN components (encoders, attention, etc.)
│   └── config.py       # PolicyConfig dataclass
│
├── ppo/                # PPO training package
│   ├── __init__.py     # Public API: PPOConfig, PPOUpdater, RolloutBuffer, etc.
│   ├── config.py       # PPOConfig dataclass
│   ├── train.py        # PPOTrainer + CLI entrypoint
│   ├── ppo.py          # PPOUpdater (loss, clipping, optimisation)
│   ├── rollout.py      # RolloutBuffer + GAE + minibatching
│   ├── vec_env.py      # VecEnv (synchronous parallel envs)
│   ├── checkpointing.py# CheckpointManager (periodic + best-model)
│   └── logger.py       # MetricLogger (W&B + CSV)
│
├── smoke_test.py       # End-to-end pipeline verification (run before full training)
│
└── requirements.txt    # Python dependencies
```

### Module responsibilities

| File / Module | Responsibility | Lines |
|---|---|---|
| `lunar_env/` | Environment package (grid, agents, hazards, reward, observations) | — |
| `policy/` | Policy package (actor/critic, comms, config) | — |
| `policy/__init__.py` | Public policy API (`PolicyConfig`, `LunarSwarmPolicy`) | ~170 |
| `policy/actor.py` | Actor network, message passing + sampling | ~110 |
| `policy/critic.py` | Centralised critic network | ~100 |
| `policy/router.py` | Message routing based on proximity + gate | ~150 |
| `pp o/` | PPO training package (config, updater, buffer, trainer) | — |
| `ppo/config.py` | `PPOConfig` dataclass | ~100 |
| `ppo/ppo.py` | PPOUpdater (losses, clipping, optimisation) | ~230 |
| `ppo/rollout.py` | RolloutBuffer + GAE + minibatching | ~220 |
| `ppo/train.py` | PPOTrainer + CLI entrypoint | ~360 |
| `ppo/vec_env.py` | VecEnv (synchronous parallel environments) | ~140 |
| `ppo/checkpointing.py` | Checkpoint manager (periodic + best-model) | ~150 |
| `ppo/logger.py` | MetricLogger (W&B + CSV) | ~140 |

---

## Environment

### World
- 20×20 grid
- 6 drone agents, weight-shared policy (CTDE: centralised critic, decentralised actors)
- Central depot: 30 blocks (finite)
- Blueprint: 20-cell ring, bottom-right quadrant

### Hazards
- **Solar events**: rectangular radiation zone, ~20 steps duration, disables drones inside
- **Crater collapses**: telegraphed 1 step before, then permanently impassable

### Mechanics
- Construction: fly to depot → INTERACT to pick up → fly to blueprint cell → INTERACT to deposit
- Rescue: adjacent rescuer performs 3 consecutive INTERACT steps (moving resets counter); rescuer cannot carry materials during rescue

### Rewards

| Event | Signal |
|---|---|
| Blueprint cell built | +1.0 |
| Blueprint cell destroyed | −0.8 |
| Drone rescued | +0.5 |
| Drone permanently lost | −1.0 |
| Blueprint complete | +10.0 |
| All drones disabled | −5.0 |

---

## Architecture

### Policy
- **Obs encoder**: MLP → 128-dim hidden, Tanh activation, orthogonal init
- **Message encoder**: MLP → 32-dim latent, gain=0.01 (neutral prior at init)
- **Bandwidth gate**: hard binary via straight-through estimator (STE), budget K
- **Message aggregation**: scaled dot-product attention over in-range messages
- **Actor head**: MLP → 6 discrete actions, gain=0.01 (near-uniform init)
- **Critic**: centralised, sees concatenated all-agent observations

### Training (PPO)
- N=4 parallel envs, T=256 rollout steps → batch=1024
- 4 PPO epochs per update, minibatch=256
- GAE λ=0.95, γ=0.99
- Linear LR decay 3e-4 → 0 over 5M steps
- Advantage normalisation: zero mean / unit std per minibatch
- Gradient clipping: global L2 norm ≤ 0.5

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the smoke test

Verifies the full pipeline connects before committing to a long training run.

```bash
# Basic — runs 2 updates, exits 0 on success
python smoke_test.py

# Keep output for inspection (checkpoints, CSV, W&B offline cache)
python smoke_test.py --keep

# Verbose logging for debugging shape errors
python smoke_test.py --debug
```

### 3. Train

```bash
# Default config (5M steps, W&B offline)
WANDB_MODE=offline python -m ppo.train

# Quick test run (200k steps)
WANDB_MODE=offline python -m ppo.train --total-timesteps 200000

# Named W&B run (online)
python -m ppo.train --wandb-run-name baseline-k2

# Custom config
python -m ppo.train --n-envs 4 --n-epochs 4 --lr 3e-4 --checkpoint-dir runs/baseline
```

> **Note:** CSV logs are written to `logs/training_XX_XX_XXXX_N.csv` (date + run index) so each run keeps a separate log file and avoids overwriting.

### 4. View training curves

```bash
# If running W&B offline, sync after training
wandb sync wandb/latest-run
```

---

## Results

- Baseline run (5M steps): **mean_episode_reward = 29.73**

## Device support

The training loop defaults to CPU. For MPS acceleration on Apple Silicon:

```bash
python -m ppo.train --device mps
```

For CUDA:

```bash
python -m ppo.train --device cuda
```

---

## Ablation: communication bandwidth K

The central research question is how swarm performance degrades as K decreases. To run the bandwidth ablation sweep:

```bash
# Planned — ablation script not yet implemented
# python ablate_bandwidth.py --k-values 0 1 2 6
```

Results will be logged to separate W&B runs for direct comparison.

---

## Roadmap

- [x] Environment (`lunar_env.py`)
- [x] Policy architecture (`policy/` package)
- [x] PPO training loop (`ppo/` package)
- [x] Smoke test
- [ ] Full training run + convergence verification
- [ ] Bandwidth ablation sweep (K=0, 1, 2, N)
- [ ] Pygame renderer (`renderer.py`)
- [ ] t-SNE of message embeddings (role emergence visualisation)
- [ ] Training curves + analysis notebook
- [ ] README demo GIF

---

## Citation

If you use this codebase, please cite:

```
@misc{lunarswarm2025,
  author = {Angela},
  title  = {LunarSwarm-RL: Emergent Role Specialisation under Communication Constraints},
  year   = {2025},
  url    = {https://github.com/your-username/lunarswarm-rl}
}
```
