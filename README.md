# C51 (Categorical DQN) with Experience Replay: Atari Breakout

A **C51 (Categorical DQN)** implementation with **Experience Replay** applied to `BreakoutNoFrameskip-v4` from OpenAI Gymnasium. Instead of learning a single scalar Q-value per action (standard DQN), C51 learns a full **probability distribution over possible returns** for each action. This captures the inherent stochasticity of the environment and provides richer learning signals. Combined with a **Replay Buffer** to break temporal correlations and a **Target Network** to stabilize distribution targets.

## Project Overview

The agent learns to play Atari Breakout using a convolutional neural network that predicts return distributions rather than point Q-value estimates. The implementation incorporates three key components:

1. **Categorical Return Distribution** — For each action, the network predicts a probability distribution over 51 fixed "atoms" (support values) spanning a configurable range [V_min, V_max]. The expected Q-value is recovered as Q(s, a) = Σᵢ pᵢ · zᵢ. Learning a full distribution provides richer gradient signals than scalar Q-values, especially early in training.
2. **Experience Replay Buffer** — A memory-efficient buffer that stores individual frames (uint8) and reconstructs stacked states on demand, breaking the correlation between consecutive samples while minimizing memory usage.
3. **Target Network** — A periodically-updated frozen copy of the policy network provides stable distribution targets, solving the moving target problem.

### Why Distributional RL Over Standard DQN?

Standard DQN learns E[Z(s,a)] — the **expected** return. C51 learns the full distribution P(Z(s,a) = z) over possible returns. This matters because:

- **Richer learning signal**: The cross-entropy loss over a 51-atom distribution provides more informative gradients than a single scalar TD error. The network learns not just "how good" an action is, but the full shape of possible outcomes.
- **Multimodal awareness**: Some states have bimodal returns (e.g., risky actions that either succeed spectacularly or fail). Standard DQN averages these into a single value, losing important information. C51 preserves the full picture.
- **Better feature learning**: The distributional objective has been shown to learn better internal representations in the convolutional layers, even when the final Q-values are similar.

### Core Features

- **Modular Architecture:** Separated into distinct files for the environment, agent, network, replay buffer, utilities, and training logic.
- **Epsilon-Greedy Exploration:** Standard linear epsilon decay from 1.0 to 0.01 over configurable steps.
- **Categorical Projection:** The Bellman-updated target distribution is projected back onto the fixed support atoms using the categorical projection algorithm from the C51 paper.
- **Step-Based Training Loop:** Training runs for a fixed number of agent steps (not episodes), matching the original DeepMind approach. All logging and checkpointing are step-based.
- **YAML Configuration:** All hyperparameters, paths, and execution modes are controlled via `config.yaml` — no need to edit code between experiments.
- **GPU/MPS Support:** Automatic device detection for CUDA, Apple Silicon (MPS), or CPU fallback.
- **Persistent Storage:**
  - `.pth` files store the trained model weights.
  - `.npz` files store the full training history (rewards, losses, step count).
- **Resume Training:** Interrupt training at any time (Ctrl+C) and resume from the last checkpoint without losing progress.
- **Visualization:** Automatic generation of reward and loss training curves at each checkpoint, plus a deployment mode with action distribution logging.

---

## Project Structure

```
C51-DQN-ER/
├── config.yaml            # All hyperparameters and settings
├── q_network.py           # CNN Q-Network with distributional output (actions * atoms)
├── replay_buffer.py       # Memory-efficient Experience Replay Buffer
├── dqn_agent.py           # C51 DQN agent (distribution learning + epsilon-greedy)
├── environment.py         # Gym environment setup with Atari preprocessing
├── utils.py               # Config loading, plotting, and deployment visualization
├── training_script.py     # Step-based training loop and main entry point
└── c51_dqn_results/       # Generated outputs (model, history, plots)
```

---

## Key Components

| Component | Purpose |
|---|---|
| **Categorical Distribution** | Network outputs P(Z = zᵢ) for 51 atoms per action; Q-values recovered as expected values Q(s, a) = Σᵢ pᵢ · zᵢ |
| **Support Atoms** | Fixed set of 51 values z = [V_min, ..., V_max] representing possible return values; spacing Δz = (V_max − V_min) / 50 |
| **Categorical Projection** | Bellman update Tz = rₜ + γ · z shifts atoms off the support; probability mass is distributed to the two nearest support atoms proportionally |
| **Cross-Entropy Loss** | L = −Σⱼ target_distⱼ · log(pred_distⱼ); measures divergence between projected target and predicted distributions |
| **Experience Replay Buffer** | Stores individual frames (uint8) and reconstructs stacked states on demand, breaking temporal correlation while minimizing memory usage |
| **Target Network** | A frozen copy of the policy network, updated every 10,000 steps, provides stable distribution targets |
| **Epsilon-Greedy Exploration** | Linear decay from 1.0 to 0.01 over 1M steps for exploration |
| **Dedicated Warmup** | `train()` calls `warmup()` internally to fill the replay buffer with random-action transitions before the training loop begins, avoiding per-step buffer-size checks during learning |
| **Periodic Checkpointing** | Saves model, history, and training plots every 100,000 steps to protect against crashes |

### C51 Distribution Mechanism

```
Standard DQN:    Q(s,a) = scalar value (expected return)
C51 DQN:         P(Z(s,a) = z_i) for each atom z_i in support

Support:  z = [-10.0, -9.6, -9.2, ..., 9.6, 10.0]  (51 atoms, Δz = 0.4)
Output:   For each action, a probability distribution over these 51 atoms

Q-value recovery:  Q(s, a) = Σᵢ pᵢ · zᵢ
```

### Categorical Projection (Bellman Update)

```
1. Apply Bellman: Tzᵢ = rₜ + γ · zᵢ   (shift atoms by reward)
2. Clamp: Tzᵢ = clamp(Tzᵢ, V_min, V_max)  (keep within support)
3. Find neighbors: l = floor((Tz − V_min) / Δz), u = ceil(...)
4. Distribute mass:
     pₗ += p_target · (u − b)    (proportional to distance from upper)
     pᵤ += p_target · (b − l)    (proportional to distance from lower)
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- PyTorch
- Gymnasium with Atari support (`ale-py`)
- NumPy, Matplotlib, PyYAML

### Installation

```bash
pip install torch gymnasium ale-py numpy matplotlib pyyaml
```

### Running the Script

Control the execution mode via `config.yaml`:

```yaml
training:
  mode: "new"      # Train from scratch
  # mode: "resume" # Load saved model and continue training
  # mode: "deploy" # Watch the trained agent play
```

Then run:

```bash
python training_script.py
```

---

## Configuration

All parameters are managed in [`config.yaml`](config.yaml). The config is organized into logical sections:

### Training Loop

| Parameter | Default | Description |
|---|---|---|
| `num_steps` | 2,500,000 | Total agent steps to train for (each step = 4 frames) |
| `target_reward` | 40 | Average reward for early stopping (per-life, not per-game) |
| `print_every` | 10,000 | Steps between console progress logs |
| `checkpoint_every` | 100,000 | Steps between model/plot checkpoints (0 to disable) |
| `plot_window` | 500 | Moving average window for reward curves and early stopping |

### Agent Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `optimizer` | adam | Optimizer type (`adam` or `rmsprop`) |
| `learning_rate` | 0.00025 | Optimizer learning rate |
| `gamma` | 0.99 | Discount factor for future rewards |
| `grad_clip_norm` | 1.0 | Maximum gradient norm for clipping |
| `clip_rewards` | true | Clip rewards to [-1, 1] for stable gradients |

### C51 Distribution Parameters

| Parameter | Default | Description |
|---|---|---|
| `num_atoms` | 51 | Number of atoms in the categorical distribution |
| `v_min` | -10.0 | Minimum value of the support |
| `v_max` | 10.0 | Maximum value of the support |

### Epsilon-Greedy Exploration

| Parameter | Default | Description |
|---|---|---|
| `start` | 1.0 | Initial exploration rate |
| `min` | 0.01 | Minimum exploration rate after decay |
| `decay_steps` | 1,000,000 | Steps over which epsilon decays linearly |

### Experience Replay Buffer

| Parameter | Default | Description |
|---|---|---|
| `capacity` | 1,000,000 | Maximum transitions stored (FIFO eviction) |
| `batch_size` | 32 | Mini-batch size for training |
| `learning_starts` | 50,000 | Warmup transitions before learning begins |

### Target Network

| Parameter | Default | Description |
|---|---|---|
| `update_freq` | 10,000 | Steps between target network weight copies |

### Other

| Parameter | Default | Description |
|---|---|---|
| `seed` | 42 | Random seed for reproducibility |

---

## References

- Bellemare, M. G., Dabney, W., & Munos, R. (2017). *A Distributional Perspective on Reinforcement Learning.* ICML.
- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518(7540), 529-533.
