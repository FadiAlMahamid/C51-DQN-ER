import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from q_network import QNetwork
from replay_buffer import ReplayBuffer


# ===================================================================
# --- The C51 (Categorical DQN) Agent Class ---
# ===================================================================
class DQNAgent:
    """
    The C51 (Categorical DQN) agent with Experience Replay and a Target Network.

    Instead of learning a single scalar Q-value per action (standard DQN),
    C51 learns a full probability distribution over possible returns for
    each action. This captures the inherent stochasticity of the environment
    and provides richer learning signals than point estimates.

    Key differences from standard DQN:
    1. The network outputs log-probabilities over a fixed set of "atoms"
       (support values) for each action, not scalar Q-values.
    2. Q-values are computed as expected values: Q(s, a) = Σᵢ pᵢ · zᵢ.
    3. The loss is cross-entropy between the projected Bellman target
       distribution and the predicted distribution (not TD error).
    4. The Bellman update shifts and projects the target distribution
       back onto the fixed support atoms.

    Uses epsilon-greedy exploration and periodic hard target network updates.

    Reference: Bellemare, Dabney, Munos (2017). "A Distributional Perspective
    on Reinforcement Learning." ICML.
    """
    def __init__(self, state_shape, action_size, learning_rate, gamma,
                 device, buffer_capacity, batch_size, learning_starts,
                 target_update_freq, optimizer="adam", grad_clip_norm=1.0,
                 clip_rewards=True, epsilon_start=1.0, epsilon_min=0.01,
                 epsilon_decay_steps=1000000, num_atoms=51, v_min=-10.0,
                 v_max=10.0):
        """
        Initializes the C51 DQN Agent.

        Args:
            state_shape (tuple): Shape of the observation (e.g., (4, 84, 84)).
            action_size (int): Number of possible actions.
            learning_rate (float): Optimizer learning rate.
            gamma (float): Discount factor for future rewards.
            device (torch.device): Device to run computations on.
            buffer_capacity (int): Maximum transitions in the replay buffer.
            batch_size (int): Mini-batch size for training.
            learning_starts (int): Warmup transitions before learning begins.
            target_update_freq (int): Steps between target network updates.
            optimizer (str): Optimizer type ("adam" or "rmsprop").
            grad_clip_norm (float): Maximum gradient norm for clipping.
            clip_rewards (bool): Whether to clip rewards to [-1, 1].
            epsilon_start (float): Initial exploration rate.
            epsilon_min (float): Minimum exploration rate after decay.
            epsilon_decay_steps (int): Steps over which epsilon decays linearly.
            num_atoms (int): Number of atoms in the categorical distribution.
            v_min (float): Minimum value of the support.
            v_max (float): Maximum value of the support.
        """
        self.state_shape = state_shape
        self.action_size = action_size
        self.gamma = gamma
        self.device = device
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_update_freq = target_update_freq
        self.grad_clip_norm = grad_clip_norm
        self.clip_rewards = clip_rewards

        # Epsilon-greedy parameters
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay_steps = epsilon_decay_steps

        # Total steps taken across all training episodes
        self.total_steps = 0

        # Counter for tracking when to update the target network
        self.learn_step_counter = 0

        # --- C51 Distribution Parameters ---
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max

        # Δz is the spacing between adjacent atoms in the support.
        # For 51 atoms over [-10, 10]: Δz = 20 / 50 = 0.4
        self.delta_z = (v_max - v_min) / (num_atoms - 1)

        # The support is the fixed set of atom values: z = [v_min, ..., v_max].
        # For 51 atoms over [-10, 10]: z = [-10.0, -9.6, -9.2, ..., 9.6, 10.0].
        # Each atom represents a possible return value; the network predicts
        # the probability that the true return equals each atom.
        self.support = torch.linspace(v_min, v_max, num_atoms).to(self.device)

        # --- Networks ---
        # Initialize the Policy Network (the network we train).
        self.policy_network = QNetwork(state_shape, action_size, num_atoms).to(self.device)

        # Initialize the Target Network (a frozen copy used for stable targets).
        # The target network is NOT trained directly — its weights are periodically
        # copied from the policy network to provide stable distribution targets.
        self.target_network = QNetwork(state_shape, action_size, num_atoms).to(self.device)
        self.target_network.load_state_dict(self.policy_network.state_dict())
        self.target_network.eval()

        # --- Experience Replay Buffer ---
        # Stores individual frames and reconstructs stacked states on demand
        # to avoid storing redundant overlapping frames.
        frame_shape = state_shape[1:]  # (H, W) from (stack_size, H, W)
        stack_size = state_shape[0]
        self.replay_buffer = ReplayBuffer(buffer_capacity, frame_shape=frame_shape, stack_size=stack_size)

        # --- Optimizer ---
        if optimizer == "rmsprop":
            self.optimizer = optim.RMSprop(self.policy_network.parameters(), lr=learning_rate)
        else:
            self.optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)

        # Note: C51 does NOT use a standard loss function (MSE/Huber).
        # Instead, it computes cross-entropy loss between the projected target
        # distribution and the predicted distribution. This is calculated
        # manually in the learn() method.

    def choose_action(self, state, use_epsilon=True):
        """
        Chooses an action using epsilon-greedy over distributional Q-values.

        During exploration (random action), the agent ignores its learned
        distribution. During exploitation, Q-values are computed as expected
        values of the predicted return distribution:
            Q(s, a) = Σᵢ pᵢ · zᵢ for each action a

        The action with the highest expected Q-value is selected.

        Args:
            state (np.ndarray): The current state observation.
            use_epsilon (bool): If True (training mode), apply epsilon-greedy
                exploration and decay epsilon. If False (deployment mode),
                always select the greedy action without exploration.

        Returns:
            int: The selected action index.
        """
        if use_epsilon:
            # Decay epsilon before deciding, so the exploration rate
            # reflects the current step count. Then increment the step counter.
            self.update_epsilon()
            self.total_steps += 1

        # Epsilon-greedy: with probability epsilon pick a random action,
        # otherwise pick the action with the highest predicted Q-value.
        if use_epsilon and np.random.rand() < self.epsilon:
            # EXPLORE: Choose a random action to discover new strategies
            return np.random.randint(self.action_size)
        else:
            # EXPLOIT: Compute Q-values from the return distribution.
            # torch.no_grad() disables gradient tracking since we're only
            # doing inference here, not training — saves memory and compute.
            with torch.no_grad():
                # unsqueeze(0) adds a batch dimension: (4,84,84) -> (1,4,84,84)
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

                # Forward pass returns log-probabilities: shape (1, num_actions, num_atoms)
                log_probs = self.policy_network(state_tensor)

                # Convert to probabilities: exp(log_probs)
                probs = log_probs.exp()

                # Compute expected Q-values: Q(s, a) = Σᵢ pᵢ · zᵢ
                # support shape: (num_atoms,) -> (1, 1, num_atoms) for broadcasting
                # probs shape: (1, num_actions, num_atoms)
                # Result: (1, num_actions) after summing over atoms dimension
                q_values = (probs * self.support.unsqueeze(0).unsqueeze(0)).sum(dim=2)

                # Return the action with the highest expected Q-value
                return q_values.argmax().item()

    def store_transition(self, state, action, reward, next_state, done):
        """
        Stores a transition in the replay buffer.
        Applies reward clipping if enabled.

        Args:
            state (np.ndarray): The current state.
            action (int): The action taken.
            reward (float): The reward received.
            next_state (np.ndarray): The next state.
            done (bool): Whether the episode terminated.
        """
        # Reward clipping normalizes the learning signal so that games with
        # large score differences (e.g., 1 vs 100 points) train at similar scales.
        # All positive rewards become +1, negatives become -1.
        if self.clip_rewards:
            reward = np.clip(reward, -1.0, 1.0)

        self.replay_buffer.push(state, action, reward, next_state, done)

    def project_distribution(self, next_dist, rewards_t, dones_t):
        """
        Projects the Bellman-updated target distribution onto the fixed atom support.

        The Bellman equation updates each atom: Tzⱼ = rₜ + γ · zⱼ
        But these shifted atoms generally don't land exactly on our fixed support
        atoms. This method distributes each shifted atom's probability mass to
        its two nearest neighbors, proportional to their distance.

        Example: if atom z=3.0 gets shifted to Tz=3.7, and the nearest
        support atoms are zₗ=3.6 and zᵤ=4.0 (Δz=0.4), then:
          - z_l gets 75% of the probability (closer)
          - z_u gets 25% of the probability (farther)

        Args:
            next_dist (torch.Tensor): Target distribution for the greedy action,
                shape (batch, num_atoms). Each row sums to 1.0.
            rewards_t (torch.Tensor): Rewards for the batch, shape (batch,).
            dones_t (torch.Tensor): Terminal flags for the batch, shape (batch,).
                1.0 for terminal states, 0.0 otherwise.

        Returns:
            torch.Tensor: The projected target distribution, shape (batch, num_atoms).
        """
        batch_size = next_dist.size(0)

        # Apply Bellman equation to each atom: Tzⱼ = rₜ + γ · zⱼ
        # rewards_t: (batch,) -> (batch, 1), support: (num_atoms,) -> (1, num_atoms)
        t_z = rewards_t.unsqueeze(1) + (1 - dones_t.unsqueeze(1)) * self.gamma * self.support.unsqueeze(0)
        # Clamp to ensure projected atoms stay within the support range [v_min, v_max]
        t_z = t_z.clamp(min=self.v_min, max=self.v_max)

        # Find the fractional index of each projected atom in the support.
        # frac_idx tells us where Tz lands relative to the support atoms.
        # e.g., frac_idx=3.7 means Tz is 70% of the way between atom 3 and atom 4.
        frac_idx = (t_z - self.v_min) / self.delta_z  # (batch, num_atoms)

        # Lower and upper neighboring atom indices
        lower = frac_idx.floor().long()  # (batch, num_atoms)
        upper = frac_idx.ceil().long()   # (batch, num_atoms)

        # Clamp indices to valid range [0, num_atoms - 1]
        lower = lower.clamp(0, self.num_atoms - 1)
        upper = upper.clamp(0, self.num_atoms - 1)

        # Distribute probability mass to lower and upper neighbors.
        #   Lower neighbor weight: (upper - frac_idx) — larger when Tz is closer to lower
        #   Upper neighbor weight: (frac_idx - lower) — larger when Tz is closer to upper
        #
        # We use index_add_ with flattened tensors for efficient vectorized
        # distribution of probability mass across all batch elements at once.
        # offset shifts indices so each batch element writes to its own row
        # in the flattened 1D array.
        offset = torch.linspace(
            0, (batch_size - 1) * self.num_atoms, batch_size
        ).long().unsqueeze(1).expand(batch_size, self.num_atoms).to(self.device)

        # Flatten to 1D for index_add_ operations
        proj_dist = torch.zeros(batch_size * self.num_atoms, device=self.device)

        # Add mass to lower neighbor: p_lower += p_target * (upper - frac_idx)
        proj_dist.index_add_(0, (lower + offset).view(-1),
                             (next_dist * (upper.float() - frac_idx)).view(-1))
        # Add mass to upper neighbor: p_upper += p_target * (frac_idx - lower)
        proj_dist.index_add_(0, (upper + offset).view(-1),
                             (next_dist * (frac_idx - lower.float())).view(-1))

        # Reshape back to (batch, num_atoms)
        return proj_dist.view(batch_size, self.num_atoms)

    def learn(self):
        """
        Performs one gradient descent step using the C51 distributional loss.

        The C51 learning algorithm:
        1. Get the predicted return distribution p(s,a) from the policy network.
        2. Get the target distribution p(s', a*) from the target network,
           where a* is the greedy action (highest expected Q-value).
        3. Project the Bellman-updated target distribution onto the fixed support
           using the categorical projection algorithm.
        4. Minimize the cross-entropy between the projected target and prediction:
           L = −Σⱼ target_distⱼ · log(pred_distⱼ)

        Returns:
            float: The cross-entropy loss value for this gradient step.
        """
        # 1. Sample a random mini-batch from the replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # 2. Convert numpy arrays to PyTorch tensors and move to device
        states_t = torch.tensor(states, dtype=torch.float32).to(self.device)         # (batch, 4, 84, 84)
        actions_t = torch.tensor(actions, dtype=torch.int64).to(self.device)          # (batch,)
        rewards_t = torch.tensor(rewards, dtype=torch.float32).to(self.device)        # (batch,)
        next_states_t = torch.tensor(next_states, dtype=torch.float32).to(self.device)  # (batch, 4, 84, 84)
        dones_t = torch.tensor(dones, dtype=torch.float32).to(self.device)            # (batch,)

        # ---------------------------------------------------------------
        # 3. Get Predicted Log-Probabilities for the taken actions
        # ---------------------------------------------------------------
        # policy_network returns: (batch, num_actions, num_atoms)
        predicted_log_probs_all = self.policy_network(states_t)

        # Select the distribution for the action that was actually taken.
        # actions_t: (batch,) -> (batch, 1, num_atoms) for gather
        actions_expanded = actions_t.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.num_atoms)
        # gather along the action dimension (dim=1), then squeeze: (batch, num_atoms)
        predicted_log_probs = predicted_log_probs_all.gather(1, actions_expanded).squeeze(1)

        # ---------------------------------------------------------------
        # 4. Compute the Projected Target Distribution
        # ---------------------------------------------------------------
        with torch.no_grad():
            # 4a. Get next-state distributions from the target network
            # Shape: (batch, num_actions, num_atoms)
            target_log_probs_all = self.target_network(next_states_t)
            target_probs_all = target_log_probs_all.exp()

            # 4b. Find the greedy action for each next state
            # Q(s', a) = Σᵢ pᵢ · zᵢ across atoms
            # support: (num_atoms,) -> (1, 1, num_atoms) for broadcasting
            next_q_values = (target_probs_all * self.support.unsqueeze(0).unsqueeze(0)).sum(dim=2)
            # next_actions: (batch,) — the action with highest expected Q-value
            next_actions = next_q_values.argmax(dim=1)

            # 4c. Get the distribution of the greedy action
            # next_actions: (batch,) -> (batch, 1, num_atoms)
            next_actions_expanded = next_actions.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.num_atoms)
            # target_dist: (batch, num_atoms) — target distribution to project
            target_dist = target_probs_all.gather(1, next_actions_expanded).squeeze(1)

            # 4d. Project the Bellman-updated distribution onto the fixed support
            projected_target_dist = self.project_distribution(target_dist, rewards_t, dones_t)

        # ---------------------------------------------------------------
        # 5. Compute Cross-Entropy Loss
        # ---------------------------------------------------------------
        # L = −Σⱼ projected_targetⱼ · log(predictedⱼ)
        # This measures how different the predicted distribution is from
        # the target distribution. Minimizing this makes the predicted
        # distribution match the Bellman-projected target distribution.
        # Note: predicted_log_probs already contains log-probabilities from
        # the network, so we don't need to apply log() again.
        loss = -(projected_target_dist * predicted_log_probs).sum(dim=1).mean()

        # ---------------------------------------------------------------
        # 6. Gradient Descent
        # ---------------------------------------------------------------
        self.optimizer.zero_grad()   # Clear gradients from the previous step
        loss.backward()              # Backpropagate the loss to compute gradients
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), self.grad_clip_norm)
        self.optimizer.step()        # Update weights using the computed gradients

        # 7. Periodically update the target network
        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_freq == 0:
            self.update_target_network()

        return loss.item()

    def update_epsilon(self):
        """
        Performs linear decay on the epsilon value based on total steps taken.
        Transitions the agent from exploration (random) to exploitation (greedy).

        Linear interpolation formula:
            ε = ε_start − (steps / decay_steps) · (ε_start − ε_min)

        This linearly decreases epsilon from epsilon_start to epsilon_min
        over epsilon_decay_steps, then holds at epsilon_min indefinitely.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon_start - (self.total_steps * (self.epsilon_start - self.epsilon_min) / self.epsilon_decay_steps)
        )

    def update_target_network(self):
        """
        Hard update: copies policy network weights to the target network.
        Called periodically (every target_update_freq learning steps) to keep
        the target network's distribution estimates stable between updates.
        """
        self.target_network.load_state_dict(self.policy_network.state_dict())

    def save_model(self, filepath):
        """Saves a full training checkpoint to file."""
        torch.save({
            'policy_network': self.policy_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'learn_step_counter': self.learn_step_counter,
        }, filepath)

    def load_model(self, filepath):
        """Loads a training checkpoint from file into agent components."""
        # map_location ensures tensors are loaded onto the correct device (CPU/GPU/MPS).
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        # Support both new checkpoint format (dict with keys) and legacy format
        # (raw state_dict) for backward compatibility with older saved models.
        if isinstance(checkpoint, dict) and 'policy_network' in checkpoint:
            self.policy_network.load_state_dict(checkpoint['policy_network'])
            self.target_network.load_state_dict(checkpoint['target_network'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.learn_step_counter = checkpoint['learn_step_counter']
        else:
            # Legacy format: checkpoint is just the policy network state_dict
            self.policy_network.load_state_dict(checkpoint)
            self.target_network.load_state_dict(self.policy_network.state_dict())

        self.target_network.eval()
        self.policy_network.train()
