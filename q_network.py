import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# --- C51 (Categorical DQN) Q-Network ---
# ===================================================================
class QNetwork(nn.Module):
    """
    Convolutional Neural Network (CNN) for distributional Q-value approximation.

    Unlike standard DQN which outputs a single scalar Q-value per action,
    C51 outputs a probability distribution over possible returns for each
    action. The distribution is represented as a categorical distribution
    over a fixed set of "atoms" (support values).

    Output shape: (batch, num_actions, num_atoms) — log-probabilities.

    For each action, the network predicts P(Z(s,a) = z_i) for each atom z_i.
    The expected Q-value can be recovered as: Q(s, a) = Σᵢ pᵢ · zᵢ.

    Based on the DeepMind 2015 Nature CNN architecture for the convolutional
    feature extractor, with the final fully connected layer modified to output
    (num_actions * num_atoms) logits instead of num_actions Q-values.
    """
    def __init__(self, input_shape, num_actions, num_atoms=51):
        """
        Initializes the network layers.

        Args:
            input_shape (tuple): The shape of the input state (e.g., (4, 84, 84)).
            num_actions (int): The number of possible actions.
            num_atoms (int): The number of atoms in the categorical distribution.
                More atoms = finer resolution of the return distribution.
                Default is 51 (the "C51" in the name).
        """
        super(QNetwork, self).__init__()

        self.num_actions = num_actions
        self.num_atoms = num_atoms

        # Assumes input is (Channels, Height, Width)
        # For Atari, input_shape is (4, 84, 84) -> (FrameStack, H, W)
        in_channels = input_shape[0]

        # Convolutional layers as described in the DeepMind 2015 Nature paper.
        # These layers are identical to standard DQN — the distributional
        # modification only affects the output layer.
        #   Input:  (4, 84, 84)  -- 4 stacked grayscale frames
        #   conv1:  (32, 20, 20) -- large 8x8 filters with stride 4 capture coarse features
        #   conv2:  (64, 9, 9)   -- 4x4 filters with stride 2 capture mid-level patterns
        #   conv3:  (64, 7, 7)   -- 3x3 filters with stride 1 capture fine-grained details
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Calculate the size of the flattened feature map after conv layers.
        # A dummy forward pass determines the output size dynamically.
        # For (4, 84, 84) input: conv_out_size = 64 * 7 * 7 = 3136.
        dummy_input = torch.zeros(1, *input_shape)
        conv_out_size = self._get_conv_out(dummy_input)

        # Fully connected layers.
        # fc1 maps the flattened conv features (3136) to a 512-unit hidden layer.
        # fc2 maps the hidden layer to (num_actions * num_atoms) logits.
        #
        # For Breakout with 4 actions and 51 atoms: fc2 outputs 4 * 51 = 204 values.
        # These are reshaped to (batch, 4, 51) and passed through log_softmax
        # to get log-probabilities for each action's return distribution.
        self.fc1 = nn.Linear(conv_out_size, 512)
        self.fc2 = nn.Linear(512, num_actions * num_atoms)

    def _get_conv_out(self, x):
        """Helper function to calculate the output size of the conv layers."""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        # Flatten the tensor, except for the batch dimension, to get the total size
        return int(np.prod(x.size()[1:]))

    def forward(self, x):
        """
        Forward pass returning log-probabilities of the return distribution.

        Returns log-probabilities (not raw probabilities) because:
        1. Numerically more stable for cross-entropy loss computation
        2. Avoids underflow issues with very small probabilities
        3. PyTorch's log_softmax is a single fused operation (more efficient)

        Args:
            x (torch.Tensor): The input batch of states.

        Returns:
            torch.Tensor: Log-probabilities of shape (batch, num_actions, num_atoms).
                For each state and action, this is a log-probability distribution
                over the num_atoms possible return values.
        """
        # Normalize pixel values from [0, 255] to [0.0, 1.0] for stable training
        x = x / 255.0

        # Pass through convolutional layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten the output from the conv layers into a 1D vector
        x = x.view(x.size(0), -1)

        # Pass through the fully connected layers
        x = F.relu(self.fc1(x))

        # Get raw logits and reshape to (batch, num_actions, num_atoms)
        logits = self.fc2(x)
        logits = logits.view(-1, self.num_actions, self.num_atoms)

        # Apply log_softmax across the atoms dimension (dim=2).
        # This converts raw logits into log-probabilities, ensuring that
        # for each action, the probabilities across all atoms sum to 1.
        # exp(log_softmax) = softmax, but log_softmax is numerically stable.
        return F.log_softmax(logits, dim=2)
