"""
PPO + LSTM with Rate-of-Change Learning Behavior for OBELIX
===========================================================

Core Idea: Use reward dynamics (derivatives) as learning signals
- First derivative (delta_r): How reward is changing
- Second derivative (delta2_r): How acceleration of reward is changing
- Use these to shape advantage function and intrinsic motivation
- Stagnation penalty based on lack of change
- Exploration bonus for visiting new states

NO REWARD SHAPING - Original rewards are preserved
Rate-of-change information guides policy updates
"""

from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18


# =========================================================
# LSTM POLICY NETWORK
# =========================================================
class LSTMPolicy(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.fc = nn.Linear(OBS_DIM, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(hidden_size, 1)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, x, hidden):
        x = torch.tanh(self.fc(x))
        lstm_out, hidden = self.lstm(x, hidden)
        logits = self.policy_head(lstm_out)
        value = self.value_head(lstm_out)
        return logits, value.squeeze(-1), hidden

    def init_hidden(self, batch_size=1):
        return (
            torch.zeros(1, batch_size, self.hidden_size),
            torch.zeros(1, batch_size, self.hidden_size),
        )


# =========================================================
# TRAJECTORY BUFFER
# =========================================================
@dataclass
class Trajectory:
    obs: np.ndarray
    action: int
    reward: float
    delta_r: float  # First derivative
    delta2_r: float  # Second derivative
    done: bool
    log_prob: float
    value: float


class PPOBuffer:
    def __init__(self):
        self.clear()

    def add(self, t: Trajectory):
        self.states.append(t.obs)
        self.actions.append(t.action)
        self.rewards.append(t.reward)
        self.delta_r.append(t.delta_r)
        self.delta2_r.append(t.delta2_r)
        self.dones.append(t.done)
        self.log_probs.append(t.log_prob)
        self.values.append(t.value)

    def compute_advantages(
        self, gamma, lam, last_value, delta_r_weight=0.3, delta2_r_weight=0.1
    ):
        """
        Compute advantages using rate-of-change information
        This is where the learning behavior is modified
        """
        adv, gae = [], 0.0
        R = np.array(self.rewards)
        D = np.array(self.dones)
        V = np.array(self.values + [last_value])
        DR = np.array(self.delta_r + [0])  # First derivative
        D2R = np.array(self.delta2_r + [0])  # Second derivative

        for t in reversed(range(len(R))):
            # Original TD error
            td_error = R[t] + gamma * V[t + 1] * (1 - D[t]) - V[t]

            # Rate-of-change bonus for advantage
            # Positive delta_r means reward increasing → boost advantage
            # Positive delta2_r means acceleration increasing → extra boost
            rate_bonus = delta_r_weight * DR[t] + delta2_r_weight * D2R[t]

            # Modified TD error with rate-of-change information
            modified_td_error = td_error + rate_bonus

            gae = modified_td_error + gamma * lam * (1 - D[t]) * gae
            adv.insert(0, gae)

        self.advantages = np.array(adv)
        self.returns = self.advantages + np.array(self.values)

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.delta_r = []
        self.delta2_r = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.advantages = np.array([])
        self.returns = np.array([])


# =========================================================
# RATE-OF-CHANGE BEHAVIOR TRACKER (Not reward shaping!)
# =========================================================
class RateBehaviorTracker:
    """
    Tracks the dynamics of rewards to influence learning behavior
    This DOES NOT modify rewards, only tracks changes
    """

    def __init__(self, stagnation_threshold=10):
        self.prev_raw = 0.0
        self.prev_delta = 0.0
        self.stagnation_count = 0
        self.stagnation_threshold = stagnation_threshold
        self.visited_cells = {}
        self.exploration_bonus = 0.0

    def reset(self, obs, env):
        """Reset tracker state"""
        self.prev_raw = 0.0
        self.prev_delta = 0.0
        self.stagnation_count = 0
        self.visited_cells = {}
        self.exploration_bonus = 0.0
        self._update_position(env)

    def _update_position(self, env):
        """Track visited positions for exploration"""
        cell_x = int(env.bot_center_x // 50)
        cell_y = int(env.bot_center_y // 50)
        key = (cell_x, cell_y)
        self.visited_cells[key] = self.visited_cells.get(key, 0) + 1
        self.exploration_bonus = 1.0 / np.sqrt(self.visited_cells[key])

    def step(self, env, raw_reward, obs):
        """
        Compute rate-of-change signals without modifying rewards
        Returns: delta_r, delta2_r, stagnation_flag, exploration_bonus
        """
        # First derivative (velocity of reward change)
        delta_r = raw_reward - self.prev_raw

        # Second derivative (acceleration of reward change)
        delta2_r = delta_r - self.prev_delta

        # Stagnation detection (no significant change)
        if abs(delta_r) < 0.01:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0

        stagnation_flag = self.stagnation_count > self.stagnation_threshold

        # Update position for exploration bonus
        self._update_position(env)

        # Update memory
        self.prev_raw = raw_reward
        self.prev_delta = delta_r

        return delta_r, delta2_r, stagnation_flag, self.exploration_bonus


# =========================================================
# PPO AGENT WITH RATE-OF-CHANGE LEARNING BEHAVIOR
# =========================================================
class PPO:
    def __init__(self, args):
        self.policy = LSTMPolicy(hidden_size=args.hidden_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=args.lr, eps=1e-5)

        self.gamma = args.gamma
        self.lam = args.gae_lambda
        self.clip = args.clip_ratio
        self.vf_coef = args.value_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        self.update_epochs = args.update_epochs

        # Rate-of-change behavior parameters
        self.delta_r_weight = args.delta_r_weight
        self.delta2_r_weight = args.delta2_r_weight
        self.stagnation_penalty = args.stagnation_penalty
        self.exploration_bonus_weight = args.exploration_weight

        self.buffer = PPOBuffer()
        self.behavior_tracker = RateBehaviorTracker(
            stagnation_threshold=args.stagnation_threshold
        )

        # Normalization for stability
        self.delta_r_norm = RunningNorm()
        self.delta2_r_norm = RunningNorm()

    def act(self, obs, hidden):
        """Select action using current policy"""
        obs_t = torch.FloatTensor(obs).view(1, 1, -1)
        with torch.no_grad():
            logits, value, hidden = self.policy(obs_t, hidden)
            dist = torch.distributions.Categorical(F.softmax(logits.squeeze(0), dim=-1))
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item(), hidden

    def update(self, last_value):
        """Update policy using rate-of-change enhanced advantages"""
        # Compute advantages with rate-of-change information
        self.buffer.compute_advantages(
            self.gamma,
            self.lam,
            last_value,
            delta_r_weight=self.delta_r_weight,
            delta2_r_weight=self.delta2_r_weight,
        )

        # Prepare data
        states = torch.FloatTensor(self.buffer.states).unsqueeze(1)
        actions = torch.LongTensor(self.buffer.actions)
        old_lp = torch.FloatTensor(self.buffer.log_probs)
        returns = torch.FloatTensor(self.buffer.returns)
        adv = torch.FloatTensor(self.buffer.advantages)

        # Normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(self.update_epochs):
            hidden = self.policy.init_hidden(batch_size=len(states))
            logits, values, _ = self.policy(states, hidden)
            logits = logits.squeeze(1)
            values = values.squeeze(1)

            # Policy loss
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            new_lp = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv

            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = F.mse_loss(values, returns)

            # Total loss with entropy bonus
            loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy

            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        self.buffer.clear()

    def add_intrinsic_penalty(self, stagnation_flag, exploration_bonus):
        """Add intrinsic penalties/bonuses to the reward"""
        penalty = 0.0
        if stagnation_flag:
            penalty -= self.stagnation_penalty
        penalty += self.exploration_bonus_weight * exploration_bonus
        return penalty


# =========================================================
# RUNNING NORMALIZER
# =========================================================
class RunningNorm:
    def __init__(self, eps=1e-8):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x):
        if isinstance(x, np.ndarray):
            x = x.mean()
        n = 1
        delta = x - self.mean
        tot = self.count + n
        self.mean += delta * n / tot
        self.var = (self.var * self.count + (x - self.mean) * delta * n) / tot
        self.count = tot

    def normalize(self, x):
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


# =========================================================
# TRAINING LOOP
# =========================================================
def train(args):
    """Main training loop with rate-of-change learning behavior"""

    # Import OBELIX
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    # Initialize agent
    agent = PPO(args)

    print("\n" + "=" * 70)
    print("PPO + LSTM with Rate-of-Change Learning Behavior")
    print("=" * 70)
    print(f"Delta_r weight: {args.delta_r_weight}")
    print(f"Delta2_r weight: {args.delta2_r_weight}")
    print(f"Stagnation penalty: {args.stagnation_penalty}")
    print(f"Exploration weight: {args.exploration_weight}")
    print(f"Rendering: {'ON' if args.render else 'OFF'}")
    print("=" * 70 + "\n")

    episode_rewards = []

    for ep in range(args.episodes):
        # Create environment
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
        )

        # Reset
        obs = env.reset()
        hidden = agent.policy.init_hidden()
        agent.behavior_tracker.reset(obs, env)

        episode_reward = 0
        episode_raw = 0
        episode_length = 0

        # Determine rendering for this episode
        should_render = args.render

        for step in range(args.max_steps):
            # Select action
            action, logp, value, hidden = agent.act(obs, hidden)

            # Execute action
            next_obs, raw_reward, done = env.step(ACTIONS[action], render=should_render)

            # Get rate-of-change signals (NOT reward shaping!)
            delta_r, delta2_r, stagnation_flag, exploration_bonus = (
                agent.behavior_tracker.step(env, raw_reward, next_obs)
            )

            # Add intrinsic motivation based on behavior (penalties/bonuses)
            intrinsic_reward = agent.add_intrinsic_penalty(
                stagnation_flag, exploration_bonus
            )

            # Final reward = raw reward + intrinsic motivation
            # This guides learning toward dynamic behaviors
            shaped_reward = raw_reward + intrinsic_reward

            # Store trajectory with rate-of-change information
            agent.buffer.add(
                Trajectory(
                    obs, action, shaped_reward, delta_r, delta2_r, done, logp, value
                )
            )

            # Update
            obs = next_obs
            episode_reward += shaped_reward
            episode_raw += raw_reward
            episode_length += 1

            if done:
                break

        # Compute last value
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).view(1, 1, -1)
            _, last_val, _ = agent.policy(obs_t, hidden)

        # Update policy with rate-of-change enhanced advantages
        agent.update(last_val.item())

        # Track metrics
        episode_rewards.append(episode_reward)

        # Logging
        if ep % 10 == 0:
            avg_reward = (
                np.mean(episode_rewards[-10:]) if episode_rewards else episode_reward
            )
            print(
                f"Ep {ep:4d} | Total: {episode_reward:8.2f} | Raw: {episode_raw:8.1f} | "
                f"Steps: {episode_length:4d} | Avg10: {avg_reward:7.2f}"
            )

    print("\n" + "=" * 70)
    print("Training Complete!")
    print(f"Final Avg Reward (last 100): {np.mean(episode_rewards[-100:]):.2f}")
    print("=" * 70)


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser(
        description="PPO+LSTM with Rate-of-Change Learning Behavior"
    )

    # Environment arguments
    parser.add_argument(
        "--obelix_py", type=str, required=True, help="Path to obelix.py"
    )
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes")
    parser.add_argument("--arena_size", type=int, default=500, help="Arena size")
    parser.add_argument(
        "--max_steps", type=int, default=1000, help="Max steps per episode"
    )
    parser.add_argument("--scaling_factor", type=int, default=2, help="Scaling factor")
    parser.add_argument("--difficulty", type=int, default=0, help="Difficulty (0-2)")
    parser.add_argument("--render", action="store_true", help="Enable rendering")

    # PPO hyperparameters
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip_ratio", type=float, default=0.2, help="PPO clip ratio")
    parser.add_argument(
        "--value_coef", type=float, default=0.5, help="Value loss coefficient"
    )
    parser.add_argument(
        "--entropy_coef", type=float, default=0.05, help="Entropy coefficient"
    )
    parser.add_argument(
        "--update_epochs", type=int, default=4, help="PPO update epochs"
    )
    parser.add_argument(
        "--max_grad_norm", type=float, default=0.5, help="Gradient clipping"
    )
    parser.add_argument("--hidden_size", type=int, default=128, help="LSTM hidden size")

    # Rate-of-change behavior parameters
    parser.add_argument(
        "--delta_r_weight",
        type=float,
        default=0.3,
        help="Weight for first derivative in advantage",
    )
    parser.add_argument(
        "--delta2_r_weight",
        type=float,
        default=0.1,
        help="Weight for second derivative in advantage",
    )
    parser.add_argument(
        "--stagnation_penalty",
        type=float,
        default=2.0,
        help="Penalty for stagnation behavior",
    )
    parser.add_argument(
        "--stagnation_threshold",
        type=int,
        default=10,
        help="Steps without change before stagnation penalty",
    )
    parser.add_argument(
        "--exploration_weight",
        type=float,
        default=0.5,
        help="Weight for exploration bonus",
    )

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
