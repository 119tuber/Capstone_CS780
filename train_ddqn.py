#!/usr/bin/env python3
# ======================================================================
# train_dqnr.py - DQN + LSTM for OBELIX with Reward-Biased Action Selection
# ======================================================================

from __future__ import annotations
import argparse
import math
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as nn_optim
import torch.nn.functional as F
import time

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18


# =========================================================
# LSTM Q NETWORK
# =========================================================
class LSTMQNet(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.fc = nn.Linear(OBS_DIM, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, ACTION_DIM)

    def forward(self, x, hidden):
        x = torch.tanh(self.fc(x))
        out, hidden = self.lstm(x, hidden)
        q = self.head(out)
        return q, hidden

    def init_hidden(self, batch_size=1, device="cpu"):
        return (
            torch.zeros(1, batch_size, self.hidden_size, device=device),
            torch.zeros(1, batch_size, self.hidden_size, device=device),
        )


# =========================================================
# REPLAY BUFFER
# =========================================================
class ReplayBuffer:
    def __init__(self, size=50000):
        self.buffer = deque(maxlen=size)

    def add(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))

    def sample(self, batch_size=64):
        if len(self.buffer) < batch_size:
            return None
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.FloatTensor(np.array(s)),
            torch.LongTensor(a),
            torch.FloatTensor(r),
            torch.FloatTensor(np.array(ns)),
            torch.FloatTensor(d),
        )

    def size(self):
        return len(self.buffer)


# =========================================================
# ACTION REWARD MEMORY
# =========================================================
class ActionRewardMemory:
    def __init__(self, action_dim, memory_size=1000, alpha=0.5):
        self.action_dim = action_dim
        self.memory_size = memory_size
        self.alpha = alpha
        self.reward_memories = [deque(maxlen=memory_size) for _ in range(action_dim)]

    def add_reward(self, action, reward):
        if 0 <= action < self.action_dim:
            self.reward_memories[action].append(reward)

    def get_action_bias(self):
        biases = np.zeros(self.action_dim)
        for action in range(self.action_dim):
            if len(self.reward_memories[action]) > 0:
                avg_reward = np.mean(self.reward_memories[action])
                if avg_reward < 0:
                    biases[action] = self.alpha * avg_reward
        return biases

    def get_stats(self):
        stats = []
        for action in range(self.action_dim):
            if len(self.reward_memories[action]) > 0:
                avg = np.mean(self.reward_memories[action])
                count = len(self.reward_memories[action])
                stats.append(f"{ACTIONS[action]}: avg={avg:.2f}, n={count}")
            else:
                stats.append(f"{ACTIONS[action]}: no data")
        return stats


# =========================================================
# DQN AGENT
# =========================================================
class RewardBiasedDQN:
    def __init__(self, device="cpu"):
        self.device = device
        self.q = LSTMQNet().to(device)
        self.target_q = LSTMQNet().to(device)
        self.target_q.load_state_dict(self.q.state_dict())
        self.optimizer = nn_optim.Adam(self.q.parameters(), lr=3e-4)
        self.buffer = ReplayBuffer()
        self.gamma = 0.99
        self.batch_size = 64
        self.update_frequency = 50
        self.epsilon = 1.0
        self.eps_decay = 0.995
        self.eps_min = 0.05
        self.action_memory = ActionRewardMemory(
            action_dim=ACTION_DIM, memory_size=1000, alpha=0.5
        )
        self.steps = 0

    def select_action(self, obs, hidden):
        if random.random() < self.epsilon:
            action = random.randint(0, ACTION_DIM - 1)
            return action, hidden

        obs_t = torch.FloatTensor(obs).view(1, 1, -1).to(self.device)
        with torch.no_grad():
            q_vals, hidden = self.q(obs_t, hidden)
            q_vals = q_vals.squeeze().cpu().numpy()

        biases = self.action_memory.get_action_bias()
        biased_q = q_vals + biases
        probs = F.softmax(torch.FloatTensor(biased_q), dim=0).numpy()
        action = np.random.choice(ACTION_DIM, p=probs)
        return int(action), hidden

    def update_reward_memory(self, action, reward):
        self.action_memory.add_reward(action, reward)

    def train(self):
        if self.buffer.size() < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return None

        s, a, r, ns, d = batch
        s = s.to(self.device)
        a = a.to(self.device)
        r = r.to(self.device)
        ns = ns.to(self.device)
        d = d.to(self.device)

        s = s.unsqueeze(1)
        ns = ns.unsqueeze(1)

        h0_q = self.q.init_hidden(self.batch_size, self.device)
        h0_target = self.target_q.init_hidden(self.batch_size, self.device)

        q_vals, _ = self.q(s, h0_q)
        q_vals = q_vals.squeeze(1)
        q_val = q_vals.gather(1, a.unsqueeze(1)).squeeze()

        with torch.no_grad():
            next_q, _ = self.target_q(ns, h0_target)
            next_q = next_q.squeeze(1)
            max_next_q = next_q.max(1)[0]
            target = r + self.gamma * max_next_q * (1 - d)

        loss = F.mse_loss(q_val, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 0.5)
        self.optimizer.step()

        self.steps += 1
        return loss.item()

    def update_target(self):
        self.target_q.load_state_dict(self.q.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def get_action_stats(self):
        return self.action_memory.get_stats()


# =========================================================
# TRAINING FUNCTION
# =========================================================
def train(args):
    """Main training loop with proper rendering"""

    print("\n" + "=" * 70)
    print("Loading OBELIX environment...")
    print("=" * 70)

    # Import OBELIX module
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize agent
    agent = RewardBiasedDQN(device=device)

    print("\n" + "=" * 70)
    print("Starting DQN+LSTM Training with Rendering")
    print("=" * 70)
    print(f"Render mode: {args.render}")
    print(f"Episodes: {args.episodes}")
    print(f"Max steps: {args.max_steps}")
    print(f"Arena size: {args.arena_size}")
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

        # Reset environment
        obs = env.reset()
        hidden = agent.q.init_hidden(device=device)

        episode_reward = 0
        episode_length = 0

        # Determine if we should render this episode
        should_render = args.render

        if should_render:
            print(f"\n🎬 Episode {ep} - Rendering enabled - Watch the window!")

        for step in range(args.max_steps):
            # Select action
            action_idx, hidden = agent.select_action(obs, hidden)

            # Execute action with render flag
            next_obs, raw_reward, done = env.step(
                ACTIONS[action_idx], render=should_render
            )

            # Store in replay buffer
            agent.buffer.add(obs, action_idx, raw_reward, next_obs, done)

            # Update action reward memory
            agent.update_reward_memory(action_idx, raw_reward)

            # Train agent
            loss = agent.train()

            # Update for next step
            obs = next_obs
            episode_reward += raw_reward
            episode_length += 1

            if done:
                break

        # Decay epsilon after episode
        agent.decay_epsilon()

        # Update target network periodically
        if ep % agent.update_frequency == 0 and ep > 0:
            agent.update_target()

        # Store metrics
        episode_rewards.append(episode_reward)

        # Print statistics every episode
        avg_reward = (
            np.mean(episode_rewards[-10:]) if episode_rewards else episode_reward
        )

        print(
            f"Ep {ep:4d} | Reward: {episode_reward:8.2f} | "
            f"Avg10: {avg_reward:8.2f} | Steps: {episode_length:4d} | "
            f"Eps: {agent.epsilon:.3f} | Buffer: {agent.buffer.size()}"
        )

        # Optional: Add a small delay for rendering to be visible
        if should_render and ep % 10 == 0:
            print("   💡 Tip: Look for the OBELIX visualization window!")

    print("\n" + "=" * 70)
    print("Training Complete!")
    print(f"Final Avg Reward (last 100): {np.mean(episode_rewards[-100:]):.2f}")
    print(f"Final Epsilon: {agent.epsilon:.3f}")
    print("=" * 70)


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="DQN+LSTM for OBELIX")
    parser.add_argument(
        "--obelix_py", type=str, required=True, help="Path to obelix.py"
    )
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument(
        "--entropy_coef", type=float, default=0.05, help="Entropy coefficient"
    )
    parser.add_argument(
        "--max_steps", type=int, default=1000, help="Max steps per episode"
    )
    parser.add_argument("--arena_size", type=int, default=500, help="Arena size")
    parser.add_argument("--scaling_factor", type=int, default=2, help="Scaling factor")
    parser.add_argument("--difficulty", type=int, default=0, help="Difficulty level")
    parser.add_argument("--render", action="store_true", help="Enable rendering")

    args = parser.parse_args()

    # Print debug info
    print(f"Arguments: {args}")
    print(f"Rendering: {args.render}")

    train(args)


if __name__ == "__main__":
    main()
