"""
VPG (REINFORCE) + LSTM for OBELIX  —  difficulty=3
====================================================

Run:
    python vpg_obelix.py --obelix_py path/to/obelix.py
    python vpg_obelix.py --obelix_py path/to/obelix.py --render
    python vpg_obelix.py --obelix_py path/to/obelix.py --eval best

How VPG works here:
    1. Collect one full episode with the current policy (on-policy)
    2. Compute Monte-Carlo returns:  G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...
    3. Policy gradient loss:
          L = -E[ log π(a_t|s_t) · (G_t - b_t) ]
       where b_t = V(s_t) is the baseline from a value head (reduces variance)
    4. Single gradient step — no clipping, no K epochs.

Why a longer action history for difficulty=3 (moving + blinking box):
    - The box moves randomly and can blink on/off, so the agent loses
      positional context frequently.
    - A longer action history (N_PREV=8) lets the network reconstruct
      its own trajectory over the last 8 steps, giving it enough context
      to decide whether to continue straight, steer, or unwedge even when
      sensor bits are all zero during a blink interval.
    - Final input: 18 obs + 8×5 action-hist = 58 dims.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)  # 5
OBS_DIM = 18

# ── Extended action-history config for difficulty=3 ──────────────────────────
N_PREV = 8  # 8 past actions  (was 4 in PPO template)
HIST_DIM = N_PREV * ACTION_DIM  # 8 × 5 = 40
INPUT_DIM = OBS_DIM + HIST_DIM  # 18 + 40 = 58


# =============================================================================
# ACTION HISTORY ENCODER
# =============================================================================
class ActionHistory:
    """
    Rolling one-hot buffer of the last N_PREV actions.
    Appended to every observation so the network can reconstruct
    its own recent trajectory even when all sensor bits are zero.
    """

    def __init__(self):
        self.buf: deque = deque([0] * N_PREV, maxlen=N_PREV)

    def reset(self):
        self.buf = deque([0] * N_PREV, maxlen=N_PREV)

    def push(self, action_idx: int):
        self.buf.append(action_idx)

    def encode(self) -> np.ndarray:
        vec = np.zeros(HIST_DIM, dtype=np.float32)
        for i, a in enumerate(self.buf):
            vec[i * ACTION_DIM + a] = 1.0
        return vec

    def augment(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs.astype(np.float32), self.encode()])


# =============================================================================
# LSTM ACTOR-CRITIC NETWORK
# =============================================================================
class LSTMPolicy(nn.Module):
    """
    Architecture:
        obs_aug (58) → Linear+Tanh → LSTM → policy head (5 logits)
                                           → value head  (1 scalar)

    The shared LSTM trunk keeps memory across sensor blackouts (blink periods)
    and across the variable delay between detecting the box and attaching to it.
    The value head provides a learned baseline b_t = V(s_t) for VPG to
    subtract from the Monte-Carlo return, dramatically reducing gradient
    variance without introducing bias.
    """

    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size

        self.fc = nn.Linear(INPUT_DIM, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)

        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(hidden_size, 1)

        # Orthogonal init → stable gradient norms
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)

        # Small gain → near-uniform initial policy
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, x, hidden):
        """
        x      : (batch, seq_len, INPUT_DIM)
        hidden : (h, c) each (1, batch, hidden_size)
        returns: logits (batch, seq, 5), values (batch, seq), hidden
        """
        x = torch.tanh(self.fc(x))
        lstm_out, hidden = self.lstm(x, hidden)
        logits = self.policy_head(lstm_out)  # (B, T, 5)
        values = self.value_head(lstm_out).squeeze(-1)  # (B, T)
        return logits, values, hidden

    def init_hidden(self, batch_size: int = 1):
        h = torch.zeros(1, batch_size, self.hidden_size)
        c = torch.zeros(1, batch_size, self.hidden_size)
        return (h, c)


# =============================================================================
# TRAJECTORY STORAGE
# =============================================================================
@dataclass
class Step:
    obs: np.ndarray  # augmented obs (58-dim)
    action: int
    reward: float
    done: bool
    log_prob: float
    value: float


class VPGBuffer:
    """
    Stores one full episode.
    compute_returns() calculates discounted Monte-Carlo returns G_t
    with an optional baseline subtraction (advantage = G_t - V(s_t)).
    """

    def __init__(self):
        self.clear()

    def add(self, step: Step):
        self.states.append(step.obs)
        self.actions.append(step.action)
        self.rewards.append(step.reward)
        self.dones.append(step.done)
        self.log_probs.append(step.log_prob)
        self.values.append(step.value)

    def compute_returns(self, gamma: float, last_value: float):
        """
        Monte-Carlo return (discounted sum of future rewards):

            G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...

        Computed backwards for numerical stability.
        The value baseline b_t = V(s_t) is subtracted to form advantages:

            A_t = G_t - V(s_t)

        This is *not* GAE — it is the simplest variance-reducing baseline
        that keeps VPG unbiased (subtracting a state-dependent baseline
        from the return does not change the expected gradient).
        """
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)

        G = last_value
        returns = []
        for t in reversed(range(len(rewards))):
            G = rewards[t] + gamma * G * (1.0 - dones[t])
            returns.insert(0, G)

        self.returns = np.array(returns, dtype=np.float32)
        self.advantages = self.returns - values  # A_t = G_t - V(s_t)

    def clear(self):
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.returns = np.array([])
        self.advantages = np.array([])


# =============================================================================
# VPG AGENT
# =============================================================================
class VPG:
    """
    Vanilla Policy Gradient (REINFORCE with baseline).

    act()    → sample action from π_θ, record log_prob + V(s)
    update() → single gradient step on policy + value loss

    Policy loss:
        L_π = -mean( log π(a_t|s_t) · A_t )

    Value loss:
        L_V = MSE( V(s_t), G_t )         [trains the baseline]

    Total:
        L = L_π + vf_coef · L_V - ent_coef · H[π]

    Note: VPG does *one* gradient step per episode (no K-epoch replay).
    This is less sample-efficient than PPO but simpler and correct.
    For difficulty=3, longer action history compensates for the blinking/
    moving box by giving the network its own odometry.
    """

    def __init__(self, args):
        self.policy = LSTMPolicy(hidden_size=args.hidden_size)
        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=args.lr,
            eps=1e-5,
        )

        self.gamma = args.gamma
        self.vf_coef = args.value_coef
        self.ent_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm

        self.buffer = VPGBuffer()
        self.action_hist = ActionHistory()
        self.best_reward = -np.inf

    # ── Inference ─────────────────────────────────────────────────────────────
    def act(self, obs_aug: np.ndarray, hidden):
        """
        Single-step action selection (greedy-sampled from softmax).
        Returns (action_idx, log_prob, value, new_hidden).
        """
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            logits, value, hidden = self.policy(obs_t, hidden)
            dist = torch.distributions.Categorical(F.softmax(logits.squeeze(0), dim=-1))
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item(), hidden

    # ── Update ────────────────────────────────────────────────────────────────
    def update(self, last_value: float):
        """
        Single VPG gradient step.

        1. Compute Monte-Carlo returns G_t and advantages A_t = G_t - V(s_t).
        2. Normalise advantages to zero mean / unit std  (reduces step-size
           sensitivity without introducing bias).
        3. Forward pass on the full episode sequence through the LSTM
           (preserves temporal dependencies without truncation).
        4. Compute policy loss, value loss, entropy bonus, backprop once.
        """
        self.buffer.compute_returns(self.gamma, last_value)

        # Normalise advantages
        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Build tensors  ────────────────────────────────────────────────────
        # states: (T, 1, INPUT_DIM)  — treat each step as seq_len=1
        states = torch.FloatTensor(np.stack(self.buffer.states)).unsqueeze(1)
        actions = torch.LongTensor(self.buffer.actions)
        returns = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)

        # Single forward pass over the full episode  ────────────────────────
        hidden = self.policy.init_hidden(batch_size=len(states))
        logits, values, _ = self.policy(states, hidden)
        logits = logits.squeeze(1)  # (T, 5)
        values = values.squeeze(1)  # (T,)

        dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
        log_probs = dist.log_prob(actions)  # (T,)
        entropy = dist.entropy().mean()

        # Policy gradient loss  ─────────────────────────────────────────────
        policy_loss = -(log_probs * advantages).mean()

        # Value (baseline) loss  ────────────────────────────────────────────
        value_loss = F.mse_loss(values, returns)

        # Total loss  ───────────────────────────────────────────────────────
        loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.buffer.clear()
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }

    # ── Checkpoint ────────────────────────────────────────────────────────────
    def save(self, path: str):
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best_reward": self.best_reward,
            },
            path,
        )
        print(f"  [saved] {path}")

    def load(self, path: str):
        ck = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(ck["policy"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_reward = ck.get("best_reward", -np.inf)
        print(f"  [loaded] {path}  (best={self.best_reward:.1f})")


# =============================================================================
# TRAINING LOOP
# =============================================================================
def train(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = VPG(args)
    rewards = []
    best_avg = -np.inf

    print("\n" + "=" * 62)
    print(
        "  VPG (REINFORCE+baseline) + LSTM  |  OBELIX  |  difficulty="
        + str(args.difficulty)
    )
    print("=" * 62)
    print(
        f"  Input dim    : {INPUT_DIM}  (18 obs + {HIST_DIM} action-hist, N_PREV={N_PREV})"
    )
    print(f"  Hidden size  : {args.hidden_size}")
    print(f"  LR           : {args.lr}")
    print(f"  Entropy coef : {args.entropy_coef}")
    print(f"  Value coef   : {args.value_coef}")
    print("=" * 62 + "\n")

    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
        )
        obs = env.reset()
        hidden = agent.policy.init_hidden()
        agent.action_hist.reset()
        obs_aug = agent.action_hist.augment(obs)
        ep_reward = 0.0

        # ── Collect one full episode ───────────────────────────────────────
        for _ in range(args.max_steps):
            action, log_prob, value, hidden = agent.act(obs_aug, hidden)

            next_obs, reward, done = env.step(ACTIONS[action], render=args.render)

            agent.action_hist.push(action)
            next_obs_aug = agent.action_hist.augment(next_obs)

            agent.buffer.add(Step(obs_aug, action, reward, done, log_prob, value))

            obs_aug = next_obs_aug
            ep_reward += reward
            if done:
                break

        # ── Bootstrap last value (0 if terminal) ──────────────────────────
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            _, last_val, _ = agent.policy(obs_t, hidden)
        last_value = 0.0 if done else last_val.item()

        # ── VPG update (single gradient step) ─────────────────────────────
        metrics = agent.update(last_value)
        rewards.append(ep_reward)

        # ── Save best model ────────────────────────────────────────────────
        avg100 = np.mean(rewards[-100:])
        if avg100 > best_avg and len(rewards) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "vpg_best.pth"))

        # ── Logging ────────────────────────────────────────────────────────
        if ep % args.log_every == 0:
            avg10 = np.mean(rewards[-10:])
            print(
                f"Ep {ep:5d} | "
                f"R: {ep_reward:8.2f} | "
                f"Avg10: {avg10:7.2f} | "
                f"Avg100: {avg100:7.2f} | "
                f"π: {metrics['policy_loss']:6.3f} | "
                f"V: {metrics['value_loss']:5.3f} | "
                f"H: {metrics['entropy']:.3f}"
            )

    agent.save(os.path.join(args.save_dir, "vpg_final.pth"))
    print(f"\nBest avg100: {best_avg:.2f}")


# =============================================================================
# EVALUATION
# =============================================================================
def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = VPG(args)
    model_path = os.path.join(args.save_dir, f"vpg_{args.eval}.pth")
    agent.load(model_path)
    agent.policy.eval()

    all_rewards = []
    print(f"\n--- Evaluating {model_path} ---")

    for ep in range(args.eval_episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
        )
        obs = env.reset()
        hidden = agent.policy.init_hidden()
        agent.action_hist.reset()
        obs_aug = agent.action_hist.augment(obs)
        ep_reward = 0.0
        step = 0

        for step in range(args.max_steps):
            action, _, _, hidden = agent.act(obs_aug, hidden)
            next_obs, reward, done = env.step(ACTIONS[action], render=True)

            agent.action_hist.push(action)
            obs_aug = agent.action_hist.augment(next_obs)
            ep_reward += reward
            if done:
                break

        all_rewards.append(ep_reward)
        print(f"  Ep {ep+1}: reward={ep_reward:.1f}  steps={step+1}")

    print(f"\nMean: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="VPG + LSTM for OBELIX difficulty=3")

    # Required
    p.add_argument("--obelix_py", type=str, required=True, help="Path to obelix.py")

    # Mode
    p.add_argument(
        "--eval",
        type=str,
        default=None,
        help="Evaluate: 'best' or 'final'  (skips training)",
    )
    p.add_argument("--eval_episodes", type=int, default=5)

    # Environment
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--arena_size", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--scaling_factor", type=int, default=2)
    p.add_argument("--difficulty", type=int, default=3)
    p.add_argument("--box_speed", type=int, default=2)
    p.add_argument("--render", action="store_true")

    # Network
    p.add_argument("--hidden_size", type=int, default=128)

    # VPG hyperparameters
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--entropy_coef", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    # Logging
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_dir", type=str, default=".")

    args = p.parse_args()

    if args.eval:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
