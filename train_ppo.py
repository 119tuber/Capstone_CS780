"""
PPO + LSTM for OBELIX  (local VSCode version)
==============================================

Run:
    python ppo_obelix.py --obelix_py path/to/obelix.py
    python ppo_obelix.py --obelix_py path/to/obelix.py --render          # render training
    python ppo_obelix.py --obelix_py path/to/obelix.py --eval best       # evaluate saved model

How PPO works here:
    1. Collect one full episode with the current policy (on-policy)
    2. Compute GAE advantages: A_t = δ_t + γλ·δ_{t+1} + ...
       where δ_t = r_t + γV(s_{t+1}) - V(s_t)  [TD error]
    3. For K epochs, compute clipped surrogate loss:
       L_CLIP = E[ min(r·A, clip(r, 1-ε, 1+ε)·A) ]
       where r = π_new(a|s) / π_old(a|s)
    4. The clip prevents policy from moving too far in one update
       → much more stable than VPG which has no such guardrail

Why PPO > VPG for difficulty=2 (blinking box):
    - VPG uses data once → wasteful when useful episodes are rare
    - PPO reuses each episode K=4 times → 4× more gradient steps per episode
    - Clipped ratio stops entropy collapse during blinking periods
    - LSTM hidden state carries memory across the sensor blackouts

Action history (last 4 actions, one-hot):
    - Obs is 18 bits; when box blinks all box sensors → 0
    - Agent can't tell "box was in front" from "box was behind" from obs alone
    - Appending recent actions breaks this aliasing
    - Final input: 18 + 4*5 = 38 dims
"""

from __future__ import annotations

import argparse
import math
import os
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18

# ── Action-history config ────────────────────────────────────────────────────
N_PREV = 4  # how many past actions to encode
HIST_DIM = N_PREV * ACTION_DIM  # 4 × 5 = 20
INPUT_DIM = OBS_DIM + HIST_DIM  # 18 + 20 = 38


# =============================================================================
# ACTION HISTORY ENCODER
# =============================================================================
class ActionHistory:
    """
    Rolling one-hot buffer of the last N_PREV actions.
    Appended to every observation so the network remembers recent movement.
    """

    def __init__(self):
        self.buf = deque([0] * N_PREV, maxlen=N_PREV)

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
        obs_aug (38) → Linear+Tanh → LSTM → policy head (5 logits)
                                           → value head  (1 scalar)

    Shared LSTM trunk keeps parameter count low and forces the policy
    and value to share a common representation — works well for PPO.
    """

    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size

        # Input projection: 38 → 128
        self.fc = nn.Linear(INPUT_DIM, hidden_size)

        # Temporal memory
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)

        # Output heads
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(hidden_size, 1)

        # Orthogonal init → stable gradient norms from the start
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)

        # Small init on policy head → near-uniform initial distribution
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        # Standard init on value head
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, x, hidden):
        """
        x      : (batch, seq_len, INPUT_DIM)
        hidden : (h, c) each shape (1, batch, hidden_size)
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
class Trajectory:
    obs: np.ndarray  # augmented obs (38-dim)
    action: int
    reward: float  # raw reward — never modified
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
        self.dones.append(t.done)
        self.log_probs.append(t.log_prob)
        self.values.append(t.value)

    def compute_advantages(self, gamma: float, lam: float, last_value: float):
        """
        Generalised Advantage Estimation (GAE):

            δ_t  = r_t + γ·V(s_{t+1})·(1-done) − V(s_t)     [TD error]
            A_t  = δ_t + γλ·δ_{t+1} + (γλ)²·δ_{t+2} + ...

        Computed backwards for efficiency (same trick as Monte-Carlo returns).
        λ=0 → pure TD (low variance, high bias)
        λ=1 → Monte-Carlo (high variance, zero bias)
        λ=0.95 is the sweet spot used here.
        """
        rewards = np.array(self.rewards)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values + [last_value])

        adv, gae = [], 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            adv.insert(0, gae)

        self.advantages = np.array(adv, dtype=np.float32)
        self.returns = self.advantages + np.array(self.values, dtype=np.float32)

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.advantages = np.array([])
        self.returns = np.array([])


# =============================================================================
# PPO AGENT
# =============================================================================
class PPO:
    """
    Full PPO loop:
        act()    → sample action from π_θ, record log_prob + V(s)
        update() → K epochs of clipped surrogate loss + value loss + entropy

    Clipped surrogate objective:
        r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
        L_CLIP  = E[ min( r·A,  clip(r, 1−ε, 1+ε)·A ) ]

        When A>0 (action was good): ratio is clipped at 1+ε → can't be too greedy
        When A<0 (action was bad):  ratio is clipped at 1−ε → can't flee too fast
        This "trust region" makes PPO far more stable than VPG's unconstrained update.
    """

    def __init__(self, args):
        self.policy = LSTMPolicy(hidden_size=args.hidden_size)
        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=args.lr,
            eps=1e-5,
        )

        self.gamma = args.gamma
        self.lam = args.gae_lambda
        self.clip = args.clip_ratio
        self.vf_coef = args.value_coef
        self.ent_coef = args.entropy_coef
        self.update_epochs = args.update_epochs
        self.max_grad_norm = args.max_grad_norm

        self.buffer = PPOBuffer()
        self.action_hist = ActionHistory()
        self.best_reward = -np.inf

    # ── Inference ─────────────────────────────────────────────────────────────
    def act(self, obs_aug: np.ndarray, hidden):
        """
        Single-step action selection.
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
        PPO update over K epochs.

        Step 1: compute GAE advantages
        Step 2: normalise advantages  (reduces variance across episodes)
        Step 3: for each epoch:
                  - forward pass on full episode sequence
                  - compute ratio r = exp(log_new − log_old)
                  - compute clipped surrogate + value + entropy loss
                  - backprop with gradient clipping
        """
        self.buffer.compute_advantages(self.gamma, self.lam, last_value)

        # Normalise advantages
        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Tensors  ─────────────────────────────────────────────────────────────
        # states shape: (T, 1, INPUT_DIM)  — seq_len=1, processed as a batch of steps
        states = torch.FloatTensor(np.stack(self.buffer.states)).unsqueeze(1)
        actions = torch.LongTensor(self.buffer.actions)
        old_lp = torch.FloatTensor(self.buffer.log_probs)
        returns = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)

        # K update epochs  ─────────────────────────────────────────────────────
        for _ in range(self.update_epochs):
            # Re-initialise hidden for each epoch (full episode forward pass)
            hidden = self.policy.init_hidden(batch_size=len(states))
            logits, values, _ = self.policy(states, hidden)
            logits = logits.squeeze(1)  # (T, 5)
            values = values.squeeze(1)  # (T,)  — remove seq dim

            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            new_lp = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # Clipped surrogate loss  ──────────────────────────────────────────
            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss  ──────────────────────────────────────────────────────
            value_loss = F.mse_loss(values, returns)

            # Total loss  ──────────────────────────────────────────────────────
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

    agent = PPO(args)
    rewards = []
    best_avg = -np.inf

    print("\n" + "=" * 60)
    print("  PPO + LSTM  |  OBELIX  |  difficulty=" + str(args.difficulty))
    print("=" * 60)
    print(f"  Input dim   : {INPUT_DIM}  (18 obs + {HIST_DIM} action-hist)")
    print(f"  Hidden size : {args.hidden_size}")
    print(f"  Clip ratio  : {args.clip_ratio}")
    print(f"  Entropy coef: {args.entropy_coef}")
    print(f"  Update epochs: {args.update_epochs}")
    print("=" * 60 + "\n")

    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
        )
        obs = env.reset()
        hidden = agent.policy.init_hidden()
        agent.action_hist.reset()
        obs_aug = agent.action_hist.augment(obs)
        ep_reward = 0.0

        # ── Collect trajectory ─────────────────────────────────────────────
        for _ in range(args.max_steps):
            action, log_prob, value, hidden = agent.act(obs_aug, hidden)

            next_obs, reward, done = env.step(ACTIONS[action], render=args.render)

            # Push action before building next augmented obs
            agent.action_hist.push(action)
            next_obs_aug = agent.action_hist.augment(next_obs)

            agent.buffer.add(Trajectory(obs_aug, action, reward, done, log_prob, value))

            obs_aug = next_obs_aug
            ep_reward += reward
            if done:
                break

        # ── Bootstrap last value ───────────────────────────────────────────
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            _, last_val, _ = agent.policy(obs_t, hidden)

        # ── PPO update ─────────────────────────────────────────────────────
        metrics = agent.update(last_val.item())
        rewards.append(ep_reward)

        # ── Save best ──────────────────────────────────────────────────────
        avg100 = np.mean(rewards[-100:])
        if avg100 > best_avg and len(rewards) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "ppo_best.pth"))

        # ── Log ────────────────────────────────────────────────────────────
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

    agent.save(os.path.join(args.save_dir, "ppo_final.pth"))
    print(f"\nBest avg100: {best_avg:.2f}")


# =============================================================================
# EVALUATION  (render=True to watch the agent)
# =============================================================================
def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = PPO(args)
    model_path = os.path.join(args.save_dir, f"ppo_{args.eval}.pth")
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
        )
        obs = env.reset()
        hidden = agent.policy.init_hidden()
        agent.action_hist.reset()
        obs_aug = agent.action_hist.augment(obs)
        ep_reward = 0.0

        for step in range(args.max_steps):
            action, _, _, hidden = agent.act(obs_aug, hidden)

            # render=True shows the OpenCV window step by step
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
    p = argparse.ArgumentParser(description="PPO + LSTM for OBELIX")

    # Required
    p.add_argument("--obelix_py", type=str, required=True, help="Path to obelix.py")

    # Mode
    p.add_argument(
        "--eval",
        type=str,
        default=None,
        help="Evaluate saved model: 'best' or 'final'  (skips training)",
    )
    p.add_argument("--eval_episodes", type=int, default=5)

    # Environment
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--arena_size", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--scaling_factor", type=int, default=2)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--render", action="store_true")

    # Network
    p.add_argument("--hidden_size", type=int, default=128)

    # PPO hyperparameters
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_ratio", type=float, default=0.2)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--entropy_coef", type=float, default=0.05)
    p.add_argument("--update_epochs", type=int, default=4)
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
