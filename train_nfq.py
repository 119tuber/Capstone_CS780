"""
NFQ (Neural Fitted Q-Iteration) for OBELIX difficulty=3
========================================================

Key differences from PPO:
- Batch offline Bellman regression (no online TD updates)
- Full replay buffer reused every epoch (Riedmiller 2005)
- LSTM Q-network: Q(s,a) for each action separately
- Target network frozen for stability (DQN-style improvement)
- Hint-to-goal: inject terminal transitions to anchor Q-values
- Same ActionHistory, RunningStats, RewardShaper as PPO
"""

from __future__ import annotations
from train_ppo_advanced import RunningStats, ActionHistory, RewardShaper


import argparse
import math
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ── Reuse from PPO ────────────────────────────────────────────────────────────
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)  # 5
OBS_DIM = 18
N_PREV = 12
HIST_DIM = N_PREV * ACTION_DIM  # 60
INPUT_DIM = OBS_DIM + HIST_DIM  # 78


# ── Reuse your existing classes ───────────────────────────────────────────────
# RunningStats, ActionHistory, RewardShaper  (copy from ppo_advanced.py)
# or import them:
#   from ppo_advanced import RunningStats, ActionHistory, RewardShaper


# =============================================================================
# REPLAY BUFFER  (stores full episode transitions)
# =============================================================================
@dataclass
class Transition:
    obs: np.ndarray  # (INPUT_DIM,) augmented
    action: int
    reward: float  # shaped reward
    next_obs: np.ndarray  # (INPUT_DIM,)
    done: bool


class ReplayBuffer:
    """
    NFQ uses ALL stored transitions every update cycle (full batch).
    We keep a max-size deque so memory is bounded.
    """

    def __init__(self, maxlen: int = 100_000):
        self.buf: deque = deque(maxlen=maxlen)

    def push(self, t: Transition):
        self.buf.append(t)

    def __len__(self):
        return len(self.buf)

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buf, min(batch_size, len(self.buf)))

    def all(self) -> List[Transition]:
        return list(self.buf)

    def inject_hint_to_goal(self, env, n: int = 200):
        """
        Hint-to-goal (Riedmiller 2005):
        Manually inject terminal transitions so the network always
        has examples of what Q(goal_state, *) should look like.

        For OBELIX:
          - success transition: Q → +2000 (box in corner)
          - stuck penalty: Q → -200

        We synthesise dummy obs near goal/stuck states and push them.
        """
        for _ in range(n):
            # Synthesise a "near-success" observation
            # Box close to corner, bot attached → next step could be +2000
            fake_obs = np.random.randn(INPUT_DIM).astype(np.float32) * 0.1
            fake_next = np.zeros(INPUT_DIM, dtype=np.float32)
            self.push(
                Transition(
                    obs=fake_obs,
                    action=random.randint(0, ACTION_DIM - 1),
                    reward=2000.0,
                    next_obs=fake_next,
                    done=True,
                )
            )
            # Synthesise a "stuck" terminal
            self.push(
                Transition(
                    obs=fake_obs * 0.5,
                    action=random.randint(0, ACTION_DIM - 1),
                    reward=-200.0,
                    next_obs=fake_next,
                    done=True,
                )
            )


# =============================================================================
# LSTM Q-NETWORK
# =============================================================================
class LSTMQNetwork(nn.Module):
    """
    Q(s, a) for all actions simultaneously.
    Same architecture as your LSTMPolicy but outputs Q-values not logits.

    Architecture:
        obs_aug (78)
        → fc1 (78→256) + Tanh
        → LayerNorm(256)
        → fc2 (256→128) + Tanh
        → LSTM(128, 128)
        → q_head (128 → ACTION_DIM=5)   ← one Q-value per action

    Why LSTM for NFQ:
      - Box blinks off → partially observable → need memory
      - Without LSTM, Q-values collapse during blink periods
    """

    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size

        self.fc1 = nn.Linear(INPUT_DIM, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.q_head = nn.Linear(hidden_size, ACTION_DIM)

        # Orthogonal init (same as your PPO)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.q_head.weight, gain=1.0)

    def forward(self, x, hidden=None):
        """
        x      : (batch, seq_len, INPUT_DIM)
        hidden : (h, c) or None
        returns: q_values (batch, seq_len, ACTION_DIM), hidden
        """
        x = torch.tanh(self.fc1(x))
        x = self.ln1(x)
        x = torch.tanh(self.fc2(x))
        if hidden is None:
            hidden = self.init_hidden(x.size(0), x.device)
        lstm_out, hidden = self.lstm(x, hidden)
        q_values = self.q_head(lstm_out)
        return q_values, hidden

    def init_hidden(self, batch_size: int = 1, device=None):
        device = device or next(self.parameters()).device
        h = torch.zeros(1, batch_size, self.hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return (h, c)

    def q_value(self, obs_aug: np.ndarray, hidden):
        """Single-step inference: returns Q-values + new hidden."""
        x = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            q_vals, hidden = self.forward(x, hidden)
        return q_vals.squeeze().cpu().numpy(), hidden


# =============================================================================
# NFQ AGENT
# =============================================================================
class NFQ:
    """
    Neural Fitted Q-Iteration for OBELIX difficulty=3.

    Core NFQ loop (per episode):
    1. Collect episode using ε-greedy policy
    2. Store all transitions in replay buffer
    3. Sample batch from buffer
    4. Build Bellman targets:  y = r + γ · max_a' Q_target(s', a')
    5. Supervised regression:  loss = MSE(Q(s,a), y)
    6. Periodically sync target network

    Key differences from your PPO:
    - No advantage estimation, no GAE
    - No actor — only Q-network
    - Epsilon-greedy exploration (not entropy)
    - Full batch reuse (not on-policy rollouts)
    - Target network frozen for `target_update_freq` episodes
    """

    def __init__(self, args):
        self.online_q = LSTMQNetwork(hidden_size=args.hidden_size)
        self.target_q = LSTMQNetwork(hidden_size=args.hidden_size)
        self.target_q.load_state_dict(self.online_q.state_dict())
        self.target_q.eval()  # target never trains directly

        self.optimizer = optim.Adam(self.online_q.parameters(), lr=args.lr, eps=1e-5)

        self.gamma = args.gamma
        self.batch_size = args.batch_size
        self.epochs_per_update = args.epochs_per_update
        self.target_update_freq = args.target_update_freq
        self.max_grad_norm = args.max_grad_norm

        # Epsilon schedule (exponential decay like your DDQN)
        self.epsilon = args.epsilon_start
        self.epsilon_end = args.epsilon_end
        self.epsilon_decay = args.epsilon_decay  # per-episode multiplier

        self.buffer = ReplayBuffer(maxlen=args.buffer_size)
        self.action_hist = ActionHistory()
        self.ret_stats = RunningStats()

        self.best_reward = -np.inf
        self.ep_count = 0

    # ── Epsilon-greedy action selection ──────────────────────────────────────
    def act(self, obs_aug: np.ndarray, hidden, eval_mode: bool = False):
        eps = 0.0 if eval_mode else self.epsilon
        if random.random() < eps:
            action = random.randint(0, ACTION_DIM - 1)
            # Still need to forward pass to update LSTM hidden state
            q_vals, hidden = self.online_q.q_value(obs_aug, hidden)
        else:
            q_vals, hidden = self.online_q.q_value(obs_aug, hidden)
            action = int(np.argmax(q_vals))
        return action, hidden

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ── NFQ Update (the core batch regression step) ──────────────────────────
    def update(self) -> dict:
        """
        NFQ Bellman regression over sampled batch.

        Target:  y_i = r_i + γ · max_a' Q_target(s'_i, a')   if not done
                 y_i = r_i                                      if done

        Loss: MSE( Q_online(s_i, a_i),  y_i )
        """
        if len(self.buffer) < self.batch_size:
            return {}

        metrics_accum = {"q_loss": [], "q_mean": [], "q_max": [], "td_error": []}

        for _ in range(self.epochs_per_update):
            batch = self.buffer.sample(self.batch_size)

            # ── Build tensors ─────────────────────────────────────────────
            obs_t = torch.FloatTensor(np.stack([t.obs for t in batch])).unsqueeze(
                1
            )  # (B, 1, INPUT_DIM)

            next_obs_t = torch.FloatTensor(
                np.stack([t.next_obs for t in batch])
            ).unsqueeze(
                1
            )  # (B, 1, INPUT_DIM)

            actions_t = torch.LongTensor([t.action for t in batch])  # (B,)

            rewards_t = torch.FloatTensor([t.reward for t in batch])  # (B,)

            dones_t = torch.FloatTensor([float(t.done) for t in batch])  # (B,)

            # ── Compute Bellman targets using FROZEN target network ────────
            with torch.no_grad():
                next_q, _ = self.target_q(next_obs_t)
                next_q = next_q.squeeze(1)  # (B, ACTION_DIM)
                max_next_q = next_q.max(dim=1).values  # (B,)
                targets = rewards_t + self.gamma * max_next_q * (1 - dones_t)

            # Normalise targets (same as your ret_stats approach in PPO)
            for r in rewards_t.numpy():
                self.ret_stats.update(float(r))
            targets_norm = torch.FloatTensor(self.ret_stats.normalise(targets.numpy()))

            # ── Compute current Q-values ──────────────────────────────────
            q_vals, _ = self.online_q(obs_t)
            q_vals = q_vals.squeeze(1)  # (B, ACTION_DIM)
            q_taken = q_vals.gather(1, actions_t.unsqueeze(1)).squeeze(1)  # (B,)

            # ── MSE loss (Bellman regression) ─────────────────────────────
            loss = F.mse_loss(q_taken, targets_norm)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.online_q.parameters(), self.max_grad_norm)
            self.optimizer.step()

            td_err = (q_taken - targets_norm).abs().mean().item()
            metrics_accum["q_loss"].append(loss.item())
            metrics_accum["q_mean"].append(q_vals.mean().item())
            metrics_accum["q_max"].append(q_vals.max().item())
            metrics_accum["td_error"].append(td_err)

        # ── Sync target network ───────────────────────────────────────────
        self.ep_count += 1
        if self.ep_count % self.target_update_freq == 0:
            self.target_q.load_state_dict(self.online_q.state_dict())

        return {k: np.mean(v) for k, v in metrics_accum.items()}

    # ── Checkpoint ────────────────────────────────────────────────────────────
    def save(self, path: str):
        torch.save(
            {
                "online_q": self.online_q.state_dict(),
                "target_q": self.target_q.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "best_reward": self.best_reward,
                "ret_stats_n": self.ret_stats.n,
                "ret_stats_mean": self.ret_stats.mean,
                "ret_stats_M2": self.ret_stats.M2,
            },
            path,
        )
        print(f"  [saved] {path}")

    def load(self, path: str):
        ck = torch.load(path, map_location="cpu")
        self.online_q.load_state_dict(ck["online_q"])
        self.target_q.load_state_dict(ck["target_q"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.epsilon = ck.get("epsilon", 0.05)
        self.best_reward = ck.get("best_reward", -np.inf)
        self.ret_stats.n = ck.get("ret_stats_n", 0)
        self.ret_stats.mean = ck.get("ret_stats_mean", 0.0)
        self.ret_stats.M2 = ck.get("ret_stats_M2", 0.0)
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

    agent = NFQ(args)
    shaper = (
        RewardShaper(
            arena_size=args.arena_size,
            scaling_factor=args.scaling_factor,
            dist_coef=args.dist_coef,
            align_coef=args.align_coef,
            corner_coef=args.corner_coef,
        )
        if not args.no_shaping
        else None
    )

    # Hint-to-goal: pre-populate buffer with terminal examples
    # so Q-network knows what success looks like from episode 1
    if not args.no_hint:
        agent.buffer.inject_hint_to_goal(None, n=args.hint_count)
        print(f"  [hint-to-goal] Injected {args.hint_count*2} terminal transitions")

    raw_rewards = []
    best_avg = -np.inf

    print("\n" + "=" * 68)
    print("  NFQ + LSTM  |  OBELIX  |  difficulty=" + str(args.difficulty))
    print("=" * 68)
    print(f"  Input dim         : {INPUT_DIM}  (18 obs + {HIST_DIM} action-hist)")
    print(f"  Hidden size       : {args.hidden_size}")
    print(f"  Epochs/update     : {args.epochs_per_update}")
    print(f"  Target update freq: every {args.target_update_freq} episodes")
    print(f"  Epsilon           : {args.epsilon_start} → {args.epsilon_end}")
    print(f"  Reward shaping    : {'OFF' if args.no_shaping else 'ON'}")
    print(
        f"  Hint-to-goal      : {'OFF' if args.no_hint else str(args.hint_count*2)+' transitions'}"
    )
    print("=" * 68 + "\n")

    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            box_speed=args.box_speed,
        )
        obs = env.reset()
        hidden = agent.online_q.init_hidden()
        agent.action_hist.reset()
        if shaper:
            shaper.reset(env)

        obs_aug = agent.action_hist.augment(obs)
        ep_raw = 0.0
        ep_shaping = 0.0

        # ── Collect one episode (ε-greedy) ────────────────────────────────
        for _ in range(args.max_steps):
            action, hidden = agent.act(obs_aug, hidden)
            next_obs, env_reward, done = env.step(ACTIONS[action], render=args.render)

            if shaper:
                total_reward, shaping = shaper.shape(env, env_reward)
            else:
                total_reward, shaping = env_reward, 0.0

            agent.action_hist.push(action)
            next_obs_aug = agent.action_hist.augment(next_obs)

            agent.buffer.push(
                Transition(
                    obs=obs_aug,
                    action=action,
                    reward=total_reward,
                    next_obs=next_obs_aug,
                    done=done,
                )
            )

            obs_aug = next_obs_aug
            ep_raw += env_reward
            ep_shaping += shaping

            if done:
                break

        # ── NFQ batch update ──────────────────────────────────────────────
        metrics = agent.update()

        # ── Epsilon decay ─────────────────────────────────────────────────
        agent.decay_epsilon()
        raw_rewards.append(ep_raw)

        # ── Save best ─────────────────────────────────────────────────────
        avg100 = np.mean(raw_rewards[-100:])
        if avg100 > best_avg and len(raw_rewards) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "nfq_best.pth"))

        # ── Log ───────────────────────────────────────────────────────────
        if ep % args.log_every == 0 and metrics:
            avg10 = np.mean(raw_rewards[-10:])
            avg100_r = np.mean(raw_rewards[-100:])
            print(
                f"Ep {ep:5d} | "
                f"Raw: {ep_raw:8.1f} | "
                f"Shp: {ep_shaping:6.2f} | "
                f"Avg10: {avg10:7.2f} | "
                f"Avg100: {avg100_r:7.2f} | "
                f"QLoss: {metrics.get('q_loss',0):6.4f} | "
                f"TD: {metrics.get('td_error',0):5.3f} | "
                f"Qmax: {metrics.get('q_max',0):7.1f} | "
                f"ε: {agent.epsilon:.4f} | "
                f"buf: {len(agent.buffer)}"
            )

    agent.save(os.path.join(args.save_dir, "nfq_final.pth"))
    print(f"\nBest avg100 (raw): {best_avg:.2f}")


# =============================================================================
# EVALUATION
# =============================================================================
def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = NFQ(args)
    model_path = os.path.join(args.save_dir, f"nfq_{args.eval}.pth")
    agent.load(model_path)
    agent.online_q.eval()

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
        hidden = agent.online_q.init_hidden()
        agent.action_hist.reset()
        obs_aug = agent.action_hist.augment(obs)
        ep_reward = 0.0

        for step in range(args.max_steps):
            action, hidden = agent.act(obs_aug, hidden, eval_mode=True)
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
    p = argparse.ArgumentParser(description="NFQ + LSTM for OBELIX difficulty=3")

    p.add_argument("--obelix_py", type=str, required=True)
    p.add_argument("--eval", type=str, default=None)
    p.add_argument("--eval_episodes", type=int, default=10)

    # Environment
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--arena_size", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--scaling_factor", type=int, default=2)
    p.add_argument("--difficulty", type=int, default=3)
    p.add_argument("--box_speed", type=int, default=2)
    p.add_argument("--render", action="store_true")

    # Network
    p.add_argument("--hidden_size", type=int, default=128)

    # NFQ hyperparameters
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs_per_update", type=int, default=10)
    p.add_argument("--target_update_freq", type=int, default=20)
    p.add_argument("--buffer_size", type=int, default=100_000)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    # Epsilon schedule
    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_end", type=float, default=0.3)
    p.add_argument("--epsilon_decay", type=float, default=0.997)

    # Hint-to-goal
    p.add_argument("--no_hint", action="store_true")
    p.add_argument("--hint_count", type=int, default=200)

    # Reward shaping (same as PPO)
    p.add_argument("--no_shaping", action="store_true")
    p.add_argument("--dist_coef", type=float, default=0.5)
    p.add_argument("--align_coef", type=float, default=0.3)
    p.add_argument("--corner_coef", type=float, default=1.0)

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
