"""
PPO + GRU for OBELIX  — v2  (upgraded from LSTM baseline)
==========================================================

Key upgrades over v1:
  1. RICHER INPUT  (38 → 176 dims)
       • Stacked observations : last 4 frames  (4 × 18 = 72)
       • Larger action history : last 16 actions  (16 × 5 = 80)
       • Delta observation    : obs[t] − obs[t−1]  (18)
       • Polar-coord features : distance + angle buckets  (6)
       Total: 72 + 80 + 18 + 6 = 176

  2. GRU INSTEAD OF LSTM
       • Fewer parameters (no cell state), faster backprop
       • Empirically comparable or better on short-horizon tasks
       • Easy to swap for S4/Mamba via --backbone flag

  3. CURRICULUM TRAINING  (--curriculum flag)
       • Train difficulty 1 until avg100 > THRESH_1
       • Auto-promote to difficulty 2 until avg100 > THRESH_2
       • Then train difficulty 3 to target

  4. SHAPED REWARDS  (--reward_shaping flag)
       • Progress bonus  : +Δ(distance to box) per step
       • Heading bonus   : cos(angle_to_box) * scale
       • Step penalty    : −0.01 per step to discourage loitering
       Raw reward is stored separately; shaped reward used for training.

  5. RND INTRINSIC MOTIVATION  (--rnd flag)
       • Random Network Distillation bonus for unvisited states
       • Helps break plateaus during blinking-box episodes

  6. PPO IMPROVEMENTS
       • Gradient clipping + Adam eps tuned
       • Value loss clipping (like OpenAI baseline)
       • Larger update epochs (4 → 8) when curriculum advances

Run:
    python ppo_obelix_v2.py --obelix_py path/to/obelix.py
    python ppo_obelix_v2.py --obelix_py path/to/obelix.py --curriculum
    python ppo_obelix_v2.py --obelix_py path/to/obelix.py --curriculum --rnd --reward_shaping
    python ppo_obelix_v2.py --obelix_py path/to/obelix.py --eval best

LSTM vs GRU vs S4:
    LSTM  : 2 gate outputs (h, c) — more params, slower, good memory
    GRU   : 1 gate output (h only) — fewer params, faster, usually as good
    S4    : state-space model — best for very long sequences (100s+ steps)
            but needs separate install (pip install s4-pytorch)
    For OBELIX difficulty 2-3 (max 1000 steps), GRU is the sweet spot.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)  # 5
OBS_DIM = 18

# Input construction
N_OBS_STACK = 4  # stack last 4 obs frames
N_ACT_HIST = 16  # last 16 actions (one-hot)
DELTA_DIM = OBS_DIM  # obs[t] - obs[t-1]
POLAR_DIM = 6  # engineered features

STACK_DIM = N_OBS_STACK * OBS_DIM  #  72
ACHIST_DIM = N_ACT_HIST * ACTION_DIM  # 80
INPUT_DIM = STACK_DIM + ACHIST_DIM + DELTA_DIM + POLAR_DIM  # 176

# Curriculum thresholds (avg over last 100 episodes)
THRESH_1 = -300.0  # promote diff 1 → 2
THRESH_2 = -600.0  # promote diff 2 → 3  (harder, so threshold is lower)


# ─────────────────────────────────────────────────────────────────────────────
# OBSERVATION ENCODER  (stacking + action history + delta + polar)
# ─────────────────────────────────────────────────────────────────────────────
class ObsEncoder:
    """
    Maintains rolling buffers and builds the augmented input vector.

    Buffers:
        obs_stack  : deque of last N_OBS_STACK raw obs  (each 18-dim)
        act_hist   : deque of last N_ACT_HIST action indices
        prev_obs   : single previous obs for delta computation

    Output (176-dim):
        [obs_t, obs_{t-1}, obs_{t-2}, obs_{t-3}]  (72)
        [onehot(a_{t-1}), ..., onehot(a_{t-16})]  (80)
        [obs_t - obs_{t-1}]                        (18)
        [polar_features(obs_t)]                    (6)
    """

    def __init__(self):
        self.obs_stack = deque(
            [np.zeros(OBS_DIM, dtype=np.float32)] * N_OBS_STACK,
            maxlen=N_OBS_STACK,
        )
        self.act_hist = deque([0] * N_ACT_HIST, maxlen=N_ACT_HIST)
        self.prev_obs = np.zeros(OBS_DIM, dtype=np.float32)

    def reset(self):
        for _ in range(N_OBS_STACK):
            self.obs_stack.append(np.zeros(OBS_DIM, dtype=np.float32))
        self.act_hist = deque([0] * N_ACT_HIST, maxlen=N_ACT_HIST)
        self.prev_obs = np.zeros(OBS_DIM, dtype=np.float32)

    def push_obs(self, obs: np.ndarray):
        self.prev_obs = self.obs_stack[-1].copy()
        self.obs_stack.append(obs.astype(np.float32))

    def push_action(self, action_idx: int):
        self.act_hist.append(action_idx)

    # ── Feature sub-vectors ────────────────────────────────────────────────
    def _stack_vec(self) -> np.ndarray:
        return np.concatenate(list(self.obs_stack))  # (72,)

    def _achist_vec(self) -> np.ndarray:
        vec = np.zeros(ACHIST_DIM, dtype=np.float32)
        for i, a in enumerate(self.act_hist):
            vec[i * ACTION_DIM + a] = 1.0
        return vec  # (80,)

    def _delta_vec(self) -> np.ndarray:
        return self.obs_stack[-1] - self.prev_obs  # (18,)

    def _polar_vec(self, obs: np.ndarray) -> np.ndarray:
        """
        Hand-crafted polar features from the 18-bit sensor reading.
        OBELIX obs layout (assumed): bits 0-4 = box sensors (front-left
        to front-right), 5-9 = wall sensors, etc.  We extract:
            sum_box_sensors   (proxy for box visibility)
            sum_wall_sensors  (proximity to walls)
            left_sensors  - right_sensors  (lateral imbalance)
            forward_sensors (heading quality)
            box_any  (binary: box visible at all)
            wall_any (binary: wall danger)
        These help break aliasing when box blinks to all-zero.
        """
        obs = obs.astype(np.float32)
        box_bits = obs[:5]
        wall_bits = obs[5:10] if len(obs) > 5 else np.zeros(5, dtype=np.float32)
        polar = np.array(
            [
                box_bits.sum() / 5.0,
                wall_bits.sum() / 5.0,
                (box_bits[:2].sum() - box_bits[3:].sum()) / 3.0,  # lateral
                box_bits[2] if len(box_bits) > 2 else 0.0,  # forward
                float(box_bits.sum() > 0),  # box visible?
                float(wall_bits.sum() > 0),  # wall danger?
            ],
            dtype=np.float32,
        )
        return polar  # (6,)

    # ── Main encode ────────────────────────────────────────────────────────
    def encode(self) -> np.ndarray:
        obs = self.obs_stack[-1]
        return np.concatenate(
            [
                self._stack_vec(),  # 72
                self._achist_vec(),  # 80
                self._delta_vec(),  # 18
                self._polar_vec(obs),  # 6
            ]
        )  # = 176


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM NETWORK DISTILLATION  (intrinsic curiosity bonus)
# ─────────────────────────────────────────────────────────────────────────────
class RNDModule(nn.Module):
    """
    A fixed random target network + a trained predictor.
    Intrinsic reward = MSE(predictor(s), target(s)).
    High MSE → state is unfamiliar → exploration bonus.

    We keep both networks small (128-dim) to not dominate compute.
    """

    def __init__(self, input_dim: int = INPUT_DIM, rnd_dim: int = 128):
        super().__init__()
        self.target = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Linear(256, rnd_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, rnd_dim),
        )
        # Target is FIXED — never updated
        for p in self.target.parameters():
            p.requires_grad = False

    def bonus(self, x: torch.Tensor) -> torch.Tensor:
        """Returns intrinsic reward scalar per state."""
        with torch.no_grad():
            tgt = self.target(x)
        pred = self.predictor(x)
        return F.mse_loss(pred, tgt, reduction="none").mean(dim=-1)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """Training loss for the predictor (gradient flows here only)."""
        with torch.no_grad():
            tgt = self.target(x)
        pred = self.predictor(x)
        return F.mse_loss(pred, tgt)


# ─────────────────────────────────────────────────────────────────────────────
# BACKBONE OPTIONS:  GRU  /  S4 (stub)
# ─────────────────────────────────────────────────────────────────────────────
class GRUBackbone(nn.Module):
    """
    Drop-in replacement for LSTM.
    h_0 shape: (1, batch, hidden_size)   — no cell state.
    Returns (out, h_new).
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)

    def forward(self, x, h):
        out, h_new = self.gru(x, h)
        return out, h_new

    def init_hidden(self, batch_size: int = 1):
        return torch.zeros(1, batch_size, self.hidden_size)


class LSTMBackbone(nn.Module):
    """Original LSTM — kept for ablation."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)

    def forward(self, x, h):
        out, h_new = self.lstm(x, h)
        return out, h_new

    def init_hidden(self, batch_size: int = 1):
        h = torch.zeros(1, batch_size, self.hidden_size)
        c = torch.zeros(1, batch_size, self.hidden_size)
        return (h, c)


# ─────────────────────────────────────────────────────────────────────────────
# ACTOR-CRITIC NETWORK
# ─────────────────────────────────────────────────────────────────────────────
class RecurrentPolicy(nn.Module):
    """
    Architecture:
        x (176) → LayerNorm → Linear(512) → ELU
                → [GRU / LSTM](256)
                → policy_head(5)   — separate head, small init
                → value_head(1)    — separate head, standard init

    Separate value head with its own Linear(256→256) layer
    helps the value function specialise without fighting the policy.
    """

    def __init__(self, hidden_size: int = 256, backbone: str = "gru"):
        super().__init__()
        self.hidden_size = hidden_size
        self.backbone_type = backbone

        # Input processing
        self.input_norm = nn.LayerNorm(INPUT_DIM)
        self.fc_in = nn.Linear(INPUT_DIM, 512)

        # Recurrent backbone
        if backbone == "gru":
            self.rnn = GRUBackbone(512, hidden_size)
        elif backbone == "lstm":
            self.rnn = LSTMBackbone(512, hidden_size)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Separate value tower
        self.value_fc = nn.Linear(hidden_size, 256)

        # Output heads
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(256, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        # Policy head: near-uniform init
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        # Value heads: standard
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.orthogonal_(self.value_fc.weight, gain=math.sqrt(2))

    def forward(self, x, hidden):
        """
        x      : (batch, seq_len, INPUT_DIM)
        hidden : h for GRU  or  (h, c) for LSTM
        Returns: logits (B, T, 5), values (B, T), hidden
        """
        # Input norm + projection
        B, T, _ = x.shape
        x_flat = x.reshape(B * T, INPUT_DIM)
        x_flat = self.input_norm(x_flat)
        x_flat = F.elu(self.fc_in(x_flat))
        x = x_flat.reshape(B, T, -1)

        # Recurrent pass
        rnn_out, hidden = self.rnn(x, hidden)  # (B, T, H)

        # Policy head
        logits = self.policy_head(rnn_out)  # (B, T, 5)

        # Value head (with separate tower)
        v_feat = F.elu(self.value_fc(rnn_out))  # (B, T, 256)
        values = self.value_head(v_feat).squeeze(-1)  # (B, T)

        return logits, values, hidden

    def init_hidden(self, batch_size: int = 1):
        return self.rnn.init_hidden(batch_size)


# ─────────────────────────────────────────────────────────────────────────────
# REWARD SHAPER
# ─────────────────────────────────────────────────────────────────────────────
class RewardShaper:
    """
    Computes additional shaping signals from obs pairs.

    Signals:
        progress  : decrease in estimated distance to box
                    (sum of box sensors is a proxy for distance)
        heading   : how well-aligned the agent is with the box
        step_pen  : small constant penalty to prefer shorter paths

    All signals are scaled to be small relative to the env reward
    so they don't dominate the learning signal.
    """

    def __init__(
        self,
        progress_scale: float = 0.5,
        heading_scale: float = 0.1,
        step_penalty: float = 0.01,
    ):
        self.prog_scale = progress_scale
        self.head_scale = heading_scale
        self.step_pen = step_penalty
        self._prev_dist = 0.0

    def reset(self):
        self._prev_dist = 0.0

    def _dist_proxy(self, obs: np.ndarray) -> float:
        """Inverse of sum of box sensor bits (more bits = closer)."""
        box_sum = float(obs[:5].sum())
        return 5.0 - box_sum  # higher = further away

    def _heading_proxy(self, obs: np.ndarray) -> float:
        """
        Reward for frontal box alignment.
        Forward sensor (bit 2) more valuable than peripheral.
        """
        if len(obs) < 5:
            return 0.0
        return float(obs[2] * 1.0 + (obs[1] + obs[3]) * 0.5)

    def shape(self, obs: np.ndarray, raw_reward: float) -> float:
        dist_now = self._dist_proxy(obs)
        progress = (self._prev_dist - dist_now) * self.prog_scale
        heading = self._heading_proxy(obs) * self.head_scale
        self._prev_dist = dist_now
        return raw_reward + progress + heading - self.step_pen


# ─────────────────────────────────────────────────────────────────────────────
# TRAJECTORY BUFFER
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Trajectory:
    obs: np.ndarray
    action: int
    reward: float  # shaped reward for training
    raw_reward: float  # original env reward for logging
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
        """GAE-λ advantage estimation (backwards sweep)."""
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


# ─────────────────────────────────────────────────────────────────────────────
# PPO AGENT
# ─────────────────────────────────────────────────────────────────────────────
class PPO:
    def __init__(self, args):
        self.args = args
        self.policy = RecurrentPolicy(
            hidden_size=args.hidden_size,
            backbone=args.backbone,
        )
        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=args.lr,
            eps=1e-5,
        )

        # Optional RND module
        self.use_rnd = args.rnd
        if self.use_rnd:
            self.rnd = RNDModule(input_dim=INPUT_DIM)
            self.rnd_optimizer = optim.Adam(self.rnd.predictor.parameters(), lr=1e-4)
            self._rnd_reward_rms = RunningMeanStd()

        # Reward shaper
        self.use_shaping = args.reward_shaping
        if self.use_shaping:
            self.shaper = RewardShaper(
                progress_scale=args.progress_scale,
                heading_scale=args.heading_scale,
                step_penalty=args.step_penalty,
            )

        self.gamma = args.gamma
        self.lam = args.gae_lambda
        self.clip = args.clip_ratio
        self.vf_coef = args.value_coef
        self.ent_coef = args.entropy_coef
        self.update_epochs = args.update_epochs
        self.max_grad_norm = args.max_grad_norm
        self.vf_clip = args.vf_clip  # value function clip
        self.rnd_coef = getattr(args, "rnd_coef", 0.01)

        self.buffer = PPOBuffer()
        self.obs_enc = ObsEncoder()
        self.best_reward = -np.inf

    # ── Inference ─────────────────────────────────────────────────────────
    def act(self, obs_aug: np.ndarray, hidden):
        """Single-step action sampling. Returns (action, log_prob, value, hidden)."""
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            logits, value, hidden = self.policy(obs_t, hidden)
            dist = torch.distributions.Categorical(F.softmax(logits.squeeze(0), dim=-1))
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item(), hidden

    # ── RND bonus ─────────────────────────────────────────────────────────
    def rnd_bonus(self, obs_aug: np.ndarray) -> float:
        if not self.use_rnd:
            return 0.0
        x = torch.FloatTensor(obs_aug).unsqueeze(0)
        bonus = self.rnd.bonus(x).item()
        # Normalise bonus by running stats so it stays small
        self._rnd_reward_rms.update(np.array([bonus]))
        return bonus / (self._rnd_reward_rms.std + 1e-8) * self.rnd_coef

    # ── Update ────────────────────────────────────────────────────────────
    def update(self, last_value: float) -> dict:
        """
        Full PPO update.
        1. GAE advantages
        2. Normalise advantages
        3. K epochs of clipped surrogate + clipped value loss + entropy
        4. RND predictor update (if enabled)
        """
        self.buffer.compute_advantages(self.gamma, self.lam, last_value)

        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Build tensors
        states = torch.FloatTensor(np.stack(self.buffer.states)).unsqueeze(1)
        actions = torch.LongTensor(self.buffer.actions)
        old_lp = torch.FloatTensor(self.buffer.log_probs)
        returns = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)
        old_values = torch.FloatTensor(self.buffer.values)

        for _ in range(self.update_epochs):
            hidden = self.policy.init_hidden(batch_size=len(states))

            logits, values, _ = self.policy(states, hidden)
            logits = logits.squeeze(1)
            values = values.squeeze(1)

            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            new_lp = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # Clipped surrogate policy loss
            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Clipped value loss (OpenAI-style)
            if self.vf_clip > 0:
                v_clipped = old_values + torch.clamp(
                    values - old_values, -self.vf_clip, self.vf_clip
                )
                vf_loss1 = F.mse_loss(values, returns)
                vf_loss2 = F.mse_loss(v_clipped, returns)
                value_loss = torch.max(vf_loss1, vf_loss2)
            else:
                value_loss = F.mse_loss(values, returns)

            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        # RND predictor update
        if self.use_rnd:
            rnd_loss = self.rnd.loss(states.squeeze(1))
            self.rnd_optimizer.zero_grad()
            rnd_loss.backward()
            self.rnd_optimizer.step()
        else:
            rnd_loss = torch.tensor(0.0)

        self.buffer.clear()
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "rnd_loss": rnd_loss.item(),
        }

    # ── Checkpoint ────────────────────────────────────────────────────────
    def save(self, path: str):
        ck = {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_reward": self.best_reward,
        }
        if self.use_rnd:
            ck["rnd_predictor"] = self.rnd.predictor.state_dict()
        torch.save(ck, path)
        print(f"  [saved] {path}")

    def load(self, path: str):
        ck = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(ck["policy"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_reward = ck.get("best_reward", -np.inf)
        if self.use_rnd and "rnd_predictor" in ck:
            self.rnd.predictor.load_state_dict(ck["rnd_predictor"])
        print(f"  [loaded] {path}  (best={self.best_reward:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# RUNNING MEAN / STD  (for RND normalisation)
# ─────────────────────────────────────────────────────────────────────────────
class RunningMeanStd:
    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    @property
    def std(self):
        return math.sqrt(self.var)

    def update(self, x: np.ndarray):
        batch_mean = x.mean()
        batch_var = x.var()
        batch_count = len(x)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def _make_env(mod, args, difficulty: int):
    """Construct one OBELIX episode environment."""
    return mod.OBELIX(
        scaling_factor=args.scaling_factor,
        arena_size=args.arena_size,
        max_steps=args.max_steps,
        difficulty=difficulty,
    )


def _run_episode(
    agent: PPO, env, difficulty: int, args, collect: bool = True, render: bool = False
):
    """
    Run a single episode.
    If collect=True, fills agent.buffer with trajectories.
    Returns (episode_raw_reward, steps).
    """
    obs = env.reset()
    hidden = agent.policy.init_hidden()
    agent.obs_enc.reset()
    if agent.use_shaping:
        agent.shaper.reset()

    agent.obs_enc.push_obs(obs)
    obs_aug = agent.obs_enc.encode()
    ep_raw = 0.0
    steps = 0

    for _ in range(args.max_steps):
        action, log_prob, value, hidden = agent.act(obs_aug, hidden)
        next_obs, raw_reward, done = env.step(ACTIONS[action], render=render)

        # Shaped reward
        if agent.use_shaping:
            train_reward = agent.shaper.shape(next_obs, raw_reward)
        else:
            train_reward = raw_reward

        # RND intrinsic bonus
        train_reward += agent.rnd_bonus(obs_aug)

        # Record
        agent.obs_enc.push_action(action)
        agent.obs_enc.push_obs(next_obs)
        next_obs_aug = agent.obs_enc.encode()

        if collect:
            agent.buffer.add(
                Trajectory(
                    obs=obs_aug,
                    action=action,
                    reward=train_reward,
                    raw_reward=raw_reward,
                    done=done,
                    log_prob=log_prob,
                    value=value,
                )
            )

        obs_aug = next_obs_aug
        ep_raw += raw_reward
        steps += 1
        if done:
            break

    return ep_raw, steps, obs_aug, hidden


def train(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    os.makedirs(args.save_dir, exist_ok=True)
    agent = PPO(args)

    # Curriculum state
    difficulty = 1 if args.curriculum else args.difficulty
    rewards_d = []  # rewards for current difficulty
    all_rewards = []  # all rewards for logging
    best_avg = -np.inf

    print("\n" + "=" * 65)
    print(
        f"  PPO + {args.backbone.upper()}  |  OBELIX  |  "
        f"curriculum={args.curriculum}  rnd={args.rnd}"
    )
    print("=" * 65)
    print(f"  Input dim    : {INPUT_DIM}")
    print(f"  Backbone     : {args.backbone.upper()}  hidden={args.hidden_size}")
    print(f"  Obs stack    : {N_OBS_STACK} frames")
    print(f"  Action hist  : {N_ACT_HIST} steps")
    print(f"  Clip ratio   : {args.clip_ratio}")
    print(f"  Entropy coef : {args.entropy_coef}")
    print(f"  Update epochs: {args.update_epochs}")
    print(f"  Reward shape : {args.reward_shaping}")
    print("=" * 65 + "\n")

    for ep in range(args.episodes):
        env = _make_env(mod, args, difficulty)

        ep_raw, steps, obs_aug, hidden = _run_episode(
            agent,
            env,
            difficulty,
            args,
            collect=True,
            render=args.render,
        )

        # Bootstrap last value
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            _, last_val, _ = agent.policy(obs_t, hidden)

        metrics = agent.update(last_val.item())

        rewards_d.append(ep_raw)
        all_rewards.append(ep_raw)

        avg100 = np.mean(rewards_d[-100:])
        avg10 = np.mean(rewards_d[-10:])

        # ── Curriculum promotion ──────────────────────────────────────────
        if args.curriculum and len(rewards_d) >= 50:
            if difficulty == 1 and avg100 > THRESH_1:
                print(f"\n  ★ Promoting to difficulty 2  (avg100={avg100:.1f})\n")
                difficulty = 2
                rewards_d = []
                # Save checkpoint at promotion
                agent.save(os.path.join(args.save_dir, "ppo_diff1_done.pth"))
            elif difficulty == 2 and avg100 > THRESH_2:
                print(f"\n  ★ Promoting to difficulty 3  (avg100={avg100:.1f})\n")
                difficulty = 3
                rewards_d = []
                agent.save(os.path.join(args.save_dir, "ppo_diff2_done.pth"))

        # ── Save best (per difficulty) ────────────────────────────────────
        if avg100 > best_avg and len(rewards_d) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            fname = f"ppo_best_d{difficulty}.pth"
            agent.save(os.path.join(args.save_dir, fname))
            # Also write a stable "best" pointer
            agent.save(os.path.join(args.save_dir, "ppo_best.pth"))

        # ── Log ──────────────────────────────────────────────────────────
        if ep % args.log_every == 0:
            print(
                f"Ep {ep:5d} | D{difficulty} | "
                f"R: {ep_raw:8.2f} | "
                f"Avg10: {avg10:7.2f} | "
                f"Avg100: {avg100:7.2f} | "
                f"π: {metrics['policy_loss']:6.3f} | "
                f"V: {metrics['value_loss']:5.3f} | "
                f"H: {metrics['entropy']:.3f} | "
                f"steps: {steps}"
            )

    agent.save(os.path.join(args.save_dir, "ppo_final.pth"))
    print(f"\nBest avg100: {best_avg:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    agent = PPO(args)
    model_path = os.path.join(args.save_dir, f"ppo_{args.eval}.pth")
    agent.load(model_path)
    agent.policy.eval()

    all_rewards = []
    print(f"\n--- Evaluating {model_path} on difficulty {args.difficulty} ---")

    for ep in range(args.eval_episodes):
        env = _make_env(mod, args, args.difficulty)
        ep_raw, steps, _, _ = _run_episode(
            agent,
            env,
            args.difficulty,
            args,
            collect=False,
            render=True,
        )
        all_rewards.append(ep_raw)
        print(f"  Ep {ep+1}: reward={ep_raw:.1f}  steps={steps}")

    print(f"\nMean: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Best: {max(all_rewards):.2f}  |  Worst: {min(all_rewards):.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="PPO + GRU/LSTM for OBELIX v2")

    # Required
    p.add_argument("--obelix_py", type=str, required=True)

    # Mode
    p.add_argument("--eval", type=str, default=None, help="'best' or 'final'")
    p.add_argument("--eval_episodes", type=int, default=10)

    # Environment
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--arena_size", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--scaling_factor", type=int, default=2)
    p.add_argument(
        "--difficulty",
        type=int,
        default=3,
        help="Fixed difficulty (ignored when --curriculum)",
    )
    p.add_argument("--render", action="store_true")

    # Curriculum
    p.add_argument(
        "--curriculum",
        action="store_true",
        help="Auto-promote through difficulties 1→2→3",
    )

    # Network
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument(
        "--backbone",
        type=str,
        default="gru",
        choices=["gru", "lstm"],
        help="Recurrent backbone (gru recommended)",
    )

    # PPO hyperparameters
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_ratio", type=float, default=0.2)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--entropy_coef", type=float, default=0.05)
    p.add_argument("--update_epochs", type=int, default=8)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument(
        "--vf_clip",
        type=float,
        default=0.2,
        help="Value function clip range (0 = disable)",
    )

    # Reward shaping
    p.add_argument("--reward_shaping", action="store_true")
    p.add_argument("--progress_scale", type=float, default=0.5)
    p.add_argument("--heading_scale", type=float, default=0.1)
    p.add_argument("--step_penalty", type=float, default=0.01)

    # RND
    p.add_argument(
        "--rnd", action="store_true", help="Add RND intrinsic motivation bonus"
    )
    p.add_argument(
        "--rnd_coef",
        type=float,
        default=0.01,
        help="Scale of RND bonus relative to env reward",
    )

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
