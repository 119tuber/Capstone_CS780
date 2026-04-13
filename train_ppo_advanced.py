# """
# Advanced PPO + LSTM for OBELIX  —  difficulty=3
# ================================================

# Improvements over the base PPO template, specifically for difficulty=3
# (blinking box + moving box + wall obstacles):

# 1. EXTENDED ACTION HISTORY  (N_PREV=12, INPUT_DIM=18+60=78)
# - 12 past actions give the LSTM self-odometry across blink blackouts
#     and while chasing the randomly moving box.

# 2. DEEPER NETWORK
# - Two projection layers before the LSTM (fc1 → fc2) with LayerNorm
#     between them. LayerNorm prevents internal covariate shift caused by
#     the large reward variance at difficulty=3 (step=-1, attach=+100,
#     success=+2000, stuck=-200).

# 3. AUXILIARY REWARD SHAPING
# - Shaped reward added on top of the env reward to guide exploration:
#     * Distance-to-box reward while NOT attached  (+potential shaping)
#     * Angle-alignment reward while NOT attached  (face the box)
#     * Progress-toward-corner reward while attached
# - All shaping is logged separately so you can disable it.

# 4. PPO WITH DUAL CLIP  (Ye et al., 2020)
# - Standard PPO clips ratio at [1-ε, 1+ε].
# - Dual-clip adds a lower floor c=3 for negative-advantage steps:
#     L = max( min(r·A, clip(r,1-ε,1+ε)·A),  c·A )  when A < 0
# - Prevents the policy from making a step so large on bad samples
#     that it collapses entropy and becomes stuck.

# 5. ADAPTIVE ENTROPY SCHEDULE
# - Entropy coef decays from ent_start → ent_end over the first
#     ent_decay_eps episodes. High early entropy → exploration of the
#     full arena; low late entropy → commit to learned strategy.

# 6. REWARD NORMALISATION
# - Running mean/variance of returns (via Welford's algorithm) scales
#     the returns before the value loss, keeping gradients stable despite
#     the 2000-point success bonus.

# 7. GRADIENT CLIPPING  +  LR WARMUP
# - Gradient clipping at 0.5 (same as template).
# - Linear LR warmup over first 100 episodes stabilises early training.

# Run:
#     python ppo_advanced.py --obelix_py path/to/obelix.py
#     python ppo_advanced.py --obelix_py path/to/obelix.py --render
#     python ppo_advanced.py --obelix_py path/to/obelix.py --eval best
#     python ppo_advanced.py --obelix_py path/to/obelix.py --no_shaping  # disable reward shaping
# """

from __future__ import annotations

import argparse
import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)  # 5
OBS_DIM = 18

# ── Extended action-history config ───────────────────────────────────────────
N_PREV = 12  # 12 past actions (was 4 in base template)
HIST_DIM = N_PREV * ACTION_DIM  # 12 × 5 = 60
INPUT_DIM = OBS_DIM + HIST_DIM  # 18 + 60 = 78


# =============================================================================
# RUNNING STATISTICS  (Welford online algorithm)
# =============================================================================
class RunningStats:
    """
    Online mean/variance tracker (Welford's algorithm).
    Used to normalise returns and keep value-loss gradients stable
    when the reward scale spans [-200, +2000].
    """

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x: float):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.M2 += delta * (x - self.mean)

    @property
    def var(self) -> float:
        return self.M2 / max(1, self.n - 1)

    @property
    def std(self) -> float:
        return math.sqrt(self.var + 1e-8)

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + 1e-8)


# =============================================================================
# ACTION HISTORY ENCODER
# =============================================================================
class ActionHistory:
    """
    Rolling one-hot buffer of the last N_PREV=12 actions.

    Why 12 for difficulty=3:
    - Box blinks off for 10-30 steps → need 12 to bridge the gap.
    - Box moves 2px/step and may cross the arena in ~250 steps;
        12 actions encode enough directional context to keep tracking.
    - Longer history adds only 60 extra input dims (cheap vs LSTM cost).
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
# DEEPER LSTM ACTOR-CRITIC NETWORK
# =============================================================================
class LSTMPolicy(nn.Module):
    """
    Architecture (improvements over base template):

        obs_aug (78)
            → fc1 (78→256) + Tanh
            → LayerNorm(256)            ← NEW: stabilises after reward spikes
            → fc2 (256→128) + Tanh      ← NEW: second projection layer
            → LSTM(128, 128)
            → policy head  (128→5)
            → value head   (128→1)

    Two projection layers allow the network to learn a richer feature
    embedding before handing off to the LSTM. LayerNorm between them
    prevents the large success-bonus (+2000) from causing gradient
    explosions through the value head on the rare successful episodes.
    """

    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size

        self.fc1 = nn.Linear(INPUT_DIM, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)

        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(hidden_size, 1)

        # Orthogonal init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, x, hidden):
        """
        x      : (batch, seq_len, INPUT_DIM=78)
        hidden : (h, c) each (1, batch, hidden_size)
        returns: logits (batch, seq, 5), values (batch, seq), hidden
        """
        x = torch.tanh(self.fc1(x))
        # LayerNorm must act on last dim; x is (B, T, 256) → works directly
        x = self.ln1(x)
        x = torch.tanh(self.fc2(x))
        lstm_out, hidden = self.lstm(x, hidden)
        logits = self.policy_head(lstm_out)
        values = self.value_head(lstm_out).squeeze(-1)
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
    obs: np.ndarray  # augmented obs (78-dim)
    action: int
    reward: float  # env reward (before shaping)
    shaped_r: float  # total reward = env + shaping
    done: bool
    log_prob: float
    value: float


class PPOBuffer:
    def __init__(self):
        self.clear()

    def add(self, t: Trajectory):
        self.states.append(t.obs)
        self.actions.append(t.action)
        self.rewards.append(t.shaped_r)  # train on shaped rewards
        self.raw_rewards.append(t.reward)  # log env rewards separately
        self.dones.append(t.done)
        self.log_probs.append(t.log_prob)
        self.values.append(t.value)

    def compute_advantages(
        self, gamma: float, lam: float, last_value: float, ret_stats: RunningStats
    ):
        """
        GAE with return normalisation.

        GAE:  A_t = δ_t + γλ·δ_{t+1} + ...
            δ_t = r_t + γ·V(s_{t+1})·(1-done) − V(s_t)

        Returns G_t are updated into ret_stats before normalisation so
        the value head sees consistently scaled targets.
        """
        rewards = np.array(self.rewards, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values + [last_value], dtype=np.float32)

        adv, gae = [], 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            adv.insert(0, gae)

        self.advantages = np.array(adv, dtype=np.float32)
        raw_returns = self.advantages + np.array(self.values, dtype=np.float32)

        # Update running stats and normalise returns for value loss
        for r in raw_returns:
            ret_stats.update(float(r))
        self.returns = ret_stats.normalise(raw_returns)

    def clear(self):
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.raw_rewards: List[float] = []
        self.dones: List[bool] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.advantages = np.array([])
        self.returns = np.array([])


# =============================================================================
# REWARD SHAPING  (difficulty=3 specific)
# =============================================================================
class RewardShaper:
    """
    Auxiliary reward signals to guide exploration at difficulty=3.

    BEFORE attachment (enable_push=False):
    1. Distance shaping:   φ(s) = -dist(bot, box) / arena_size
        reward += γ·φ(s') − φ(s)   [potential-based → policy-invariant]
    2. Angle alignment:    reward += align_coef · cos(angle_to_box)
        Encourages robot to face the box even during blink periods.

    AFTER attachment (enable_push=True):
    3. Corner progress:    reward += corner_coef · Δ(dist_to_nearest_corner)
        Encourages pushing toward a corner for the +2000 bonus.

    All coefficients are small so shaping doesn't overwhelm the env reward.
    """

    def __init__(
        self,
        arena_size: int,
        scaling_factor: int,
        dist_coef: float = 0.5,
        align_coef: float = 0.3,
        corner_coef: float = 1.0,
    ):
        self.arena = arena_size
        self.dist_coef = dist_coef
        self.align_coef = align_coef
        self.corner_coef = corner_coef
        margin = 10 + 12 * scaling_factor // 2
        self.corners = [
            (margin, margin),
            (arena_size - margin, margin),
            (margin, arena_size - margin),
            (arena_size - margin, arena_size - margin),
        ]
        self._prev_dist = None
        self._prev_corner_dist = None

    def reset(self, env):
        bx, by = env.bot_center_x, env.bot_center_y
        ox, oy = env.box_center_x, env.box_center_y
        self._prev_dist = math.hypot(bx - ox, by - oy)
        self._prev_corner_dist = self._nearest_corner_dist(ox, oy)

    def _nearest_corner_dist(self, x: float, y: float) -> float:
        return min(math.hypot(x - cx, y - cy) for cx, cy in self.corners)

    def shape(self, env, env_reward: float) -> Tuple[float, float]:
        """
        Returns (shaped_reward, shaping_component_only).
        shaped_reward = env_reward + shaping.
        """
        shaping = 0.0
        bx, by = env.bot_center_x, env.bot_center_y
        ox, oy = env.box_center_x, env.box_center_y

        if not env.enable_push:
            # 1. Distance potential shaping
            cur_dist = math.hypot(bx - ox, by - oy)
            if self._prev_dist is not None:
                shaping += self.dist_coef * (self._prev_dist - cur_dist) / self.arena
            self._prev_dist = cur_dist

            # 2. Angle alignment toward box
            angle_to_box = math.atan2(oy - by, ox - bx)
            facing_rad = math.radians(env.facing_angle)
            cos_align = math.cos(angle_to_box - facing_rad)
            shaping += self.align_coef * max(0.0, cos_align) * 0.1

        else:
            # 3. Push box toward nearest corner
            cur_cd = self._nearest_corner_dist(ox, oy)
            if self._prev_corner_dist is not None:
                shaping += (
                    self.corner_coef * (self._prev_corner_dist - cur_cd) / self.arena
                )
            self._prev_corner_dist = cur_cd

        return env_reward + shaping, shaping


# =============================================================================
# ADVANCED PPO AGENT
# =============================================================================
class PPO:
    """
    Improvements over base PPO:

    1. Dual-clip PPO (Ye et al., 2020)
    Standard clip:
        L = min( r·A,  clip(r, 1-ε, 1+ε)·A )
    Dual-clip adds lower floor c when A < 0:
        L = max( min(r·A, clip(r,1-ε,1+ε)·A),  c·A )
    Prevents very large negative-ratio updates from collapsing entropy.

    2. Adaptive entropy coefficient
    High entropy early (exploration) → decays to low entropy (exploitation).
    Scheduled linearly over ent_decay_eps episodes.

    3. Return normalisation via RunningStats
    Value targets are normalised online using Welford's running stats,
    preventing the +2000 success bonus from dominating the value loss
    on the rare episodes where the agent succeeds.

    4. LR warmup
    Linear warmup from 0 → lr over warmup_eps episodes prevents the
    first few noisy gradient steps from pushing the policy into a bad region.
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
        self.dual_clip_c = args.dual_clip_c
        self.vf_coef = args.value_coef
        self.update_epochs = args.update_epochs
        self.max_grad_norm = args.max_grad_norm

        # Entropy schedule
        self.ent_start = args.entropy_start
        self.ent_end = args.entropy_end
        self.ent_decay_eps = args.entropy_decay_eps
        self.current_ep = 0

        # LR warmup
        self.lr = args.lr
        self.warmup_eps = args.warmup_eps

        self.buffer = PPOBuffer()
        self.action_hist = ActionHistory()
        self.ret_stats = RunningStats()
        self.best_reward = -np.inf

    @property
    def ent_coef(self) -> float:
        """Linearly decayed entropy coefficient."""
        frac = min(1.0, self.current_ep / max(1, self.ent_decay_eps))
        return self.ent_start + frac * (self.ent_end - self.ent_start)

    def _set_lr(self, ep: int):
        """Linear LR warmup."""
        if ep < self.warmup_eps:
            lr = self.lr * (ep + 1) / self.warmup_eps
        else:
            lr = self.lr
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    # ── Inference ─────────────────────────────────────────────────────────────
    def act(self, obs_aug: np.ndarray, hidden):
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            logits, value, hidden = self.policy(obs_t, hidden)
            dist = torch.distributions.Categorical(F.softmax(logits.squeeze(0), dim=-1))
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item(), hidden

    # ── Update ────────────────────────────────────────────────────────────────
    def update(self, last_value: float) -> dict:
        self.current_ep += 1
        self._set_lr(self.current_ep)

        self.buffer.compute_advantages(self.gamma, self.lam, last_value, self.ret_stats)

        # Normalise advantages
        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        states = torch.FloatTensor(np.stack(self.buffer.states)).unsqueeze(1)
        actions = torch.LongTensor(self.buffer.actions)
        old_lp = torch.FloatTensor(self.buffer.log_probs)
        returns = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)

        metrics = {}
        for _ in range(self.update_epochs):
            hidden = self.policy.init_hidden(batch_size=len(states))
            logits, values, _ = self.policy(states, hidden)
            logits = logits.squeeze(1)
            values = values.squeeze(1)

            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            new_lp = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp)

            # ── Dual-clip surrogate loss ──────────────────────────────────
            # Standard PPO clip
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            clipped = torch.min(surr1, surr2)

            # Dual-clip lower floor for negative advantages
            # When A < 0, we additionally floor at c·A (c=3 by default)
            # This prevents the policy from making very large moves
            # on negatively-advantaged actions (which collapses entropy).
            dual_floor = self.dual_clip_c * advantages
            policy_loss_per = torch.where(
                advantages < 0,
                torch.max(clipped, dual_floor),
                clipped,
            )
            policy_loss = -policy_loss_per.mean()

            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        metrics = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "ent_coef": self.ent_coef,
            "ratio_mean": ratio.mean().item(),
        }

        self.buffer.clear()
        return metrics

    # ── Checkpoint ────────────────────────────────────────────────────────────
    def save(self, path: str):
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "optimizer": self.optimizer.state_dict(),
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
        self.policy.load_state_dict(ck["policy"])
        self.optimizer.load_state_dict(ck["optimizer"])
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

    agent = PPO(args)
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

    rewards = []
    raw_rewards = []
    best_avg = -np.inf

    print("\n" + "=" * 68)
    print("  Advanced PPO + LSTM  |  OBELIX  |  difficulty=" + str(args.difficulty))
    print("=" * 68)
    print(
        f"  Input dim      : {INPUT_DIM}  (18 obs + {HIST_DIM} action-hist, N_PREV={N_PREV})"
    )
    print(f"  Hidden size    : {args.hidden_size}")
    print(f"  Clip ratio     : {args.clip_ratio}  (dual-clip c={args.dual_clip_c})")
    print(
        f"  Entropy        : {args.entropy_start} → {args.entropy_end} over {args.entropy_decay_eps} eps"
    )
    print(f"  Update epochs  : {args.update_epochs}")
    print(f"  Reward shaping : {'OFF' if args.no_shaping else 'ON'}")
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
        hidden = agent.policy.init_hidden()
        agent.action_hist.reset()
        if shaper:
            shaper.reset(env)

        obs_aug = agent.action_hist.augment(obs)
        ep_reward = 0.0
        ep_raw = 0.0
        ep_shaping = 0.0

        # ── Collect one episode ────────────────────────────────────────────
        for _ in range(args.max_steps):
            action, log_prob, value, hidden = agent.act(obs_aug, hidden)
            next_obs, env_reward, done = env.step(ACTIONS[action], render=args.render)

            # Reward shaping
            if shaper:
                total_reward, shaping = shaper.shape(env, env_reward)
            else:
                total_reward, shaping = env_reward, 0.0

            agent.action_hist.push(action)
            next_obs_aug = agent.action_hist.augment(next_obs)

            agent.buffer.add(
                Trajectory(
                    obs_aug, action, env_reward, total_reward, done, log_prob, value
                )
            )

            obs_aug = next_obs_aug
            ep_reward += total_reward
            ep_raw += env_reward
            ep_shaping += shaping

            if done:
                break

        # ── Bootstrap ─────────────────────────────────────────────────────
        obs_t = torch.FloatTensor(obs_aug).view(1, 1, -1)
        with torch.no_grad():
            _, last_val, _ = agent.policy(obs_t, hidden)
        last_value = 0.0 if done else last_val.item()

        # ── Update ────────────────────────────────────────────────────────
        metrics = agent.update(last_value)
        rewards.append(ep_reward)
        raw_rewards.append(ep_raw)

        # ── Save best (based on raw env reward) ───────────────────────────
        avg100 = np.mean(raw_rewards[-100:])
        if avg100 > best_avg and len(raw_rewards) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "ppo_adv_best.pth"))

        # ── Log ───────────────────────────────────────────────────────────
        if ep % args.log_every == 0:
            avg10 = np.mean(raw_rewards[-10:])
            avg100_r = np.mean(raw_rewards[-100:])
            print(
                f"Ep {ep:5d} | "
                f"Raw: {ep_raw:8.1f} | "
                f"Shp: {ep_shaping:6.2f} | "
                f"Avg10: {avg10:7.2f} | "
                f"Avg100: {avg100_r:7.2f} | "
                f"π: {metrics['policy_loss']:6.3f} | "
                f"V: {metrics['value_loss']:5.3f} | "
                f"H: {metrics['entropy']:.3f} | "
                f"ent_c: {metrics['ent_coef']:.4f}"
            )

    agent.save(os.path.join(args.save_dir, "ppo_adv_final.pth"))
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

    agent = PPO(args)
    model_path = os.path.join(args.save_dir, f"ppo_adv_{args.eval}.pth")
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
    p = argparse.ArgumentParser(
        description="Advanced PPO + LSTM for OBELIX difficulty=3"
    )

    # Required
    p.add_argument("--obelix_py", type=str, required=True)

    # Mode
    p.add_argument("--eval", type=str, default=None, help="'best' or 'final'")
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

    # PPO hyperparameters
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_ratio", type=float, default=0.2)
    p.add_argument("--dual_clip_c", type=float, default=3.0)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--update_epochs", type=int, default=6)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    # Entropy schedule
    p.add_argument("--entropy_start", type=float, default=0.08)
    p.add_argument("--entropy_end", type=float, default=0.01)
    p.add_argument("--entropy_decay_eps", type=int, default=2000)

    # LR warmup
    p.add_argument("--warmup_eps", type=int, default=100)

    # Reward shaping
    p.add_argument(
        "--no_shaping",
        action="store_true",
        help="Disable reward shaping (use raw env rewards only)",
    )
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
