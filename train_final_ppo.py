"""
Vanilla PPO + MLP  |  OBELIX  |  1000-episode optimised
========================================================
No LSTM. No GRU. Just a deep MLP + PPO.
Memory comes entirely from stacked observations (16 frames).

INPUT = 327 dims:
  16 stacked obs  → 288
  4 action hist   →  20
  obs delta       →  18
  step feature    →   1

Run:
  python ppo_vanilla.py --obelix_py path/to/obelix.py
  python ppo_vanilla.py --obelix_py path/to/obelix.py --eval best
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

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = 5
OBS_DIM = 18

OBS_STACK = 16  # 16 × 18 = 288  (replaces recurrent memory)
N_PREV = 4  #  4 ×  5 =  20

STACK_DIM = OBS_STACK * OBS_DIM  # 288
HIST_DIM = N_PREV * ACTION_DIM  #  20
DELTA_DIM = OBS_DIM  #  18
STEP_DIM = 1  #   1
INPUT_DIM = STACK_DIM + HIST_DIM + DELTA_DIM + STEP_DIM  # 327

CURR_MAX_EPS = {1: 250, 2: 350}
CURR_THRESH = {1: -400.0, 2: -700.0}


# ─────────────────────────────────────────────────────────────────────────────
# RUNNING STATS
# ─────────────────────────────────────────────────────────────────────────────
class RunningStats:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.M2 += d * (x - self.mean)

    @property
    def std(self):
        return math.sqrt(self.M2 / max(1, self.n - 1) + 1e-8)

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + 1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL ENCODER  (all memory via stacking — no RNN needed)
# ─────────────────────────────────────────────────────────────────────────────
class TemporalEncoder:
    def __init__(self, max_steps: int = 1000):
        self.max_steps = max_steps
        _z = np.zeros(OBS_DIM, dtype=np.float32)
        self.obs_buf = deque([_z.copy()] * OBS_STACK, maxlen=OBS_STACK)
        self.act_buf = deque([0] * N_PREV, maxlen=N_PREV)
        self.prev_obs = _z.copy()
        self.step_count = 0

    def reset(self, first_obs: np.ndarray | None = None):
        z = (
            np.zeros(OBS_DIM, dtype=np.float32)
            if first_obs is None
            else first_obs.astype(np.float32)
        )
        self.obs_buf = deque([z.copy()] * OBS_STACK, maxlen=OBS_STACK)
        self.act_buf = deque([0] * N_PREV, maxlen=N_PREV)
        self.prev_obs = z.copy()
        self.step_count = 0

    def push_obs(self, obs: np.ndarray):
        self.prev_obs = self.obs_buf[-1].copy()
        self.obs_buf.append(obs.astype(np.float32))
        self.step_count += 1

    def push_action(self, a: int):
        self.act_buf.append(a)

    def encode(self) -> np.ndarray:
        stack = np.concatenate(list(self.obs_buf))  # 288
        hist = np.zeros(HIST_DIM, dtype=np.float32)  #  20
        for i, a in enumerate(self.act_buf):
            hist[i * ACTION_DIM + a] = 1.0
        delta = self.obs_buf[-1] - self.prev_obs  #  18
        step_feat = np.array(
            [min(1.0, self.step_count / self.max_steps)], dtype=np.float32
        )  #   1
        return np.concatenate([stack, hist, delta, step_feat])  # 327


# ─────────────────────────────────────────────────────────────────────────────
# NETWORK  — pure MLP, no recurrence
# ─────────────────────────────────────────────────────────────────────────────
class MLPPolicy(nn.Module):
    """
    327 → LN → 512 → ELU → 512 → ELU → 256 → ELU
        ├→ policy_head: 256 → 5
        └→ value_tower: 256 → 128 → ELU → 1

    Wide enough to process 327-dim input.
    Separate value tower prevents policy/value interference.
    ELU avoids dying-ReLU on sparse reward gradients.
    """

    def __init__(self, hidden_size: int = 256):
        super().__init__()

        self.shared = nn.Sequential(
            nn.LayerNorm(INPUT_DIM),
            nn.Linear(INPUT_DIM, 512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.ELU(),
            nn.Linear(512, hidden_size),
            nn.ELU(),
        )

        # Policy head — small init → near-uniform at start
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)

        # Separate value tower
        self.value_tower = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        # override heads
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_tower[-1].weight, gain=1.0)

    def forward(self, x: torch.Tensor):
        """
        x      : (batch, INPUT_DIM)
        returns: logits (batch, 5),  values (batch,)
        """
        feat = self.shared(x)
        logits = self.policy_head(feat)
        values = self.value_tower(feat).squeeze(-1)
        return logits, values


# ─────────────────────────────────────────────────────────────────────────────
# PPO BUFFER
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Trajectory:
    obs: np.ndarray
    action: int
    reward: float  # shaped reward for training
    raw_r: float  # raw env reward for logging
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
        self.raw_rewards.append(t.raw_r)
        self.dones.append(t.done)
        self.log_probs.append(t.log_prob)
        self.values.append(t.value)

    def compute_advantages(
        self, gamma: float, lam: float, last_value: float, ret_stats: RunningStats
    ):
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

        for r in raw_returns:
            ret_stats.update(float(r))
        self.returns = ret_stats.normalise(raw_returns)

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.raw_rewards = []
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
        self.policy = MLPPolicy(hidden_size=args.hidden_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=args.lr, eps=1e-5)

        self.gamma = args.gamma
        self.lam = args.gae_lambda
        self.clip = args.clip_ratio
        self.vf_coef = args.value_coef
        self.max_grad_norm = args.max_grad_norm
        self.update_epochs = args.update_epochs

        # Entropy: linear decay over training
        self.ent_start = args.entropy_start
        self.ent_end = args.entropy_end
        self.ent_decay_eps = args.entropy_decay_eps
        self.current_ep = 0

        # LR warmup
        self.base_lr = args.lr
        self.warmup_eps = args.warmup_eps

        self.buffer = PPOBuffer()
        self.enc = TemporalEncoder(max_steps=args.max_steps)
        self.ret_stats = RunningStats()
        self.best_reward = -np.inf

    # ── entropy schedule ─────────────────────────────────────────────────
    @property
    def ent_coef(self) -> float:
        frac = min(1.0, self.current_ep / max(1, self.ent_decay_eps))
        return self.ent_start + frac * (self.ent_end - self.ent_start)

    # ── LR warmup ────────────────────────────────────────────────────────
    def _update_lr(self):
        if self.current_ep < self.warmup_eps:
            lr = self.base_lr * (self.current_ep + 1) / self.warmup_eps
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

    # ── action selection (no hidden state needed) ─────────────────────────
    def act(self, obs_aug: np.ndarray, deterministic: bool = False):
        x = torch.FloatTensor(obs_aug).unsqueeze(0)  # (1, 327)
        with torch.no_grad():
            logits, value = self.policy(x)
            dist = torch.distributions.Categorical(logits=logits)
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return (
            int(action.item()),
            float(dist.log_prob(action).item()),
            float(value.item()),
        )

    # ── PPO update ────────────────────────────────────────────────────────
    def update(self, last_value: float) -> dict:
        self.current_ep += 1
        self._update_lr()

        self.buffer.compute_advantages(self.gamma, self.lam, last_value, self.ret_stats)

        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        states = torch.FloatTensor(np.stack(self.buffer.states))
        actions = torch.LongTensor(self.buffer.actions)
        old_lp = torch.FloatTensor(self.buffer.log_probs)
        returns = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)

        for _ in range(self.update_epochs):
            logits, values = self.policy(states)

            dist = torch.distributions.Categorical(logits=logits)
            new_lp = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(values, returns)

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
            "ent_coef": self.ent_coef,
        }

    # ── checkpoint ───────────────────────────────────────────────────────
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
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(ck["policy"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_reward = ck.get("best_reward", -np.inf)
        self.ret_stats.n = ck.get("ret_stats_n", 0)
        self.ret_stats.mean = ck.get("ret_stats_mean", 0.0)
        self.ret_stats.M2 = ck.get("ret_stats_M2", 0.0)
        print(f"  [loaded] {path}  (best={self.best_reward:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    os.makedirs(args.save_dir, exist_ok=True)
    agent = PPO(args)

    # Curriculum state
    difficulty = 1 if args.curriculum else args.difficulty
    diff_ep = 0  # episodes spent on current difficulty
    diff_rews = []  # rewards for current difficulty window
    all_rewards = []

    print("\n" + "=" * 62)
    print(f"  Vanilla PPO + MLP  |  INPUT={INPUT_DIM}  |  curriculum={args.curriculum}")
    print("=" * 62)
    print(f"  obs_stack={OBS_STACK}  n_prev={N_PREV}  hidden={args.hidden_size}")
    print(f"  lr={args.lr}  gamma={args.gamma}  clip={args.clip_ratio}")
    print(
        f"  entropy {args.entropy_start}→{args.entropy_end} over {args.entropy_decay_eps} eps"
    )
    print("=" * 62 + "\n")

    best_avg = -np.inf

    for ep in range(args.episodes):

        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=difficulty,
        )

        obs = env.reset()
        agent.enc.reset(obs)
        ep_raw = 0.0
        done = False

        for _ in range(args.max_steps):
            obs_aug = agent.enc.encode()
            action, log_prob, value = agent.act(obs_aug)

            next_obs, raw_r, done = env.step(ACTIONS[action], render=args.render)

            agent.buffer.add(
                Trajectory(
                    obs=obs_aug,
                    action=action,
                    reward=raw_r,
                    raw_r=raw_r,
                    done=done,
                    log_prob=log_prob,
                    value=value,
                )
            )

            agent.enc.push_action(action)
            agent.enc.push_obs(next_obs)
            ep_raw += raw_r
            if done:
                break

        # bootstrap
        last_value = 0.0
        if not done:
            obs_aug = agent.enc.encode()
            _, _, last_value = agent.act(obs_aug)

        metrics = agent.update(last_value)

        all_rewards.append(ep_raw)
        diff_rews.append(ep_raw)
        diff_ep += 1

        avg50 = float(np.mean(diff_rews[-50:]))
        avg100 = float(np.mean(all_rewards[-100:]))

        # ── periodic save every 100 eps ──────────────────────────────────
        if ep % 100 == 0 and ep > 0:
            agent.save(os.path.join(args.save_dir, f"ppo_ep{ep}.pth"))

        # ── best model save ───────────────────────────────────────────────
        if avg100 > best_avg and len(all_rewards) >= 10:
            best_avg = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "ppo_best.pth"))

        # ── curriculum promotion ──────────────────────────────────────────
        if args.curriculum and difficulty < 3:
            thresh = CURR_THRESH[difficulty]
            max_eps = CURR_MAX_EPS[difficulty]
            promote = (avg50 > thresh and len(diff_rews) >= 50) or diff_ep >= max_eps
            if promote:
                print(
                    f"\n  ★ diff {difficulty} → {difficulty+1}"
                    f"  (ep={ep}  avg50={avg50:.1f})\n"
                )
                difficulty += 1
                diff_ep = 0
                diff_rews = []
                agent.save(
                    os.path.join(args.save_dir, f"ppo_diff{difficulty-1}_done.pth")
                )

        # ── log ───────────────────────────────────────────────────────────
        if ep % args.log_every == 0:
            print(
                f"Ep {ep:4d} | D{difficulty} | "
                f"R {ep_raw:8.1f} | "
                f"Avg50 {avg50:8.1f} | "
                f"Avg100 {avg100:8.1f} | "
                f"pi {metrics['policy_loss']:6.3f} | "
                f"V {metrics['value_loss']:6.3f} | "
                f"H {metrics['entropy']:.3f} | "
                f"ent {metrics['ent_coef']:.4f}"
            )

    agent.save(os.path.join(args.save_dir, "ppo_final.pth"))
    print(f"\nBest avg100 = {best_avg:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location("obelix", args.obelix_py)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = PPO(args)
    agent.load(os.path.join(args.save_dir, f"ppo_{args.eval}.pth"))
    agent.policy.eval()

    all_rewards = []
    print(f"\n--- Eval: ppo_{args.eval}.pth | diff={args.difficulty} ---")

    for ep in range(args.eval_episodes):
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
        )
        obs = env.reset()
        agent.enc.reset(obs)
        ep_r = 0.0

        for step in range(args.max_steps):
            obs_aug = agent.enc.encode()
            action, _, _ = agent.act(obs_aug, deterministic=True)
            next_obs, r, done = env.step(ACTIONS[action], render=True)
            agent.enc.push_action(action)
            agent.enc.push_obs(next_obs)
            ep_r += r
            if done:
                break

        all_rewards.append(ep_r)
        print(f"  Ep {ep+1:2d} | reward {ep_r:8.1f} | steps {step+1}")

    print(f"\n  Mean : {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"  Best : {max(all_rewards):.2f}   Worst: {min(all_rewards):.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# SUBMISSION TEMPLATE  (auto-generated, no RNN state needed)
# ─────────────────────────────────────────────────────────────────────────────
SUBMISSION_TEMPLATE = f"""\
import os, math
import numpy as np
from collections import deque

ACTIONS    = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = 5
OBS_DIM    = 18
OBS_STACK  = {OBS_STACK}
N_PREV     = {N_PREV}
STACK_DIM  = OBS_STACK * OBS_DIM
HIST_DIM   = N_PREV * ACTION_DIM
DELTA_DIM  = OBS_DIM
INPUT_DIM  = STACK_DIM + HIST_DIM + DELTA_DIM + 1   # {INPUT_DIM}
HIDDEN     = 256

_MODEL   = None
_obs_buf = None
_act_buf = None
_prev    = None
_step    = 0
_last_obs = None

def _load_once():
    global _MODEL
    if _MODEL is not None: return
    import torch, torch.nn as nn
    class MLPPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Sequential(
                nn.LayerNorm(INPUT_DIM),
                nn.Linear(INPUT_DIM, 512), nn.ELU(),
                nn.Linear(512, 512),       nn.ELU(),
                nn.Linear(512, HIDDEN),    nn.ELU(),
            )
            self.policy_head = nn.Linear(HIDDEN, ACTION_DIM)
            self.value_tower = nn.Sequential(
                nn.Linear(HIDDEN, 128), nn.ELU(), nn.Linear(128, 1))
        def forward(self, x):
            f = self.shared(x)
            return self.policy_head(f), self.value_tower(f).squeeze(-1)
    here = os.path.dirname(os.path.abspath(__file__))
    for p in [os.path.join(here,"ppo_best.pth"), "/kaggle/working/ppo_best.pth"]:
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m  = MLPPolicy()
            m.load_state_dict(ck["policy"])
            m.eval()
            _MODEL = m
            return
    raise FileNotFoundError("ppo_best.pth not found")

def _reset(first_obs):
    global _obs_buf, _act_buf, _prev, _step
    _obs_buf = deque([first_obs.astype("f4").copy()] * OBS_STACK, maxlen=OBS_STACK)
    _act_buf = deque([0] * N_PREV, maxlen=N_PREV)
    _prev    = first_obs.astype("f4").copy()
    _step    = 0

def _encode():
    stack     = np.concatenate(list(_obs_buf))
    hist      = np.zeros(HIST_DIM, dtype="f4")
    for i,a in enumerate(_act_buf): hist[i*ACTION_DIM+a] = 1.0
    delta     = _obs_buf[-1] - _prev
    step_feat = np.array([min(1.0, _step / 1000.0)], dtype="f4")
    return np.concatenate([stack, hist, delta, step_feat])

def _is_new_ep(obs):
    global _last_obs
    new = _last_obs is None or np.sum(np.abs(obs - _last_obs)) > 10
    _last_obs = obs.copy()
    return new

def policy(obs, rng):
    global _step
    import torch
    _load_once()
    if _obs_buf is None or _is_new_ep(obs):
        _reset(obs)
    _obs_buf.append(obs.astype("f4"))
    x = torch.FloatTensor(_encode()).unsqueeze(0)
    with torch.no_grad():
        logits, _ = _MODEL(x)
    idx = int(logits.argmax(dim=-1).item())
    _prev_ref = _obs_buf[-2].copy() if len(_obs_buf) >= 2 else obs.astype("f4")
    _act_buf.append(idx)
    _step += 1
    return ACTIONS[idx]
"""


def export_submission(save_dir: str):
    path = os.path.join(save_dir, "agent_template.py")
    with open(path, "w") as f:
        f.write(SUBMISSION_TEMPLATE)
    print(f"  [exported] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Vanilla PPO + MLP for OBELIX")

    p.add_argument("--obelix_py", type=str, required=True)
    p.add_argument("--eval", type=str, default=None, help="'best' or 'final'")
    p.add_argument("--eval_episodes", type=int, default=10)

    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--arena_size", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--scaling_factor", type=int, default=2)
    p.add_argument("--difficulty", type=int, default=3)
    p.add_argument("--render", action="store_true")
    p.add_argument("--curriculum", action="store_true")

    p.add_argument("--hidden_size", type=int, default=256)

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_ratio", type=float, default=0.15)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--update_epochs", type=int, default=6)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    p.add_argument("--entropy_start", type=float, default=0.10)
    p.add_argument("--entropy_end", type=float, default=0.01)
    p.add_argument("--entropy_decay_eps", type=int, default=800)
    p.add_argument("--warmup_eps", type=int, default=50)

    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_dir", type=str, default=".")

    args = p.parse_args()

    if args.eval:
        evaluate(args)
    else:
        train(args)
        export_submission(args.save_dir)


if __name__ == "__main__":
    main()
