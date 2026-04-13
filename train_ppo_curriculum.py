"""
Vanilla PPO + MLP  |  OBELIX  |  Fixed Curriculum
==================================================
No LSTM. No GRU. Just a deep MLP + PPO.
Memory comes entirely from stacked observations (16 frames).

INPUT = 327 dims:
  16 stacked obs  → 288
  4 action hist   →  20
  obs delta       →  18
  step feature    →   1

Curriculum (fixed episode budget):
  Phase 1 : difficulty 1  →  300 episodes
  Phase 2 : difficulty 2  →  200 episodes
  Phase 3 : difficulty 3  →  500 episodes  (default, override with --phase3_eps)

Total default = 1000 episodes

Run:
  python ppo_curriculum.py --obelix_py path/to/obelix.py
  python ppo_curriculum.py --obelix_py path/to/obelix.py --render
  python ppo_curriculum.py --obelix_py path/to/obelix.py --eval best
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
ACTIONS    = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = 5
OBS_DIM    = 18

OBS_STACK  = 16   # 16 × 18 = 288  (replaces recurrent memory)
N_PREV     = 4    #  4 ×  5 =  20

STACK_DIM  = OBS_STACK * OBS_DIM    # 288
HIST_DIM   = N_PREV   * ACTION_DIM  #  20
DELTA_DIM  = OBS_DIM                #  18
STEP_DIM   = 1                      #   1
INPUT_DIM  = STACK_DIM + HIST_DIM + DELTA_DIM + STEP_DIM  # 327

DEFAULT_PHASE1 = 300
DEFAULT_PHASE2 = 200
DEFAULT_PHASE3 = 500


# ─────────────────────────────────────────────────────────────────────────────
# RUNNING STATS  (for return normalisation)
# ─────────────────────────────────────────────────────────────────────────────
class RunningStats:
    def __init__(self):
        self.n = 0; self.mean = 0.0; self.M2 = 0.0

    def update(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.M2   += d * (x - self.mean)

    @property
    def std(self):
        return math.sqrt(self.M2 / max(1, self.n - 1) + 1e-8)

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + 1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL ENCODER  (all memory via stacking — no RNN needed)
# ─────────────────────────────────────────────────────────────────────────────
class TemporalEncoder:
    """
    Builds a 327-dim feature vector from raw observations:
      - obs_stack : last 16 observations concatenated (288)
      - act_hist  : last 4 actions as one-hot           (20)
      - delta     : obs[t] - obs[t-1]                   (18)
      - step_feat : normalised step count               ( 1)

    This gives the MLP implicit temporal memory without any RNN.
    """

    def __init__(self, max_steps: int = 1000):
        self.max_steps = max_steps
        _z = np.zeros(OBS_DIM, dtype=np.float32)
        self.obs_buf    = deque([_z.copy()] * OBS_STACK, maxlen=OBS_STACK)
        self.act_buf    = deque([0] * N_PREV,            maxlen=N_PREV)
        self.prev_obs   = _z.copy()
        self.step_count = 0

    def reset(self, first_obs: np.ndarray | None = None):
        z = (np.zeros(OBS_DIM, dtype=np.float32)
             if first_obs is None else first_obs.astype(np.float32))
        self.obs_buf    = deque([z.copy()] * OBS_STACK, maxlen=OBS_STACK)
        self.act_buf    = deque([0] * N_PREV,           maxlen=N_PREV)
        self.prev_obs   = z.copy()
        self.step_count = 0

    def push_obs(self, obs: np.ndarray):
        self.prev_obs = self.obs_buf[-1].copy()
        self.obs_buf.append(obs.astype(np.float32))
        self.step_count += 1

    def push_action(self, a: int):
        self.act_buf.append(a)

    def encode(self) -> np.ndarray:
        stack     = np.concatenate(list(self.obs_buf))           # 288
        hist      = np.zeros(HIST_DIM, dtype=np.float32)         #  20
        for i, a in enumerate(self.act_buf):
            hist[i * ACTION_DIM + a] = 1.0
        delta     = self.obs_buf[-1] - self.prev_obs             #  18
        step_feat = np.array(
            [min(1.0, self.step_count / self.max_steps)],
            dtype=np.float32)                                     #   1
        return np.concatenate([stack, hist, delta, step_feat])   # 327


# ─────────────────────────────────────────────────────────────────────────────
# NETWORK  — pure MLP, no recurrence
# ─────────────────────────────────────────────────────────────────────────────
class MLPPolicy(nn.Module):
    """
    327 → LN → 512 → ELU → 512 → ELU → 256 → ELU
        ├→ policy_head : 256 → 5
        └→ value_tower : 256 → 128 → ELU → 1

    Why this design:
      - LayerNorm on input stabilises training with mixed-scale features
      - ELU avoids dying-ReLU on sparse reward gradients
      - Separate value tower stops policy/value interference
      - Small init on policy_head → near-uniform distribution at episode 1
    """

    def __init__(self, hidden_size: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(INPUT_DIM),
            nn.Linear(INPUT_DIM, 512), nn.ELU(),
            nn.Linear(512, 512),       nn.ELU(),
            nn.Linear(512, hidden_size), nn.ELU(),
        )
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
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
        nn.init.orthogonal_(self.policy_head.weight,     gain=0.01)
        nn.init.orthogonal_(self.value_tower[-1].weight, gain=1.0)

    def forward(self, x: torch.Tensor):
        feat   = self.shared(x)
        logits = self.policy_head(feat)
        values = self.value_tower(feat).squeeze(-1)
        return logits, values


# ─────────────────────────────────────────────────────────────────────────────
# PPO BUFFER
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Trajectory:
    obs      : np.ndarray
    action   : int
    reward   : float   # raw reward — never modified
    raw_r    : float
    done     : bool
    log_prob : float
    value    : float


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
        self, gamma: float, lam: float,
        last_value: float, ret_stats: RunningStats
    ):
        """
        GAE (Generalised Advantage Estimation):
            δ_t = r_t + γ·V(s_{t+1})·(1-done) − V(s_t)
            A_t = δ_t + (γλ)·δ_{t+1} + (γλ)²·δ_{t+2} + ...
        Computed backwards for O(T) efficiency.
        λ=0.95 balances bias/variance for episode-length ~300-1000 steps.
        """
        rewards = np.array(self.rewards, dtype=np.float32)
        dones   = np.array(self.dones,   dtype=np.float32)
        values  = np.array(self.values + [last_value], dtype=np.float32)

        adv, gae = [], 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae   = delta + gamma * lam * (1 - dones[t]) * gae
            adv.insert(0, gae)

        self.advantages = np.array(adv, dtype=np.float32)
        raw_returns     = self.advantages + np.array(self.values, dtype=np.float32)
        for r in raw_returns:
            ret_stats.update(float(r))
        self.returns = ret_stats.normalise(raw_returns)

    def clear(self):
        self.states      = []
        self.actions     = []
        self.rewards     = []
        self.raw_rewards = []
        self.dones       = []
        self.log_probs   = []
        self.values      = []
        self.advantages  = np.array([])
        self.returns     = np.array([])


# ─────────────────────────────────────────────────────────────────────────────
# PPO AGENT
# ─────────────────────────────────────────────────────────────────────────────
class PPO:
    """
    Clipped surrogate objective:
        r(θ) = π_θ(a|s) / π_θ_old(a|s)
        L_CLIP = E[ min( r·A,  clip(r, 1-ε, 1+ε)·A ) ]

    When A>0 (good action): ratio clipped at 1+ε → can't be too greedy
    When A<0 (bad action):  ratio clipped at 1-ε → can't flee too fast
    This trust-region keeps updates stable across all 1000 episodes.
    """

    def __init__(self, args):
        self.policy    = MLPPolicy(hidden_size=args.hidden_size)
        self.optimizer = optim.Adam(
            self.policy.parameters(), lr=args.lr, eps=1e-5)

        self.gamma         = args.gamma
        self.lam           = args.gae_lambda
        self.clip          = args.clip_ratio
        self.vf_coef       = args.value_coef
        self.max_grad_norm = args.max_grad_norm
        self.update_epochs = args.update_epochs

        # Entropy: linear decay so agent explores early, exploits late
        self.ent_start     = args.entropy_start
        self.ent_end       = args.entropy_end
        self.ent_decay_eps = args.entropy_decay_eps
        self.current_ep    = 0

        # LR warmup: ramp from 0 → base_lr over first warmup_eps episodes
        self.base_lr    = args.lr
        self.warmup_eps = args.warmup_eps

        self.buffer      = PPOBuffer()
        self.enc         = TemporalEncoder(max_steps=args.max_steps)
        self.ret_stats   = RunningStats()
        self.best_reward = -np.inf

    # ── Entropy schedule ──────────────────────────────────────────────────
    @property
    def ent_coef(self) -> float:
        frac = min(1.0, self.current_ep / max(1, self.ent_decay_eps))
        return self.ent_start + frac * (self.ent_end - self.ent_start)

    # ── LR warmup ─────────────────────────────────────────────────────────
    def _update_lr(self):
        if self.current_ep < self.warmup_eps:
            lr = self.base_lr * (self.current_ep + 1) / self.warmup_eps
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

    # ── Action selection ──────────────────────────────────────────────────
    def act(self, obs_aug: np.ndarray, deterministic: bool = False):
        x = torch.FloatTensor(obs_aug).unsqueeze(0)  # (1, 327)
        with torch.no_grad():
            logits, value = self.policy(x)
            dist   = torch.distributions.Categorical(logits=logits)
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        return (int(action.item()),
                float(dist.log_prob(action).item()),
                float(value.item()))

    # ── PPO update ────────────────────────────────────────────────────────
    def update(self, last_value: float) -> dict:
        self.current_ep += 1
        self._update_lr()

        self.buffer.compute_advantages(
            self.gamma, self.lam, last_value, self.ret_stats)

        adv = self.buffer.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        states     = torch.FloatTensor(np.stack(self.buffer.states))
        actions    = torch.LongTensor(self.buffer.actions)
        old_lp     = torch.FloatTensor(self.buffer.log_probs)
        returns    = torch.FloatTensor(self.buffer.returns)
        advantages = torch.FloatTensor(adv)

        for _ in range(self.update_epochs):
            logits, values = self.policy(states)
            dist    = torch.distributions.Categorical(logits=logits)
            new_lp  = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss  = F.mse_loss(values, returns)
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        self.buffer.clear()
        return {
            "policy_loss": policy_loss.item(),
            "value_loss" : value_loss.item(),
            "entropy"    : entropy.item(),
            "ent_coef"   : self.ent_coef,
        }

    # ── Checkpoints ───────────────────────────────────────────────────────
    def save(self, path: str):
        torch.save({
            "policy"         : self.policy.state_dict(),
            "optimizer"      : self.optimizer.state_dict(),
            "best_reward"    : self.best_reward,
            "ret_stats_n"    : self.ret_stats.n,
            "ret_stats_mean" : self.ret_stats.mean,
            "ret_stats_M2"   : self.ret_stats.M2,
        }, path)
        print(f"  [saved] {path}")

    def load(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.policy.load_state_dict(ck["policy"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.best_reward    = ck.get("best_reward",    -np.inf)
        self.ret_stats.n    = ck.get("ret_stats_n",    0)
        self.ret_stats.mean = ck.get("ret_stats_mean", 0.0)
        self.ret_stats.M2   = ck.get("ret_stats_M2",   0.0)
        print(f"  [loaded] {path}  (best={self.best_reward:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# CURRICULUM HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _get_difficulty(ep: int, p1: int, p2: int) -> int:
    if   ep < p1:       return 1
    elif ep < p1 + p2:  return 2
    else:               return 3

def _get_phase(ep: int, p1: int, p2: int) -> int:
    if   ep < p1:       return 1
    elif ep < p1 + p2:  return 2
    else:               return 3


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("obelix", args.obelix_py)
    mod  = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    os.makedirs(args.save_dir, exist_ok=True)
    agent = PPO(args)

    total_eps  = args.phase1_eps + args.phase2_eps + args.phase3_eps
    p1_end     = args.phase1_eps
    p2_end     = args.phase1_eps + args.phase2_eps

    all_rewards  = []
    phase_rews   = {1: [], 2: [], 3: []}
    best_avg100  = -np.inf   # tracks best avg100 for ppo_best.pth
    best_avg50   = -np.inf   # tracks best avg50  for ppo_best50.pth
    prev_phase   = 0

    # ── Header ────────────────────────────────────────────────────────────
    print("\\n" + "=" * 65)
    print("  Vanilla PPO + MLP  |  OBELIX  |  Fixed Curriculum")
    print("=" * 65)
    print(f"  Phase 1 : difficulty 1  →  ep   0 – {p1_end-1:3d}  ({args.phase1_eps} eps)")
    print(f"  Phase 2 : difficulty 2  →  ep {p1_end:3d} – {p2_end-1:3d}  ({args.phase2_eps} eps)")
    print(f"  Phase 3 : difficulty 3  →  ep {p2_end:3d} – {total_eps-1:3d}  ({args.phase3_eps} eps)")
    print(f"  Total   : {total_eps} episodes")
    print("=" * 65)
    print(f"  Input={INPUT_DIM}  stack={OBS_STACK}  n_prev={N_PREV}  hidden={args.hidden_size}")
    print(f"  lr={args.lr}  gamma={args.gamma}  clip={args.clip_ratio}")
    print(f"  entropy {args.entropy_start}→{args.entropy_end} over {args.entropy_decay_eps} eps")
    print(f"  Saves: ppo_best.pth  (best avg100)")
    print(f"         ppo_best50.pth (best avg50 within phase)")
    print("=" * 65 + "\\n")

    for ep in range(total_eps):

        difficulty = _get_difficulty(ep, args.phase1_eps, args.phase2_eps)
        phase      = _get_phase(ep,     args.phase1_eps, args.phase2_eps)

        # ── Phase transition ──────────────────────────────────────────────
        if phase != prev_phase:
            print(f"\\n{'━'*65}")
            print(f"  ★  PHASE {phase} START  |  difficulty={difficulty}"
                  f"  |  ep={ep}  |  {total_eps - ep} episodes remaining")
            print(f"{'━'*65}\\n")
            agent.save(os.path.join(
                args.save_dir, f"ppo_phase{phase}_start_ep{ep}.pth"))
            # reset best_avg50 per phase so each phase can win fairly
            best_avg50 = -np.inf
            prev_phase = phase

        # ── Collect episode ───────────────────────────────────────────────
        env = OBELIX(
            scaling_factor=args.scaling_factor,
            arena_size=args.arena_size,
            max_steps=args.max_steps,
            difficulty=difficulty,
        )

        obs    = env.reset()
        agent.enc.reset(obs)
        ep_raw = 0.0
        done   = False

        for _ in range(args.max_steps):
            obs_aug              = agent.enc.encode()
            action, lp, value    = agent.act(obs_aug)
            next_obs, raw_r, done = env.step(ACTIONS[action], render=args.render)

            agent.buffer.add(Trajectory(
                obs=obs_aug, action=action,
                reward=raw_r, raw_r=raw_r,
                done=done, log_prob=lp, value=value,
            ))

            agent.enc.push_action(action)
            agent.enc.push_obs(next_obs)
            ep_raw += raw_r
            if done:
                break

        # ── Bootstrap ─────────────────────────────────────────────────────
        last_value = 0.0
        if not done:
            obs_aug    = agent.enc.encode()
            _, _, last_value = agent.act(obs_aug)

        metrics = agent.update(last_value)

        all_rewards.append(ep_raw)
        phase_rews[phase].append(ep_raw)

        avg10   = float(np.mean(all_rewards[-10:]))
        avg50   = float(np.mean(all_rewards[-50:]))
        avg100  = float(np.mean(all_rewards[-100:]))

        # per-phase avg50 (window within phase only)
        ph_avg50 = float(np.mean(phase_rews[phase][-50:]))

        # ── Save best avg100 ──────────────────────────────────────────────
        if avg100 > best_avg100 and len(all_rewards) >= 10:
            best_avg100       = avg100
            agent.best_reward = avg100
            agent.save(os.path.join(args.save_dir, "ppo_best.pth"))

        # ── Save best avg50 (per phase) ───────────────────────────────────
        if ph_avg50 > best_avg50 and len(phase_rews[phase]) >= 10:
            best_avg50 = ph_avg50
            agent.save(os.path.join(args.save_dir, "ppo_best50.pth"))

        # ── Periodic checkpoint every 100 eps ────────────────────────────
        if ep % 100 == 0 and ep > 0:
            agent.save(os.path.join(args.save_dir, f"ppo_ep{ep}.pth"))

        # ── Log ───────────────────────────────────────────────────────────
        if ep % args.log_every == 0:
            if   phase == 1: ep_tag = f"P1/{args.phase1_eps}"
            elif phase == 2: ep_tag = f"P2/{args.phase2_eps}"
            else:            ep_tag = f"P3/{args.phase3_eps}"

            print(
                f"Ep {ep:5d} [{ep_tag}] D{difficulty} | "
                f"R: {ep_raw:8.1f} | "
                f"Avg10: {avg10:8.1f} | "
                f"Avg50: {avg50:8.1f} | "
                f"Avg100: {avg100:8.1f} | "
                f"π: {metrics['policy_loss']:6.3f} | "
                f"V: {metrics['value_loss']:5.3f} | "
                f"H: {metrics['entropy']:.3f} | "
                f"ent: {metrics['ent_coef']:.4f}"
            )

    # ── End of training ───────────────────────────────────────────────────
    agent.save(os.path.join(args.save_dir, "ppo_final.pth"))

    print("\\n" + "=" * 65)
    print(f"  Training complete")
    print(f"  Best avg100 (all time) = {best_avg100:.2f}  → ppo_best.pth")
    print(f"  Phase summaries:")
    for ph in [1, 2, 3]:
        if phase_rews[ph]:
            print(f"    Phase {ph} (D{ph}): "
                  f"mean={np.mean(phase_rews[ph]):.1f}  "
                  f"best={max(phase_rews[ph]):.1f}  "
                  f"last50={np.mean(phase_rews[ph][-50:]):.1f}")
    print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(args):
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("obelix", args.obelix_py)
    mod  = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = PPO(args)
    agent.load(os.path.join(args.save_dir, f"ppo_{args.eval}.pth"))
    agent.policy.eval()

    all_rewards = []
    print(f"\\n--- Eval: ppo_{args.eval}.pth | diff={args.difficulty} ---")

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
            obs_aug       = agent.enc.encode()
            action, _, _  = agent.act(obs_aug, deterministic=True)
            next_obs, r, done = env.step(ACTIONS[action], render=True)
            agent.enc.push_action(action)
            agent.enc.push_obs(next_obs)
            ep_r += r
            if done:
                break

        all_rewards.append(ep_r)
        print(f"  Ep {ep+1:2d} | reward {ep_r:8.1f} | steps {step+1}")

    print(f"\\n  Mean : {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"  Best : {max(all_rewards):.2f}   Worst: {min(all_rewards):.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# SUBMISSION TEMPLATE  (auto-generated at end of training)
# ─────────────────────────────────────────────────────────────────────────────
SUBMISSION_TEMPLATE = f"""\\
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

_MODEL    = None
_obs_buf  = None
_act_buf  = None
_prev     = None
_step     = 0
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
    for p in [os.path.join(here, "ppo_best.pth"),
              os.path.join(here, "ppo_best50.pth"),
              "/kaggle/working/ppo_best.pth"]:
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m  = MLPPolicy()
            m.load_state_dict(ck["policy"])
            m.eval()
            _MODEL = m
            return
    raise FileNotFoundError("No checkpoint found")

def _reset(first_obs):
    global _obs_buf, _act_buf, _prev, _step
    _obs_buf = deque([first_obs.astype("f4").copy()] * OBS_STACK, maxlen=OBS_STACK)
    _act_buf = deque([0] * N_PREV, maxlen=N_PREV)
    _prev    = first_obs.astype("f4").copy()
    _step    = 0

def _encode():
    stack     = np.concatenate(list(_obs_buf))
    hist      = np.zeros(HIST_DIM, dtype="f4")
    for i, a in enumerate(_act_buf): hist[i * ACTION_DIM + a] = 1.0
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
    p = argparse.ArgumentParser(
        description="Vanilla PPO + MLP | Fixed Curriculum | OBELIX")

    p.add_argument("--obelix_py",     type=str, required=True,
                   help="Path to obelix.py")
    p.add_argument("--eval",          type=str, default=None,
                   help="Evaluate saved model: 'best', 'best50', or 'final'")
    p.add_argument("--eval_episodes", type=int, default=10)

    # Environment
    p.add_argument("--arena_size",     type=int,   default=500)
    p.add_argument("--max_steps",      type=int,   default=1000)
    p.add_argument("--scaling_factor", type=int,   default=2)
    p.add_argument("--difficulty",     type=int,   default=3,
                   help="Fixed difficulty used ONLY in eval mode")
    p.add_argument("--render",         action="store_true")

    # Curriculum phase budgets
    p.add_argument("--phase1_eps", type=int, default=DEFAULT_PHASE1,
                   help=f"Episodes on difficulty 1  (default {DEFAULT_PHASE1})")
    p.add_argument("--phase2_eps", type=int, default=DEFAULT_PHASE2,
                   help=f"Episodes on difficulty 2  (default {DEFAULT_PHASE2})")
    p.add_argument("--phase3_eps", type=int, default=DEFAULT_PHASE3,
                   help=f"Episodes on difficulty 3  (default {DEFAULT_PHASE3})")

    # Network
    p.add_argument("--hidden_size",    type=int,   default=256)

    # PPO
    p.add_argument("--lr",             type=float, default=3e-4)
    p.add_argument("--gamma",          type=float, default=0.99)
    p.add_argument("--gae_lambda",     type=float, default=0.95)
    p.add_argument("--clip_ratio",     type=float, default=0.15)
    p.add_argument("--value_coef",     type=float, default=0.5)
    p.add_argument("--update_epochs",  type=int,   default=6)
    p.add_argument("--max_grad_norm",  type=float, default=0.5)

    # Entropy schedule
    p.add_argument("--entropy_start",     type=float, default=1.5)
    p.add_argument("--entropy_end",       type=float, default=0.8)
    p.add_argument("--entropy_decay_eps", type=int,   default=800)
    p.add_argument("--warmup_eps",        type=int,   default=50)

    # Logging / saving
    p.add_argument("--log_every",  type=int, default=10)
    p.add_argument("--save_dir",   type=str, default=".")

    args = p.parse_args()

    if args.eval:
        evaluate(args)
    else:
        train(args)
        export_submission(args.save_dir)


if __name__ == "__main__":
    main()
