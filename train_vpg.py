"""
Vanilla Policy Gradient (VPG / REINFORCE) for OBELIX — Kaggle Ready
=====================================================================

Paste this entire file into a Kaggle notebook code cell and run it.
The environment is imported from the Kaggle dataset path at the bottom.

Algorithm: REINFORCE with learned value baseline
  - Policy network  : obs (18) + action history (20) → softmax over 5 actions
  - Value network   : obs (18) + action history (20) → scalar V(s)  [baseline]
  - Advantage       : A_t = G_t − V(s_t)
  - Policy gradient : ∇θ = Σ_t  A_t · ∇θ log π_θ(a_t | s_t)
  - Entropy bonus   : encourages exploration at difficulty=2
  - NO reward shaping — raw environment rewards only
"""

from __future__ import annotations

import sys, os, math, time, random
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# CELL 1 — PATHS & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
KAGGLE_ENV_DIR = "/kaggle/input/datasets/tuber119/oblix-environment"
sys.path.insert(0, KAGGLE_ENV_DIR)

ACTIONS    = ["L45", "L22", "FW", "R22", "R45"]
ACTION_DIM = len(ACTIONS)   # 5
OBS_DIM    = 18

# Action history: last N actions, one-hot encoded, appended to obs
N_PREV_ACTIONS = 4
HIST_DIM       = N_PREV_ACTIONS * ACTION_DIM   # 4 × 5 = 20
INPUT_DIM      = OBS_DIM + HIST_DIM            # 18 + 20 = 38

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")
print(f"Input  : {INPUT_DIM}  (18 obs + {HIST_DIM} action-history bits)")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 2 — CONFIG
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    # Environment
    arena_size      : int   = 500
    max_steps       : int   = 1000
    scaling_factor  : int   = 2
    difficulty      : int   = 2      # ← difficulty 2: blinking box

    # Training
    episodes        : int   = 3000
    gamma           : float = 0.99   # discount factor

    # Network
    hidden1         : int   = 256
    hidden2         : int   = 128

    # Optimisation
    lr_policy       : float = 3e-4
    lr_value        : float = 1e-3   # value net usually benefits from higher lr
    entropy_coef    : float = 0.05   # encourages exploration (important at diff=2)
    value_coef      : float = 0.5
    max_grad_norm   : float = 0.5    # gradient clipping threshold

    # Logging & saving
    log_every       : int   = 20
    save_dir        : str   = "/kaggle/working"

cfg = Config()


# ─────────────────────────────────────────────────────────────────────────────
# CELL 3 — ACTION HISTORY ENCODER
# ─────────────────────────────────────────────────────────────────────────────
class ActionHistory:
    """
    Maintains a rolling window of the last N_PREV_ACTIONS action indices.
    Encodes them as a flat one-hot vector.

    WHY: The 18-bit obs doesn't tell the agent where it came from.
    Appending recent actions breaks this ambiguity — the same sensor
    reading after "L45" vs "FW" means very different things about
    what the agent should do next.
    """
    def __init__(self, n: int = N_PREV_ACTIONS, n_actions: int = ACTION_DIM):
        self.n = n
        self.n_actions = n_actions
        self.reset()

    def reset(self):
        # Fill with action index 0 ("L45") as a neutral default
        from collections import deque
        self.history = deque([0] * self.n, maxlen=self.n)

    def push(self, action_idx: int):
        self.history.append(action_idx)

    def encode(self) -> np.ndarray:
        """Returns flat one-hot array shape (n * n_actions,) = (20,)."""
        vec = np.zeros(self.n * self.n_actions, dtype=np.float32)
        for i, a in enumerate(self.history):
            vec[i * self.n_actions + a] = 1.0
        return vec

    def augment(self, obs: np.ndarray) -> np.ndarray:
        """Concatenate [obs (18) | action_history (20)] → (38,)."""
        return np.concatenate([obs.astype(np.float32), self.encode()])


# ─────────────────────────────────────────────────────────────────────────────
# CELL 4 — POLICY NETWORK  π_θ(a | s)
# ─────────────────────────────────────────────────────────────────────────────
class PolicyNetwork(nn.Module):
    """
    Maps augmented state → probability distribution over actions.

    Architecture:  Linear → LayerNorm → ReLU → Linear → ReLU → Linear → Softmax

    WHY LayerNorm: keeps activations in a stable range step-to-step,
    important for on-policy algorithms that see highly correlated data.

    WHY small output init: starting with near-uniform policy (all actions
    equally probable) gives the agent time to explore before committing.
    """
    def __init__(self, input_dim: int, hidden1: int, hidden2: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden2, n_actions)

        # Orthogonal init for shared layers → stable gradient norms
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)

        # SMALL gain on output head → near-uniform initial policy
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.distributions.Categorical:
        """Returns a Categorical distribution, not raw logits."""
        logits = self.head(self.net(x))
        return torch.distributions.Categorical(logits=logits)

    def action_and_logprob(self, obs: np.ndarray):
        """Single-step inference, returns (action_idx, log_prob scalar)."""
        x = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            dist = self.forward(x)
            action = dist.sample()
        return action.item(), dist.log_prob(action).item()


# ─────────────────────────────────────────────────────────────────────────────
# CELL 5 — VALUE NETWORK  V_φ(s)  [baseline]
# ─────────────────────────────────────────────────────────────────────────────
class ValueNetwork(nn.Module):
    """
    Maps augmented state → scalar estimate of expected return V(s).

    This is the BASELINE. It does NOT shape rewards — it only reduces
    the variance of the policy gradient estimator.

    WHY a separate network: decoupling policy and value optimisation
    avoids conflicting gradient updates fighting for the same weights.
    (Shared nets are common in PPO but tricky in VPG.)
    """
    def __init__(self, input_dim: int, hidden1: int, hidden2: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # → scalar per sample

    def predict(self, obs: np.ndarray) -> float:
        x = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return self.forward(x).item()


# ─────────────────────────────────────────────────────────────────────────────
# CELL 6 — STEP & EPISODE BUFFERS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Step:
    obs_aug  : np.ndarray   # augmented observation (38-dim)
    action   : int
    reward   : float        # raw reward, NEVER modified
    log_prob : float
    value    : float        # V_φ(s_t) stored at collection time


@dataclass
class EpisodeBuffer:
    steps: List[Step] = field(default_factory=list)

    def add(self, s: Step):
        self.steps.append(s)

    def __len__(self):
        return len(self.steps)

    def compute_returns(self, gamma: float) -> np.ndarray:
        """
        Monte-Carlo returns (REINFORCE).

        G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... + γ^{T-t}·r_T

        computed backwards for efficiency:
            G_T   = r_T
            G_{t} = r_t + γ · G_{t+1}

        No bootstrapping. No reward shaping. Pure discounted sum.
        """
        G, returns = 0.0, []
        for step in reversed(self.steps):
            G = step.reward + gamma * G
            returns.insert(0, G)
        return np.array(returns, dtype=np.float32)

    def clear(self):
        self.steps.clear()


# ─────────────────────────────────────────────────────────────────────────────
# CELL 7 — VPG AGENT
# ─────────────────────────────────────────────────────────────────────────────
class VPGAgent:
    """
    Full VPG agent:
      1. Collects one episode trajectory
      2. Computes discounted returns G_t
      3. Computes advantages A_t = G_t − V_φ(s_t)
      4. Updates policy via REINFORCE gradient:
             ∇θ J ≈ (1/T) Σ_t  A_t · ∇θ log π_θ(a_t | s_t)
      5. Updates value network to minimise MSE(V_φ(s_t), G_t)
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

        self.policy = PolicyNetwork(
            INPUT_DIM, cfg.hidden1, cfg.hidden2, ACTION_DIM
        ).to(DEVICE)

        self.value = ValueNetwork(
            INPUT_DIM, cfg.hidden1, cfg.hidden2
        ).to(DEVICE)

        # Separate optimisers — value net converges faster with higher lr
        self.policy_optim = optim.Adam(self.policy.parameters(), lr=cfg.lr_policy)
        self.value_optim  = optim.Adam(self.value.parameters(),  lr=cfg.lr_value)

        self.action_hist = ActionHistory(N_PREV_ACTIONS, ACTION_DIM)
        self.buffer      = EpisodeBuffer()
        self.best_reward = -np.inf

    # ── Collect one step ───────────────────────────────────────────────────
    def act(self, obs_aug: np.ndarray) -> Tuple[int, float, float]:
        """
        Sample action from π_θ and record V_φ(s).
        Returns (action_idx, log_prob, value).
        """
        action, log_prob = self.policy.action_and_logprob(obs_aug)
        value            = self.value.predict(obs_aug)
        return action, log_prob, value

    # ── End-of-episode update ─────────────────────────────────────────────
    def learn(self) -> dict:
        """
        REINFORCE update with baseline subtraction.

        ┌─────────────────────────────────────────────────────────────┐
        │  MATH:                                                       │
        │                                                              │
        │  Returns (Monte-Carlo):                                      │
        │    G_t = Σ_{k=0}^{T-t} γ^k · r_{t+k}                       │
        │                                                              │
        │  Advantage (baseline subtraction):                          │
        │    A_t = G_t − V_φ(s_t)                                     │
        │    ↑ tells the policy: was this action BETTER than expected? │
        │                                                              │
        │  Policy loss (negative because we MAXIMIZE):                 │
        │    L_π = − (1/T) Σ_t  A_t · log π_θ(a_t | s_t)             │
        │    ↑ push up prob of actions that beat baseline              │
        │    ↓ push down prob of actions below baseline                │
        │                                                              │
        │  Value loss (mean squared error):                            │
        │    L_V = (1/T) Σ_t  (G_t − V_φ(s_t))²                      │
        │                                                              │
        │  Entropy bonus (encourages exploration):                     │
        │    H(π) = − Σ_a  π_θ(a|s) · log π_θ(a|s)                   │
        │                                                              │
        │  Total loss:                                                 │
        │    L = L_π + β_v · L_V − β_H · H(π)                         │
        └─────────────────────────────────────────────────────────────┘
        """
        if not self.buffer.steps:
            return {}

        # ── Compute returns ───────────────────────────────────────────
        returns_np = self.buffer.compute_returns(self.cfg.gamma)

        # ── Normalize returns for training stability ───────────────────
        # Without normalization: returns can span [-200, +2000] in OBELIX
        # making the gradient update wildly inconsistent episode to episode.
        returns_t  = torch.FloatTensor(returns_np).to(DEVICE)
        returns_norm = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        # ── Batch tensors ─────────────────────────────────────────────
        obs_arr  = np.stack([s.obs_aug for s in self.buffer.steps])   # (T, 38)
        acts     = torch.LongTensor([s.action for s in self.buffer.steps]).to(DEVICE)
        obs_t    = torch.FloatTensor(obs_arr).to(DEVICE)

        # ── Forward pass ──────────────────────────────────────────────
        dist     = self.policy(obs_t)          # Categorical over 5 actions
        log_probs= dist.log_prob(acts)         # (T,)  log π_θ(a_t | s_t)
        entropy  = dist.entropy().mean()       # scalar H(π)
        values   = self.value(obs_t)           # (T,)  V_φ(s_t)

        # ── Advantage  A_t = G_t − V_φ(s_t) ─────────────────────────
        # .detach() ← do NOT backprop through the value here;
        #   value net has its own separate loss below
        advantage = returns_norm - values.detach()

        # ── Policy gradient loss ──────────────────────────────────────
        policy_loss = -(log_probs * advantage).mean()

        # ── Value loss ────────────────────────────────────────────────
        value_loss  = F.mse_loss(values, returns_norm)

        # ── Combined loss ─────────────────────────────────────────────
        loss = (
              policy_loss
            + self.cfg.value_coef   * value_loss
            - self.cfg.entropy_coef * entropy
        )

        # ── Backprop & gradient clip ──────────────────────────────────
        self.policy_optim.zero_grad()
        self.value_optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
        nn.utils.clip_grad_norm_(self.value.parameters(),  self.cfg.max_grad_norm)
        self.policy_optim.step()
        self.value_optim.step()

        self.buffer.clear()

        return {
            "policy_loss" : policy_loss.item(),
            "value_loss"  : value_loss.item(),
            "entropy"     : entropy.item(),
            "mean_return" : returns_np.mean(),
        }

    # ── Checkpoint save / load ─────────────────────────────────────────────
    def save(self, tag: str = "best"):
        path = os.path.join(self.cfg.save_dir, f"vpg_{tag}.pth")
        torch.save({
            "policy"      : self.policy.state_dict(),
            "value"       : self.value.state_dict(),
            "best_reward" : self.best_reward,
        }, path)
        print(f"  [saved] {path}")

    def load(self, path: str):
        ck = torch.load(path, map_location=DEVICE)
        self.policy.load_state_dict(ck["policy"])
        self.value.load_state_dict(ck["value"])
        self.best_reward = ck.get("best_reward", -np.inf)
        print(f"  [loaded] {path}  best_reward={self.best_reward:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 8 — TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train(cfg: Config):
    """
    Main training loop.

    One iteration = one full episode:
      reset → collect trajectory → compute returns → update networks

    VPG is ON-POLICY: the data collected with the current policy is used
    EXACTLY ONCE to update, then discarded. This is why it needs many
    episodes — data efficiency is VPG's main weakness.
    """
    # ── Import OBELIX ─────────────────────────────────────────────────────
    from importlib.util import spec_from_file_location, module_from_spec
    obelix_path = os.path.join(KAGGLE_ENV_DIR, "obelix.py")
    spec = spec_from_file_location("obelix", obelix_path)
    mod  = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent   = VPGAgent(cfg)
    rewards = []
    t_start = time.time()

    print("\n" + "="*65)
    print("  VPG + REINFORCE with Baseline — OBELIX difficulty=2")
    print("="*65)
    print(f"  Episodes    : {cfg.episodes}")
    print(f"  Difficulty  : {cfg.difficulty}  (blinking box)")
    print(f"  Input dim   : {INPUT_DIM}")
    print(f"  Entropy coef: {cfg.entropy_coef}  (exploration bonus)")
    print("="*65 + "\n")

    best_avg100 = -np.inf

    for ep in range(cfg.episodes):

        # ── Environment reset ──────────────────────────────────────────
        env = OBELIX(
            scaling_factor = cfg.scaling_factor,
            arena_size     = cfg.arena_size,
            max_steps      = cfg.max_steps,
            difficulty     = cfg.difficulty,
        )
        obs = env.reset()
        agent.action_hist.reset()
        obs_aug   = agent.action_hist.augment(obs)
        ep_reward = 0.0

        # ── Trajectory collection (one full episode) ───────────────────
        for _ in range(cfg.max_steps):
            action, log_prob, value = agent.act(obs_aug)

            next_obs, reward, done = env.step(ACTIONS[action], render=False)

            # Update action history BEFORE building next augmented obs
            agent.action_hist.push(action)
            next_obs_aug = agent.action_hist.augment(next_obs)

            # Store step — raw reward, no modification
            agent.buffer.add(Step(obs_aug, action, reward, log_prob, value))

            obs_aug    = next_obs_aug
            ep_reward += reward
            if done:
                break

        # ── Policy update (end of episode) ────────────────────────────
        metrics = agent.learn()
        rewards.append(ep_reward)

        # ── Save best model ────────────────────────────────────────────
        avg100 = np.mean(rewards[-100:])
        if avg100 > best_avg100 and len(rewards) >= 10:
            best_avg100 = avg100
            agent.best_reward = avg100
            agent.save("best")

        # ── Periodic logging ───────────────────────────────────────────
        if ep % cfg.log_every == 0:
            avg10   = np.mean(rewards[-10:])
            p_loss  = metrics.get("policy_loss", float("nan"))
            v_loss  = metrics.get("value_loss",  float("nan"))
            entr    = metrics.get("entropy",     float("nan"))
            elapsed = int(time.time() - t_start)
            print(
                f"Ep {ep:5d} | "
                f"R: {ep_reward:8.2f} | "
                f"Avg10: {avg10:7.2f} | "
                f"Avg100: {avg100:7.2f} | "
                f"π-loss: {p_loss:6.3f} | "
                f"V-loss: {v_loss:5.3f} | "
                f"H: {entr:.3f} | "
                f"{elapsed}s"
            )

    # ── Final save & stats ────────────────────────────────────────────────
    agent.save("final")
    export_submission(cfg)

    print("\n" + "="*65)
    print(f"  Training complete!")
    print(f"  Best avg100  : {best_avg100:.2f}")
    print(f"  Final avg100 : {np.mean(rewards[-100:]):.2f}")
    print("="*65)

    return agent, rewards


# ─────────────────────────────────────────────────────────────────────────────
# CELL 9 — EVALUATION (visual, render=True)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(cfg: Config, model_path: str, n_episodes: int = 5, render: bool = True):
    """
    Load saved weights and run the agent visually.
    Set render=False if running headless on Kaggle.

    On Kaggle you won't see the OpenCV window, but you can still check
    reward numbers. To render locally, copy dqn_best.pth to your machine
    and run this function there.
    """
    from importlib.util import spec_from_file_location, module_from_spec
    obelix_path = os.path.join(KAGGLE_ENV_DIR, "obelix.py")
    spec = spec_from_file_location("obelix", obelix_path)
    mod  = module_from_spec(spec)
    spec.loader.exec_module(mod)
    OBELIX = mod.OBELIX

    agent = VPGAgent(cfg)
    agent.load(model_path)
    agent.policy.eval()

    print(f"\n--- Evaluating {model_path} ({n_episodes} episodes) ---")
    all_rewards = []

    for ep in range(n_episodes):
        env = OBELIX(
            scaling_factor = cfg.scaling_factor,
            arena_size     = cfg.arena_size,
            max_steps      = cfg.max_steps,
            difficulty     = cfg.difficulty,
        )
        obs = env.reset()
        agent.action_hist.reset()
        obs_aug   = agent.action_hist.augment(obs)
        ep_reward = 0.0

        for step in range(cfg.max_steps):
            action, _, _ = agent.act(obs_aug)

            # render=True shows the OpenCV window step-by-step
            next_obs, reward, done = env.step(ACTIONS[action], render=render)

            agent.action_hist.push(action)
            obs_aug    = agent.action_hist.augment(next_obs)
            ep_reward += reward
            if done:
                break

        all_rewards.append(ep_reward)
        print(f"  Ep {ep+1}/{n_episodes}: {ep_reward:.2f}  (steps={step+1})")

    print(f"\n  Mean reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    return all_rewards


# ─────────────────────────────────────────────────────────────────────────────
# CELL 10 — EXPORT agent_template.py FOR SUBMISSION
# ─────────────────────────────────────────────────────────────────────────────
SUBMISSION_TEMPLATE = '''"""
Auto-generated agent_template.py — VPG submission for OBELIX
"""
from typing import Sequence
import numpy as np, os, math
import torch, torch.nn as nn

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM  = 5
OBS_DIM     = 18
N_PREV      = {n_prev}
HIST_DIM    = N_PREV * ACTION_DIM
INPUT_DIM   = OBS_DIM + HIST_DIM

class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, {h1}), nn.LayerNorm({h1}), nn.ReLU(),
            nn.Linear({h1}, {h2}), nn.ReLU(),
        )
        self.head = nn.Linear({h2}, ACTION_DIM)
    def forward(self, x):
        return torch.distributions.Categorical(logits=self.head(self.net(x)))

_model   = None
_history = None

def _load():
    global _model, _history
    from collections import deque
    _history = deque([0] * N_PREV, maxlen=N_PREV)
    _model   = PolicyNetwork()
    for p in ["/kaggle/working/vpg_best.pth", "vpg_best.pth"]:
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu")
            _model.load_state_dict(ck["policy"])
            break
    _model.eval()

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _model, _history
    if _model is None: _load()
    hist = np.zeros(N_PREV * ACTION_DIM, dtype=np.float32)
    for i, a in enumerate(_history):
        hist[i * ACTION_DIM + a] = 1.0
    aug = np.concatenate([obs.astype(np.float32), hist])
    with torch.no_grad():
        dist = _model(torch.FloatTensor(aug).unsqueeze(0))
        action_idx = int(dist.sample().item())
    _history.append(action_idx)
    return ACTIONS[action_idx]
'''

def export_submission(cfg: Config):
    code = SUBMISSION_TEMPLATE.format(
        n_prev=N_PREV_ACTIONS,
        h1=cfg.hidden1,
        h2=cfg.hidden2,
    )
    path = os.path.join(cfg.save_dir, "agent_template.py")
    with open(path, "w") as f:
        f.write(code)
    print(f"  [saved] submission → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# CELL 11 — ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── Train ────────────────────────────────────────────────────────────────
    agent, reward_history = train(cfg)

    # ── Evaluate best saved model (set render=False on Kaggle) ───────────────
    best_path = os.path.join(cfg.save_dir, "vpg_best.pth")
    if os.path.exists(best_path):
        evaluate(cfg, best_path, n_episodes=5, render=False)