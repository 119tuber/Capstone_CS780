# agent_template.py  —  Vanilla PPO + MLP submission for OBELIX
# Matches ppo_vanilla.py architecture exactly.
# Drop this file + ppo_best.pth in the same directory and submit.

import os
import math
import numpy as np
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (must match training exactly)
# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = 5
OBS_DIM = 18

OBS_STACK = 16  # must match training OBS_STACK
N_PREV = 4  # must match training N_PREV

STACK_DIM = OBS_STACK * OBS_DIM  # 288
HIST_DIM = N_PREV * ACTION_DIM  #  20
DELTA_DIM = OBS_DIM  #  18
STEP_DIM = 1  #   1
INPUT_DIM = STACK_DIM + HIST_DIM + DELTA_DIM + STEP_DIM  # 327

HIDDEN_SIZE = 256  # must match --hidden_size used at training
MAX_STEPS = 1000  # must match --max_steps used at training

# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL STATE  (no hidden state needed — pure MLP)
# ─────────────────────────────────────────────────────────────────────────────
_MODEL = None
_obs_buf = None
_act_buf = None
_prev_obs = None  # for episode-reset detection
_step = 0


# ─────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITION  (mirrors MLPPolicy in ppo_vanilla.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
def _load_once():
    global _MODEL
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    class MLPPolicy(nn.Module):
        def __init__(self, hidden_size: int = HIDDEN_SIZE):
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
            self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
            # value_tower kept so strict load_state_dict works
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
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
            nn.init.orthogonal_(self.value_tower[-1].weight, gain=1.0)

        def forward(self, x):
            feat = self.shared(x)
            logits = self.policy_head(feat)
            values = self.value_tower(feat).squeeze(-1)
            return logits, values

    # ── locate weights ────────────────────────────────────────────────────
    submission_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(submission_dir, "ppo_best.pth"),
        os.path.join(submission_dir, "weights.pth"),
        "/kaggle/working/ppo_best.pth",
    ]

    ckpt_path = None
    for c in candidates:
        if os.path.exists(c):
            ckpt_path = c
            break

    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found. Tried: {candidates}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MLPPolicy(hidden_size=HIDDEN_SIZE)
    model.load_state_dict(ck["policy"])
    model.eval()
    _MODEL = model


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL ENCODER  (mirrors TemporalEncoder in ppo_vanilla.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
def _reset_buffers(first_obs: np.ndarray):
    """Initialise / re-initialise all episode state."""
    global _obs_buf, _act_buf, _step
    z = first_obs.astype(np.float32)
    _obs_buf = deque([z.copy()] * OBS_STACK, maxlen=OBS_STACK)
    _act_buf = deque([0] * N_PREV, maxlen=N_PREV)
    _step = 0


def _encode(obs: np.ndarray) -> np.ndarray:
    """
    Build 327-dim input vector — same logic as TemporalEncoder.encode():
      [obs_t, ..., obs_{t-15}]        288  stacked frames
      [onehot(a_{t-1})...onehot(a_{t-4})]  20  action history
      obs_t - obs_{t-1}                18  change / blink signal
      step / max_steps                  1  episode progress
    """
    # stack
    stack = np.concatenate(list(_obs_buf))  # 288

    # action history
    hist = np.zeros(HIST_DIM, dtype=np.float32)  #  20
    for i, a in enumerate(_act_buf):
        hist[i * ACTION_DIM + a] = 1.0

    # delta  (prev = second-to-last in buffer before pushing current)
    prev = _obs_buf[-1]  # already pushed
    delta = obs.astype(np.float32) - prev  #  18

    # step feature
    step_feat = np.array([min(1.0, _step / MAX_STEPS)], dtype=np.float32)  #   1

    return np.concatenate([stack, hist, delta, step_feat])  # 327


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE-RESET DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def _is_new_episode(obs: np.ndarray) -> bool:
    """
    The evaluator does NOT call reset() between episodes.
    Detect a reset by checking for a large jump in binary observation.
    Threshold = 10 works well for 18-bit binary obs.
    """
    global _prev_obs
    if _prev_obs is None:
        _prev_obs = obs.copy()
        return True
    if np.sum(np.abs(obs.astype(np.float32) - _prev_obs)) > 10:
        _prev_obs = obs.copy()
        return True
    _prev_obs = obs.copy()
    return False


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API  (called by the evaluator)
# ─────────────────────────────────────────────────────────────────────────────
def reset():
    """Explicit reset — called by evaluator at episode start (if supported)."""
    global _prev_obs
    _load_once()
    # buffers reset lazily on first policy() call with the first obs
    _prev_obs = None


def policy(obs: np.ndarray, rng) -> str:
    """
    Args:
        obs : np.ndarray shape (18,)  — raw environment observation
        rng : np.random.Generator     — provided by evaluator (unused)

    Returns:
        action string: one of "L45", "L22", "FW", "R22", "R45"

    Note:
        Pure MLP — NO hidden state management needed.
        All memory is in the 16-frame obs stack (_obs_buf).
    """
    global _step

    import torch

    # ── lazy model load ───────────────────────────────────────────────────
    _load_once()

    # ── episode-reset detection ───────────────────────────────────────────
    if _obs_buf is None or _is_new_episode(obs):
        _reset_buffers(obs)

    # ── push current obs into stack THEN encode ───────────────────────────
    # push first so obs_buf[-1] = obs_t (matches TemporalEncoder.push_obs)
    _obs_buf.append(obs.astype(np.float32))
    _step += 1

    obs_aug = _encode(obs)  # 327-dim

    # ── forward pass  (deterministic argmax — no sampling at eval) ────────
    x = torch.FloatTensor(obs_aug).unsqueeze(0)  # (1, 327)
    with torch.no_grad():
        logits, _ = _MODEL(x)

    action_idx = int(logits.argmax(dim=-1).item())

    # ── update action history AFTER selecting action ──────────────────────
    _act_buf.append(action_idx)

    return ACTIONS[action_idx]
