"""
Submission template — VPG + LSTM + Action History (difficulty=3)
=================================================================
Place this file and  weights.pth  inside the same submission folder.
The evaluator calls  policy(obs, rng)  once per step.

Internal state (LSTM hidden + action history) is kept in module-level
variables so it persists across calls within one episode and resets
automatically when a new episode begins (detected via the done flag
returned by the environment, but since the evaluator only calls
policy(), we reset on the very first call of each episode by detecting
obs == reset_obs heuristic — safest approach is to expose reset() too).
"""

import os
import math
import numpy as np
from collections import deque

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = 5
OBS_DIM = 18
N_PREV = 8  # must match training
HIST_DIM = N_PREV * ACTION_DIM  # 40
INPUT_DIM = OBS_DIM + HIST_DIM  # 58

# ── Module-level state (persists across calls in one episode) ─────────────────
_MODEL = None
_hidden = None  # (h, c) LSTM state
_action_hist = None  # deque of last N_PREV action indices


# =============================================================================
# LAZY MODEL LOADER
# =============================================================================
def _load_once():
    """Build the LSTMPolicy, load weights.pth exactly once."""
    global _MODEL

    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    # ── Must mirror the architecture in vpg_obelix.py exactly ────────────────
    class LSTMPolicy(nn.Module):
        def __init__(self, hidden_size: int = 128):
            super().__init__()
            self.hidden_size = hidden_size
            self.fc = nn.Linear(INPUT_DIM, hidden_size)
            self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
            self.value_head = nn.Linear(hidden_size, 1)

            # Same orthogonal init as training (not strictly needed for
            # inference but keeps the class self-consistent).
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
            nn.init.orthogonal_(self.value_head.weight, gain=1.0)

        def forward(self, x, hidden):
            x = torch.tanh(self.fc(x))
            lstm_out, hidden = self.lstm(x, hidden)
            logits = self.policy_head(lstm_out)
            values = self.value_head(lstm_out).squeeze(-1)
            return logits, values, hidden

        def init_hidden(self, batch_size: int = 1):
            h = torch.zeros(1, batch_size, self.hidden_size)
            c = torch.zeros(1, batch_size, self.hidden_size)
            return (h, c)

    submission_dir = os.path.dirname(os.path.abspath(__file__))
    wpath = os.path.join(submission_dir, "weights.pth")

    import torch

    model = LSTMPolicy(hidden_size=128)
    ck = torch.load(wpath, map_location="cpu")

    # Support both raw state-dict and checkpoint dict saved by VPG agent
    state_dict = ck.get("policy", ck)
    model.load_state_dict(state_dict)
    model.eval()

    _MODEL = model


# =============================================================================
# EPISODE RESET  (call this at the start of every episode)
# =============================================================================
def reset():
    """
    Reset LSTM hidden state and action history.
    Call once per episode before the first policy() call.
    The evaluator may call this automatically; if not, it is safe to call
    manually from your evaluation loop.
    """
    global _hidden, _action_hist

    _load_once()

    import torch

    _hidden = _MODEL.init_hidden(batch_size=1)
    _action_hist = deque([0] * N_PREV, maxlen=N_PREV)


# =============================================================================
# ACTION-HISTORY HELPERS
# =============================================================================
def _encode_history() -> np.ndarray:
    vec = np.zeros(HIST_DIM, dtype=np.float32)
    for i, a in enumerate(_action_hist):
        vec[i * ACTION_DIM + a] = 1.0
    return vec


def _augment(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs.astype(np.float32), _encode_history()])


# =============================================================================
# POLICY  — called once per step by the evaluator
# =============================================================================
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """
    Given the 18-dim sensor observation, return one of:
        "L45", "L22", "FW", "R22", "R45"

    The function is stateful: it carries the LSTM hidden state and the
    rolling action-history buffer across calls within one episode.
    Call reset() at the start of each episode to wipe this state.
    """
    global _hidden, _action_hist

    # Auto-initialise on the very first call (e.g. if reset() was not called)
    if _hidden is None or _action_hist is None:
        reset()

    import torch

    obs_aug = _augment(obs)  # (58,)
    x = torch.FloatTensor(obs_aug).view(1, 1, -1)  # (1, 1, 58)

    with torch.no_grad():
        logits, _, _hidden = _MODEL(x, _hidden)  # logits: (1,1,5)

    logits_np = logits.squeeze().numpy()  # (5,)
    action_idx = int(np.argmax(logits_np))  # greedy

    # Update rolling history so next call sees this action
    _action_hist.append(action_idx)

    return ACTIONS[action_idx]
