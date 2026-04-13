import os
import numpy as np
from collections import deque

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18
N_PREV = 4
INPUT_DIM = OBS_DIM + N_PREV * ACTION_DIM  # 38

_MODEL = None
_HISTORY = None


def _load_once():
    global _MODEL, _HISTORY
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    # ── Must match the DuelingDQN trained in the notebook exactly ──
    class DuelingDQN(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(INPUT_DIM, 256),
                nn.LayerNorm(256),  # ← was missing in your submission
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
            )
            self.value_stream = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
            self.adv_stream = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, ACTION_DIM),
            )

        def forward(self, x):
            s = self.shared(x)
            v = self.value_stream(s)
            adv = self.adv_stream(s)
            return v + adv - adv.mean(dim=1, keepdim=True)

    submission_dir = os.path.dirname(os.path.abspath(__file__))

    # ── Filename must match what the notebook saves ──
    for name in ["weights.pth"]:
        wpath = os.path.join(submission_dir, name)
        if os.path.exists(wpath):
            break

    model = DuelingDQN()

    # ── Checkpoint stores weights under "online_state" key ──
    ck = torch.load(wpath, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "online_state" in ck:
        model.load_state_dict(ck["online_state"])
    else:
        model.load_state_dict(ck)

    model.eval()
    _MODEL = model
    _HISTORY = deque([0] * N_PREV, maxlen=N_PREV)


def _encode_history():
    vec = np.zeros(N_PREV * ACTION_DIM, dtype=np.float32)
    for i, a in enumerate(_HISTORY):
        vec[i * ACTION_DIM + a] = 1.0
    return vec


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _HISTORY
    _load_once()

    import torch

    hist = _encode_history()
    x = np.concatenate([obs.astype(np.float32), hist])
    x = torch.from_numpy(x).unsqueeze(0)

    with torch.no_grad():
        q = _MODEL(x)  # dueling Q-values
        action = int(torch.argmax(q, dim=1).item())

    _HISTORY.append(action)
    return ACTIONS[action]
