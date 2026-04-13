import os
import numpy as np
from collections import deque

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18

N_PREV = 4
INPUT_DIM = OBS_DIM + N_PREV * ACTION_DIM

_MODEL = None
_HISTORY = None


def _load_once():
    global _MODEL, _HISTORY
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(INPUT_DIM, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
            )
            self.actor = nn.Linear(128, ACTION_DIM)

        def forward(self, x):
            x = self.shared(x)
            return self.actor(x)

    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "dqn_final.pth")

    model = Net()
    model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=False))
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
        logits = _MODEL(x)
        action = int(torch.argmax(logits, dim=1).item())

    _HISTORY.append(action)

    return ACTIONS[action]
