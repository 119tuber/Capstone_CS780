import os
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = len(ACTIONS)
OBS_DIM = 18
N_PREV = 4
HIST_DIM = N_PREV * ACTION_DIM
INPUT_DIM = OBS_DIM + HIST_DIM

_MODEL = None
_HISTORY = None
_HIDDEN = None


class LSTMPolicy(nn.Module):
    def __init__(self, hidden_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size
        self.fc = nn.Linear(INPUT_DIM, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.policy_head = nn.Linear(hidden_size, ACTION_DIM)
        self.value_head = nn.Linear(hidden_size, 1)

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


def _load_once():
    global _MODEL, _HISTORY, _HIDDEN

    if _MODEL is not None:
        return

    submission_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = None
    for name in ["weights.pth"]:
        candidate = os.path.join(submission_dir, name)
        if os.path.exists(candidate):
            model_path = candidate
            break

    if model_path is None:
        raise FileNotFoundError("No model file found")

    model = LSTMPolicy(hidden_size=128)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict):
        if "policy" in checkpoint:
            model.load_state_dict(checkpoint["policy"])
        elif "online_state" in checkpoint:
            model.load_state_dict(checkpoint["online_state"])
        else:
            model.load_state_dict(checkpoint)
    else:
        model = checkpoint

    model.eval()
    _MODEL = model
    _HISTORY = deque([0] * N_PREV, maxlen=N_PREV)
    _HIDDEN = model.init_hidden()


def _encode_history():
    vec = np.zeros(HIST_DIM, dtype=np.float32)
    for i, a in enumerate(_HISTORY):
        vec[i * ACTION_DIM + a] = 1.0
    return vec


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _MODEL, _HISTORY, _HIDDEN

    _load_once()

    hist = _encode_history()
    obs_aug = np.concatenate([obs.astype(np.float32), hist])

    obs_t = torch.from_numpy(obs_aug).float().view(1, 1, -1)

    with torch.no_grad():
        logits, _, _HIDDEN = _MODEL(obs_t, _HIDDEN)
        action = int(torch.argmax(logits.squeeze(), dim=-1).item())

    _HISTORY.append(action)

    return ACTIONS[action]
