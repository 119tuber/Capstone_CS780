import os
import math
import numpy as np
from collections import deque

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = 5
OBS_DIM = 18
N_PREV = 12
HIST_DIM = N_PREV * ACTION_DIM
INPUT_DIM = OBS_DIM + HIST_DIM

_MODEL = None
_hidden = None
_action_hist = None
_prev_obs = None


def _load_once():
    global _MODEL
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn
    import torch.serialization

    torch.serialization.add_safe_globals([np._core.multiarray.scalar])

    class LSTMQNetwork(nn.Module):
        def __init__(self, hidden_size=128):
            super().__init__()
            self.hidden_size = hidden_size
            self.fc1 = nn.Linear(INPUT_DIM, 256)
            self.ln1 = nn.LayerNorm(256)
            self.fc2 = nn.Linear(256, hidden_size)
            self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            self.q_head = nn.Linear(hidden_size, ACTION_DIM)

            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.q_head.weight, gain=1.0)

        def forward(self, x, hidden):
            x = torch.tanh(self.fc1(x))
            x = self.ln1(x)
            x = torch.tanh(self.fc2(x))
            x, hidden = self.lstm(x, hidden)
            q = self.q_head(x)
            return q, hidden

        def init_hidden(self, batch_size=1):
            h = torch.zeros(1, batch_size, self.hidden_size)
            c = torch.zeros(1, batch_size, self.hidden_size)
            return (h, c)

    submission_dir = os.path.dirname(os.path.abspath(__file__))
    wpath = os.path.join(submission_dir, "weights.pth")

    model = LSTMQNetwork(hidden_size=128)
    ck = torch.load(wpath, map_location="cpu", weights_only=False)
    state_dict = ck["online_q"] if "online_q" in ck else ck
    model.load_state_dict(state_dict)
    model.eval()
    _MODEL = model


def reset():
    global _hidden, _action_hist, _prev_obs
    _load_once()
    _hidden = _MODEL.init_hidden(batch_size=1)
    _action_hist = deque([0] * N_PREV, maxlen=N_PREV)
    _prev_obs = None


def _encode_history():
    vec = np.zeros(HIST_DIM, dtype=np.float32)
    for i, a in enumerate(_action_hist):
        vec[i * ACTION_DIM + a] = 1.0
    return vec


def _augment(obs):
    return np.concatenate([obs.astype(np.float32), _encode_history()])


def _is_new_episode(obs):
    global _prev_obs
    if _prev_obs is None:
        _prev_obs = obs.copy()
        return True
    if np.sum(np.abs(obs - _prev_obs)) > 100:
        _prev_obs = obs.copy()
        return True
    _prev_obs = obs.copy()
    return False


def policy(obs, rng):
    global _hidden, _action_hist

    if _hidden is None or _action_hist is None:
        reset()

    if _is_new_episode(obs):
        _hidden = _MODEL.init_hidden(batch_size=1)
        _action_hist = deque([0] * N_PREV, maxlen=N_PREV)

    import torch

    obs_aug = _augment(obs)
    x = torch.FloatTensor(obs_aug).view(1, 1, -1)

    with torch.no_grad():
        q_values, _hidden = _MODEL(x, _hidden)

    action_idx = int(np.argmax(q_values.squeeze().numpy()))
    _action_hist.append(action_idx)
    return ACTIONS[action_idx]
