\
import os, math
import numpy as np
from collections import deque

ACTIONS    = ("L45", "L22", "FW", "R22", "R45")
ACTION_DIM = 5
OBS_DIM    = 18
OBS_STACK  = 16
N_PREV     = 4
STACK_DIM  = OBS_STACK * OBS_DIM
HIST_DIM   = N_PREV * ACTION_DIM
DELTA_DIM  = OBS_DIM
INPUT_DIM  = STACK_DIM + HIST_DIM + DELTA_DIM + 1   # 327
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
