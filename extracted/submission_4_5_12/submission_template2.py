# agent_template.py  —  Latent Belief PPO + GRU submission for OBELIX
# Matches latent_ppo.py (LatentBeliefModel) architecture exactly.
# Drop this file + latent_ppo_best.pth in the same directory and submit.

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

N_PREV = 20  # must match training N_PREV
OBS_STACK = 4  # must match training OBS_STACK
USE_OBS_DELTA = True  # must match training USE_OBS_DELTA

STACK_DIM = OBS_STACK * OBS_DIM  # 4 × 18 = 72
DELTA_DIM = OBS_DIM if USE_OBS_DELTA else 0  # 18
HIST_DIM = N_PREV * ACTION_DIM  # 20 × 5 = 100
STEP_DIM = 1  # 1
ENC_INPUT_DIM = STACK_DIM + DELTA_DIM + HIST_DIM + STEP_DIM  # 191

HIDDEN_SIZE = 256  # must match --hidden_size used at training
LATENT_DIM = 32  # must match --latent_dim used at training
MAX_STEPS = 1000  # must match --max_steps used at training


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL STATE
# Unlike MLP agents, GRU needs hidden state carried step-to-step.
# prev_action one-hot is also fed at every step — the GRU uses it to
# update its belief about what changed since the last observation.
# ─────────────────────────────────────────────────────────────────────────────
_MODEL = None  # LatentBeliefModel (eval mode)
_hidden = None  # GRU hidden  shape (1, 1, HIDDEN_SIZE)  — carries memory
_obs_buf = None  # deque of OBS_STACK raw obs arrays  — sliding window
_act_buf = None  # deque of N_PREV action indices     — action history
_prev_obs = None  # last obs seen, used for episode-reset detection
_prev_action = 2  # default FW (index 2), fed as one-hot to GRU
_step = 0  # steps taken this episode


# ─────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITION  (mirrors LatentBeliefModel in latent_ppo.py exactly)
# Architecture summary:
#   obs_encoder : ENC_INPUT_DIM → 256 → Tanh → LN → 128 → Tanh
#   prior_net   : (h + a_oh)         → 128 → Tanh → 2*LATENT_DIM
#   post_net    : (h + a_oh + obs_e) → 128 → Tanh → 2*LATENT_DIM
#   rnn (GRU)   : (z + a_oh + obs_e) → HIDDEN_SIZE   (batch_first=True)
#   policy_head : (h_new ‖ z) 288 → 256 → Tanh → ACTION_DIM
#   value_head  : (h_new ‖ z) 288 → 256 → Tanh → 1
#   decoder     : (h_new + z + a_oh) → 256 → Tanh → OBS_DIM  (world model)
#   reward_head : (h_new + z + a_oh) → 128 → Tanh → 1        (world model)
# ─────────────────────────────────────────────────────────────────────────────
def _load_once():
    global _MODEL
    if _MODEL is not None:
        return

    import torch
    import torch.nn as nn

    class LatentBeliefModel(nn.Module):
        def __init__(self):
            super().__init__()

            # ── observation encoder ──────────────────────────────────────
            self.obs_encoder = nn.Sequential(
                nn.Linear(ENC_INPUT_DIM, 256),
                nn.Tanh(),
                nn.LayerNorm(256),
                nn.Linear(256, 128),
                nn.Tanh(),
            )

            # ── prior:  predict z from history alone (no current obs) ───
            self.prior_net = nn.Sequential(
                nn.Linear(HIDDEN_SIZE + ACTION_DIM, 128),
                nn.Tanh(),
                nn.Linear(128, 2 * LATENT_DIM),  # outputs mu_p, logvar_p
            )

            # ── posterior: refine z using current obs embedding ──────────
            self.post_net = nn.Sequential(
                nn.Linear(HIDDEN_SIZE + ACTION_DIM + 128, 128),
                nn.Tanh(),
                nn.Linear(128, 2 * LATENT_DIM),  # outputs mu_q, logvar_q
            )

            # ── GRU: updates belief / hidden state ───────────────────────
            self.rnn = nn.GRU(
                LATENT_DIM + ACTION_DIM + 128,  # z + a_oh + obs_emb
                HIDDEN_SIZE,
                batch_first=True,
            )

            # ── world model heads (loaded but unused at inference) ────────
            self.decoder = nn.Sequential(
                nn.Linear(HIDDEN_SIZE + LATENT_DIM + ACTION_DIM, 256),
                nn.Tanh(),
                nn.Linear(256, OBS_DIM),
            )
            self.reward_head = nn.Sequential(
                nn.Linear(HIDDEN_SIZE + LATENT_DIM + ACTION_DIM, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )

            # ── actor-critic heads ───────────────────────────────────────
            self.policy_head = nn.Sequential(
                nn.Linear(HIDDEN_SIZE + LATENT_DIM, 256),
                nn.Tanh(),
                nn.Linear(256, ACTION_DIM),
            )
            self.value_head = nn.Sequential(
                nn.Linear(HIDDEN_SIZE + LATENT_DIM, 256),
                nn.Tanh(),
                nn.Linear(256, 1),
            )

        def init_hidden(self):
            import torch

            return torch.zeros(1, 1, HIDDEN_SIZE)  # (num_layers, batch, hidden)

        def step(self, obs_feat, prev_action_oh, hidden):
            """
            One inference step — deterministic (uses posterior mean mu_q,
            no sampling).  Matches model.step(..., deterministic=True).

            Args:
                obs_feat      : (1, ENC_INPUT_DIM) float tensor
                prev_action_oh: (1, ACTION_DIM)    float one-hot tensor
                hidden        : (1, 1, HIDDEN_SIZE) GRU hidden state

            Returns:
                logits  : (1, ACTION_DIM)
                hidden  : updated GRU hidden state
            """
            import torch

            # encode observation
            obs_emb = self.obs_encoder(obs_feat)  # (1, 128)

            # posterior — uses actual obs, so better estimate of z
            post_in = torch.cat(
                [hidden.squeeze(0), prev_action_oh, obs_emb], dim=-1
            )  # (1, 256+5+128)
            post_out = self.post_net(post_in)  # (1, 64)
            mu_q, _ = torch.chunk(post_out, 2, dim=-1)  # each (1, 32)

            # deterministic at inference: use posterior mean, no sampling
            z = mu_q  # (1, 32)

            # update GRU hidden state
            rnn_in = torch.cat([z, prev_action_oh, obs_emb], dim=-1)  # (1, 165)
            rnn_in = rnn_in.unsqueeze(1)  # (1, 1, 165)
            new_h, hidden = self.rnn(rnn_in, hidden)  # new_h (1,1,256)

            # belief = [h_new ‖ z]
            belief = torch.cat([new_h.squeeze(1), z], dim=-1)  # (1, 288)
            logits = self.policy_head(belief)  # (1, 5)

            return logits, hidden

    # ── locate checkpoint ────────────────────────────────────────────────
    submission_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(submission_dir, "latent_ppo_best.pth"),
        os.path.join(submission_dir, "weights.pth"),
    ]

    ckpt_path = None
    for c in candidates:
        if os.path.exists(c):
            ckpt_path = c
            break

    if ckpt_path is None:
        raise FileNotFoundError(
            f"No checkpoint found. Tried:\n" + "\n".join(f"  {c}" for c in candidates)
        )

    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = LatentBeliefModel()
    model.load_state_dict(ck["model"])  # key "model" set by agent.save()
    model.eval()
    _MODEL = model


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL ENCODER  (mirrors TemporalEncoder.augment() in latent_ppo.py)
# Encodes:
#   [obs_t, obs_{t-1}, obs_{t-2}, obs_{t-3}]   72   4-frame obs stack
#   obs_t - obs_{t-1}                           18   change / blink signal
#   onehot(a_{t-1}) ... onehot(a_{t-20})       100   20-step action history
#   step / max_steps                             1   episode progress
#                                              ───
#                                              191   = ENC_INPUT_DIM
# ─────────────────────────────────────────────────────────────────────────────
def _reset_buffers(first_obs: np.ndarray):
    """Initialise / re-initialise all episode state."""
    global _obs_buf, _act_buf, _step, _prev_action, _hidden
    z = first_obs.astype(np.float32)
    _obs_buf = deque([z.copy() for _ in range(OBS_STACK)], maxlen=OBS_STACK)
    _act_buf = deque([0] * N_PREV, maxlen=N_PREV)  # pad with FW (index 0)
    _step = 0
    _prev_action = 2  # FW index
    _hidden = _MODEL.init_hidden()  # fresh GRU state


def _encode(obs: np.ndarray) -> np.ndarray:
    """
    Build 191-dim input vector — same logic as TemporalEncoder.augment():
      stack  : [obs_t, obs_{t-1}, obs_{t-2}, obs_{t-3}]       72
      delta  : obs_t - obs_{t-1}  (blink/movement signal)      18
      hist   : one-hot action history over last N_PREV steps   100
      step_f : normalised step count                             1
    """
    # ── 1. obs stack  (72) ───────────────────────────────────────────────
    stack = np.concatenate(list(_obs_buf))  # obs_buf already has obs_t pushed

    # ── 2. delta  (18) ───────────────────────────────────────────────────
    # _obs_buf[-1] == obs_t (just pushed), _obs_buf[-2] == obs_{t-1}
    # We replicate encode_delta: obs_t - prev_obs (stored before push)
    # Since we push THEN encode (matching push_obs order), use the
    # second-to-last element as prev:
    buf_list = list(_obs_buf)
    prev_obs = buf_list[-2] if len(buf_list) >= 2 else buf_list[-1]
    delta = obs.astype(np.float32) - prev_obs  # (18,)

    # ── 3. action history  (100) ─────────────────────────────────────────
    hist = np.zeros(HIST_DIM, dtype=np.float32)
    for i, a in enumerate(_act_buf):
        hist[i * ACTION_DIM + a] = 1.0

    # ── 4. step feature  (1) ─────────────────────────────────────────────
    step_feat = np.array([min(1.0, _step / MAX_STEPS)], dtype=np.float32)

    return np.concatenate([stack, delta, hist, step_feat])  # (191,)


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE-RESET DETECTION
# The evaluator may NOT call reset() between episodes.
# We detect a new episode by a large jump in the binary observation vector.
# Threshold = 10 flipped bits works reliably for 18-bit binary obs.
# ─────────────────────────────────────────────────────────────────────────────
def _is_new_episode(obs: np.ndarray) -> bool:
    global _prev_obs
    if _prev_obs is None:
        _prev_obs = obs.copy()
        return True
    diff = np.sum(np.abs(obs.astype(np.float32) - _prev_obs.astype(np.float32)))
    _prev_obs = obs.copy()
    if diff > 10:
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API  (called by the evaluator)
# ─────────────────────────────────────────────────────────────────────────────
def reset():
    """
    Explicit reset — called by the evaluator at episode start (if supported).
    Clears _prev_obs so the next policy() call rebuilds all buffers from scratch.
    """
    global _prev_obs
    _load_once()
    _prev_obs = None  # lazy re-init triggered on first policy() call


def policy(obs: np.ndarray, rng) -> str:
    """
    Args:
        obs : np.ndarray shape (18,)  — raw 18-bit binary observation
        rng : np.random.Generator     — provided by evaluator (unused here)

    Returns:
        action string: one of "L45", "L22", "FW", "R22", "R45"

    How it works each step:
        1. Detect episode reset → reinitialise all buffers + GRU hidden
        2. Push obs into sliding window stack
        3. Build 191-dim augmented feature vector
        4. One-hot encode previous action
        5. Run GRU step → updated hidden state + logits
        6. Argmax logits → deterministic action (no sampling at eval)
        7. Store action for next step's one-hot + action history
    """
    import torch

    global _step, _prev_action, _hidden

    # ── 1. lazy model load ────────────────────────────────────────────────
    _load_once()

    # ── 2. episode-reset detection ────────────────────────────────────────
    if _obs_buf is None or _is_new_episode(obs):
        _reset_buffers(obs)

    # ── 3. push obs into stack THEN encode ───────────────────────────────
    # Push first so _obs_buf[-1] == obs_t  (matches TemporalEncoder.push_obs)
    _obs_buf.append(obs.astype(np.float32))
    _step += 1

    obs_feat = _encode(obs)  # (191,)  same as temporal.augment(obs)

    # ── 4. one-hot previous action ────────────────────────────────────────
    prev_a_oh = torch.zeros(1, ACTION_DIM)
    prev_a_oh[0, _prev_action] = 1.0  # shape (1, 5)

    # ── 5. GRU forward pass  (deterministic — posterior mean, argmax) ─────
    x = torch.FloatTensor(obs_feat).unsqueeze(0)  # (1, 191)
    with torch.no_grad():
        logits, _hidden = _MODEL.step(x, prev_a_oh, _hidden)
        # logits shape: (1, 5)

    # ── 6. deterministic action selection ────────────────────────────────
    action_idx = int(logits.argmax(dim=-1).item())

    # ── 7. update buffers AFTER selecting action ─────────────────────────
    _act_buf.append(action_idx)  # feeds into action history next step
    _prev_action = action_idx  # feeds into prev_action one-hot next step

    return ACTIONS[action_idx]
