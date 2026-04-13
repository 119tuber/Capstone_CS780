"""
Submission template for PPO-trained model (Actor-Critic).
"""

import os
import numpy as np

ACTIONS = ("L45", "L22", "FW", "R22", "R45")

_MODEL = None


def _load_once():
    global _MODEL
    if _MODEL is not None:
        return

    submission_dir = os.path.dirname(__file__)
    wpath = os.path.join(submission_dir, "weights.pth")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # ✅ EXACT SAME ARCHITECTURE AS TRAINING
    class Net(nn.Module):
        def __init__(self):
            super().__init__()

            self.shared = nn.Sequential(
                nn.Linear(18, 256),
                nn.Tanh(),
                nn.Linear(256, 256),
                nn.Tanh(),
            )

            self.policy_head = nn.Sequential(
                nn.Linear(256, 256),
                nn.Tanh(),
                nn.Linear(256, 5),
            )

            self.value_head = nn.Sequential(
                nn.Linear(256, 256),
                nn.Tanh(),
                nn.Linear(256, 1),
            )

        def forward(self, x):
            features = self.shared(x)
            logits = self.policy_head(features)
            value = self.value_head(features)
            return logits, value

    model = Net()
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    model.eval()

    _MODEL = model


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    _load_once()

    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)

    with torch.no_grad():
        logits, _ = _MODEL(x)  # ignore value head
        probs = F.softmax(logits, dim=-1).squeeze(0).numpy()

    action = rng.choice(len(ACTIONS), p=probs)

    return ACTIONS[action]
