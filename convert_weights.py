import torch
import torch.nn as nn


# 🔹 Load old weights
old_path = "weights.pth"  # change if needed
new_path = "converted_weights.pth"

old_state = torch.load(old_path, map_location="cpu")


# 🔥 Auto-detect architecture from old weights
in_dim = old_state["shared.0.weight"].shape[1]
h1_dim = old_state["shared.0.weight"].shape[0]
h2_dim = old_state["shared.2.weight"].shape[0]

print(f"Detected architecture: {in_dim} → {h1_dim} → {h2_dim}")


# 🔹 Define compatible DQN model
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, h1_dim),
            nn.ReLU(),
            nn.Linear(h1_dim, h2_dim),
            nn.ReLU(),
            nn.Linear(h2_dim, 5),  # ⚠️ set your action size if different
        )

    def forward(self, x):
        return self.net(x)


model = Net()
new_state = model.state_dict()


# 🔥 Mapping (shared → net)
mapping = {
    "shared.0.weight": "net.0.weight",
    "shared.0.bias": "net.0.bias",
    "shared.2.weight": "net.2.weight",
    "shared.2.bias": "net.2.bias",
}


# 🔹 Transfer weights
for old_k, new_k in mapping.items():
    if old_k in old_state:
        new_state[new_k] = old_state[old_k]
        print(f"✅ Copied {old_k} → {new_k}")
    else:
        print(f"❌ Missing key: {old_k}")


# 🔹 Load into model
model.load_state_dict(new_state)


# 🔹 Save new weights
torch.save(model.state_dict(), new_path)

print(f"\n🎯 SUCCESS: Converted weights saved to {new_path}")
