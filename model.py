import torch
import torch.nn as nn
import torch.nn.functional as F

# -------- Squash Function -------- #
def squash(s):
    norm = torch.norm(s, dim=-1, keepdim=True)
    return (norm**2 / (1 + norm**2)) * (s / (norm + 1e-8))

# -------- Capsule Layer -------- #
class CapsuleLayer(nn.Module):
    def __init__(self, num_capsules, in_dim, out_dim, num_routes):
        super().__init__()

        self.num_capsules = num_capsules
        self.num_routes = num_routes

        self.W = nn.Parameter(
            0.01 * torch.randn(1, num_routes, num_capsules, out_dim, in_dim)
        )

    def forward(self, x):
        batch_size = x.size(0)

        x = x.unsqueeze(2).unsqueeze(4)
        W = self.W.repeat(batch_size, 1, 1, 1, 1)

        u_hat = torch.matmul(W, x).squeeze(-1)

        b = torch.zeros(batch_size, self.num_routes, self.num_capsules)

        for i in range(3):  # routing iterations
            c = F.softmax(b, dim=2)
            s = (c.unsqueeze(-1) * u_hat).sum(dim=1)
            v = squash(s)

            if i < 2:
                b = b + (u_hat * v.unsqueeze(1)).sum(dim=-1)

        return v

# -------- Full CapsNet -------- #
class CapsNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv1d(64, 64, kernel_size=13)
        self.primary = nn.Linear(64, 8)

        self.digit_caps = CapsuleLayer(
            num_capsules=2,
            in_dim=8,
            out_dim=16,
            num_routes=48
        )

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = torch.mean(x, dim=2)

        primary = self.primary(x)
        primary = primary.view(-1, 48, 8)

        digit_caps = self.digit_caps(primary)

        probs = torch.norm(digit_caps, dim=-1)
        return probs