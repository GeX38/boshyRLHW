"""RecoveryNet's shared lane encoder and dueling head for Boshy."""

import torch
from torch import nn
from torch.nn import functional as F

from .pixel_env import ACTIONS, FRAME_STACK


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.block(x)


class LaneQ(nn.Module):
    def __init__(self, dueling=True, width=96, n_actions=None):
        super().__init__()
        outputs = len(ACTIONS) if n_actions is None else n_actions
        self.register_buffer("position", torch.linspace(0, 1, 5).view(1, 5, 1))
        self.lane = nn.Sequential(
            nn.Linear(7 * 16 * (FRAME_STACK + 1) + 1, width),
            nn.ReLU(), Residual(width), nn.ReLU(),
        )
        self.context = nn.Sequential(
            nn.Linear(width * 2, width), nn.ReLU(), Residual(width), nn.ReLU(),
        )
        self.adv = nn.Sequential(
            nn.Linear(width * 2, width), nn.ReLU(), nn.Linear(width, outputs - 1),
        )
        self.wait = nn.Linear(width, 1)
        self.value = None
        if dueling:
            self.value = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, observation):
        return self.forward_pooled(self.pool_frames(observation))

    @staticmethod
    def pool_frames(observation):
        pixels = observation.float() / 255
        frames = F.avg_pool2d(pixels[:, :FRAME_STACK], 4)
        accent = F.max_pool2d(pixels[:, FRAME_STACK:], 4)
        tiles = torch.cat((frames, accent), dim=1).unflatten(2, (5, 4)).unflatten(4, (7, 4))
        return tiles.permute(0, 2, 4, 1, 3, 5).flatten(start_dim=2)

    def forward_pooled(self, strips):
        x = self.lane(torch.cat((strips, self.position.expand(strips.shape[0], -1, -1)), dim=-1))
        g = self.context(torch.cat((x.mean(dim=1), x.amax(dim=1)), dim=-1))
        shared = g[:, None, :].expand(-1, x.shape[1], -1)
        moving = self.adv(torch.cat((x, shared), dim=-1)).mean(dim=1)
        actions = torch.cat((self.wait(g), moving), dim=1)
        if self.value is None:
            return actions
        return self.value(g) + actions - actions.mean(dim=1, keepdim=True)
