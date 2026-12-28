"""A neural network that reads a car's 3D surface and predicts the air pushing on it.

It takes any number of surface points, so it is not tied to the six slider sizes.
The design follows Transolver (Wu et al. 2024, https://arxiv.org/abs/2402.02366).
"""

import torch
from torch import nn

FIELDS = 4  # pressure, then friction in x, y and z


class GroupAttention(nn.Module):
    """Lets distant parts of the car affect each other.

    Comparing every point with every other would be far too slow. Instead each point
    joins a few learned groups, the groups swap information, and the points read it back.
    """

    def __init__(self, width, heads, groups):
        super().__init__()
        self.heads = heads
        self.join = nn.Linear(width // heads, groups)
        self.value = nn.Linear(width, width)
        self.swap = nn.Linear(width // heads, 3 * (width // heads), bias=False)
        self.out = nn.Linear(width, width)

    def forward(self, points, weight):
        batch, count, width = points.shape
        split = self.value(points).view(batch, count, self.heads, -1).transpose(1, 2)
        share = self.join(split).softmax(dim=-1)  # how much each point belongs to each group
        given = share if weight is None else share * weight[:, None]
        size = given.sum(dim=2).unsqueeze(-1)
        groups = given.transpose(2, 3) @ split / (size + 1e-5)
        query, key, value = self.swap(groups).chunk(3, dim=-1)
        groups = nn.functional.scaled_dot_product_attention(query, key, value)
        return self.out((share @ groups).transpose(1, 2).reshape(batch, count, width))


class Block(nn.Module):
    def __init__(self, width, heads, groups):
        super().__init__()
        self.before_attention = nn.LayerNorm(width)
        self.attention = GroupAttention(width, heads, groups)
        self.before_mix = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, points, weight):
        points = points + self.attention(self.before_attention(points), weight)
        return points + self.mix(self.before_mix(points))


class SurfaceNetwork(nn.Module):
    """Surface points in (position and outward direction), airflow and forces out.

    Returns the pressure and friction at every point, and one drag and lift per car.
    If the points are not spread evenly, give each one a weight for the area it stands for
    (cars, points, 1), with an average of 1.
    """

    def __init__(self, width=128, blocks=5, heads=4, groups=32):
        super().__init__()
        self.enter = nn.Sequential(nn.Linear(6, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.blocks = nn.ModuleList(Block(width, heads, groups) for _ in range(blocks))
        self.fields = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, FIELDS))
        self.forces = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2)
        )

    def forward(self, points, weight=None):
        points = self.enter(points)
        for block in self.blocks:
            points = block(points, weight)
        whole = points if weight is None else points * weight
        return self.fields(points), self.forces(whole.mean(dim=1))
