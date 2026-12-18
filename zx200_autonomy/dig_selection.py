"""Select cuts in the gridded /area_pc terrain of the Opera loading scene."""
import math
from typing import NamedTuple

import numpy as np


# Median post-cut elevation relative to the ZX200 global pose, sampled in the
# center of the excavation in the 2026-12-17 09:25 bag (metres).
RADIUS = np.arange(5.1, 9.11, .4)
FLOOR = np.array([-1.693, -1.918, -1.907, -1.889, -1.667, -1.926,
                  -2.087, -2.068, -1.851, -1.572, -1.422])
BOOM_OFFSETS = (0., .018, -.018)
CELL_AREA = .2 ** 2


class Cut(NamedTuple):
    yaw: float
    boom: float
    available: float
    score: float


def cut_candidates(points, pose, efficiency):
    """Rank fully observed bucket strips by expected delivered volume."""
    x, y, z, heading = pose
    dx, dy = points[:, 0] - x, points[:, 1] - y
    # Evaluate central headings first to break ties without unnecessary swing.
    headings = sorted(range(-26, 27, 2), key=abs)
    for deg in headings:
        yaw = math.radians(deg)
        c, s = math.cos(heading + yaw), math.sin(heading + yaw)
        along = dx*c + dy*s
        across = -dx*s + dy*c
        mask = (along >= RADIUS[0]) & (along <= RADIUS[-1]) & (abs(across) <= .65)
        # The scene samples a regular 20 cm grid. Reject incomplete swaths.
        if mask.sum() * CELL_AREA < .9 * (RADIUS[-1] - RADIUS[0]) * 1.3:
            continue
        radius = along[mask]
        surface = points[mask, 2] - z
        floor = np.interp(radius, RADIUS, FLOOR)
        # Estimate the change in tooth height from a small boom pitch change.
        # Limit usable material to the observed cutting-depth range.
        for boom in BOOM_OFFSETS:
            depth = np.clip(surface - floor + radius * math.sin(boom), 0., .68)
            available = float(depth.sum() * CELL_AREA)
            score = available * efficiency[boom]
            yield Cut(yaw, boom, available, score)


def best_cut(points, pose, efficiency):
    return max(cut_candidates(points, pose, efficiency), key=lambda cut: cut.score, default=None)


def footprint_heights(points, pose, cut):
    """Index observed heights in the selected cut by map grid cell."""
    x, y, _, heading = pose
    c, s = math.cos(heading + cut.yaw), math.sin(heading + cut.yaw)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    along = dx*c + dy*s
    inside = (along >= RADIUS[0]) & (along <= RADIUS[-1]) & (abs(-dx*s + dy*c) <= .65)
    return {(round(float(px)/.2), round(float(py)/.2)): float(pz)
            for px, py, pz in points[inside]}


def removed_volume(before, after):
    cells = before.keys() & after.keys()
    if not cells or len(cells) < .9 * len(before):
        return None
    return max(0., sum(before[k] - after[k] for k in cells) * CELL_AREA)
