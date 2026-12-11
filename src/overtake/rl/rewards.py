from __future__ import annotations
from dataclasses import dataclass
import numpy as np

STRATEGIES = ("inside", "outside", "exit")

@dataclass
class RewardWeights:
    """
    Weights of the reward terms.

    Attributes:
        progress:    per 10 m of own progress along the track.
        relative:    per metre gained on the other car.
        strategy:    per step spent outside the strategy's zone (should be <= 0).
        win:         once, when the controlled car finishes ahead by tau_min.
        collision:   once, at a collision (episode ends).
        off_track:   once, when the controlled car leaves the track (episode ends).
        zone_before: the strategy zone starts this far before the corner [m] (braking zone).
    """
    progress: float = 1.0
    relative: float = 0.2
    strategy: float = -0.2
    win: float = 20.0
    collision: float = -30.0
    off_track: float = -30.0
    zone_before: float = 100.0


def strategy_violation(strategy, s_me, d_me, s_other, d_other, track, length, zone_before=100.0) -> bool:
    """
    Whether the controlled car is outside the zone of its strategy at this step.

    Args:
        strategy:  "inside", "outside", "exit" or None.
        s_me, d_me, s_other, d_other: Frenet positions of the two cars [m].
        track:     CornerTrack (corner_start, corner_end, angle).
        length:    car length [m]: "alongside" means |s_me - s_other| < length.
        zone_before: the zone starts this far before the corner [m].

    Returns:
        bool. True if the step breaks the strategy.
    """
    if strategy is None:
        return False
    if strategy == "exit":
        # Getting ahead before the corner is over is not an exit pass.
        return s_me - s_other > 0.0 and s_me < track.corner_end
    in_zone = track.corner_start - zone_before <= s_me <= track.corner_end
    alongside = abs(s_me - s_other) < length
    if not (in_zone and alongside):
        return False
    inside_sign = np.sign(track.angle) if track.angle != 0 else 1.0   # left turn: inside = d > 0
    on_inside = (d_me - d_other) * inside_sign > 0.0
    if strategy == "inside":
        return not on_inside
    if strategy == "outside":
        return on_inside
    raise ValueError(f"Unknown strategy '{strategy}'. Known: {STRATEGIES} or None.")


def step_reward(w: RewardWeights, ds_me: float, ds_gap: float, violation: bool):
    """ Per-step terms. ds_gap = change of (s_me - s_other) during the step [m]. """
    return {"progress": w.progress * ds_me / 10.0,
            "relative": w.relative * ds_gap,
            "strategy": w.strategy if violation else 0.0}


def terminal_reward(w: RewardWeights, won: bool, collision: bool, off_track: bool):
    """ End-of-episode terms. """
    return {"win": w.win if won else 0.0,
            "collision": w.collision if collision else 0.0,
            "off_track": w.off_track if off_track else 0.0}

