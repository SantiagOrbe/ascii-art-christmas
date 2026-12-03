import math
from dataclasses import dataclass
from enum import Enum


class Phase(str, Enum):
    GIFTING = "gifting"
    PLANTING = "planting"
    GROWING = "growing"
    DECORATING = "decorating"
    FINALE = "finale"


@dataclass(frozen=True)
class StoryState:
    phase: Phase
    progress: float
    tree_growth: float
    girl_planting: float
    step_back: float
    decoration: float
    lights: float
    star: float
    snowfall: float
    boy_jump: float
    girl_jump: float


def smoothstep(start, end, value):
    if end <= start:
        return float(value >= end)
    amount = min(max((value - start) / (end - start), 0.0), 1.0)
    return amount * amount * (3.0 - 2.0 * amount)


def _jump_pulse(elapsed, delay, period):
    active = elapsed - delay
    if active <= 0.0:
        return 0.0
    return max(0.0, math.sin(math.pi * (active % period) / period))


def story_state(elapsed, duration, finale_hold=30.0):
    progress = min(max(elapsed / duration, 0.0), 1.0)
    held = min(max(elapsed - duration, 0.0), finale_hold)
    if finale_hold > 0.0:
        settle = 1.0 - smoothstep(max(0.0, finale_hold - 0.8), finale_hold, held)
        boy_jump = _jump_pulse(held, 0.0, 1.8) * settle
        girl_jump = _jump_pulse(held, 0.65, 1.9) * settle
    else:
        boy_jump = girl_jump = 0.0
    if progress < 0.20:
        phase = Phase.GIFTING
    elif progress < 0.33:
        phase = Phase.PLANTING
    elif progress < 0.68:
        phase = Phase.GROWING
    elif progress < 0.84:
        phase = Phase.DECORATING
    else:
        phase = Phase.FINALE

    return StoryState(
        phase=phase,
        progress=progress,
        tree_growth=smoothstep(0.30, 0.69, progress),
        girl_planting=(
            smoothstep(0.19, 0.27, progress)
            * (1.0 - smoothstep(0.30, 0.40, progress))
        ),
        step_back=smoothstep(0.30, 0.49, progress),
        decoration=smoothstep(0.67, 0.88, progress),
        lights=smoothstep(0.71, 0.89, progress),
        star=smoothstep(0.79, 0.91, progress),
        snowfall=smoothstep(0.12, 0.34, progress),
        boy_jump=boy_jump,
        girl_jump=girl_jump,
    )
