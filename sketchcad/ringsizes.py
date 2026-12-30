"""Ring sizes to inner diameters. No GUI here, so the desktop and browser versions share it."""
from __future__ import annotations

import math

UK_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def ring_size_to_diameter(system: int, text: str) -> float | None:
    """Inner diameter (mm) from a ring size. 0 = US/Canada, 1 = UK/Australia, 2 = EU/ISO."""
    t = text.strip().upper().replace("½", ".5").replace(" ", "")
    try:
        if system == 0:                       # US: 0 -> 11.63 mm, +0.8128 mm per size
            return round(11.63 + 0.8128 * float(t), 2)
        if system == 2:                       # ISO 8653: size = inner circumference in mm
            return round(float(t) / math.pi, 2)
        half = t.endswith(".5")
        letter = t.rstrip(".5")[:1]
        if letter not in UK_LETTERS:
            return None
        us = (UK_LETTERS.index(letter) - UK_LETTERS.index("A")) / 2 + 0.5 + (0.25 if half else 0)
        return round(11.63 + 0.8128 * us, 2)
    except ValueError:
        return None
