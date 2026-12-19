"""Lighting and material for the 3D preview: presets, metals (colour and density) and the numbers
the preview shader needs. Pure Python, so it is easy to test without OpenGL.

Directions are azimuth / elevation in degrees. With follow_camera on, they are relative to the
screen (azimuth 0 = from the viewer, + = from the right; elevation + = from above). With it off,
the lights are fixed to the model like lamps over a bench (azimuth 0 = from the front view's side,
90 = from the right side, elevation 90 = straight overhead), so turning the model moves the
reflections across its surface, the way a jeweller turns a piece under the lamp.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

# name: (preview colour RGB 0..1, density g/cm³). Densities are typical values; real alloys vary
# by a few percent with the maker's recipe.
METALS = {
    "18k yellow gold": ((1.00, 0.76, 0.33), 15.5),
    "14k yellow gold": ((0.98, 0.77, 0.40), 13.1),
    "22k yellow gold": ((1.00, 0.72, 0.25), 17.8),
    "9k yellow gold": ((0.95, 0.78, 0.46), 11.1),
    "18k rose gold": ((0.97, 0.63, 0.50), 15.1),
    "14k rose gold": ((0.96, 0.66, 0.54), 13.0),
    "18k white gold": ((0.87, 0.86, 0.82), 15.8),
    "14k white gold": ((0.86, 0.85, 0.81), 12.9),
    "Platinum 950": ((0.84, 0.84, 0.86), 20.7),
    "Palladium 950": ((0.80, 0.79, 0.77), 12.0),
    "Sterling silver": ((0.95, 0.95, 0.95), 10.36),
    "Fine silver": ((0.97, 0.97, 0.97), 10.49),
    "Brass": ((0.88, 0.72, 0.38), 8.5),
    "Bronze": ((0.80, 0.55, 0.32), 8.8),
    "Titanium": ((0.62, 0.60, 0.58), 4.5),
}
MODES = ("metal", "zebra", "clay")
BACKGROUNDS = {"Dark": "#0b0d0e", "Grey": "#5a5e62", "White": "#f2f2f0"}


@dataclass
class Lighting:
    preset: str = "Studio"
    mode: str = "metal"          # metal (polished), zebra (reflection stripes), clay (matte form)
    follow_camera: bool = True   # lights turn with the view (True) or stay fixed to the model
    key_az: float = 40.0
    key_el: float = 38.0
    key: float = 0.9             # main light strength
    gloss: float = 60.0          # highlight sharpness: high = small crisp highlights
    rim: float = 0.35            # second light from the opposite side
    env: float = 0.55            # surroundings reflected in the metal (bright above, dark below)
    ambient: float = 0.15
    exposure: float = 1.0
    stripes: int = 8             # zebra stripes over the sky
    metal: str = "18k yellow gold"
    background: str = "Dark"

    @classmethod
    def from_dict(cls, d: dict | None) -> "Lighting":
        names = {f.name for f in fields(cls)}
        lt = cls(**{k: v for k, v in (d or {}).items() if k in names})
        if lt.mode not in MODES:
            lt.mode = "metal"
        if lt.metal not in METALS:
            lt.metal = "18k yellow gold"
        if lt.background not in BACKGROUNDS:
            lt.background = "Dark"
        return lt

    def to_dict(self) -> dict:
        return asdict(self)

    def apply_preset(self, name: str) -> None:
        for k, v in PRESETS[name].items():
            setattr(self, k, v)
        self.preset = name

    @property
    def colour(self):
        return METALS[self.metal][0]

    @property
    def density(self) -> float:
        return METALS[self.metal][1]

    def uniforms(self, view_rot: np.ndarray | None = None) -> list[float]:
        """The 17 numbers of the shader's u_p array. view_rot: the 3×3 rotation part of the
        camera's view matrix (world -> eye), needed when the lights are fixed to the model."""
        key = _dir(self.key_az, self.key_el, self.follow_camera)
        rim = _dir(self.key_az + 180.0, max(-10.0, self.key_el * 0.4), self.follow_camera)
        if self.follow_camera or view_rot is None:
            up = np.array([0.0, 1.0, 0.0])
            if not self.follow_camera:          # no camera yet: treat world Z as screen up
                key, rim = _world_to_screenish(key), _world_to_screenish(rim)
        else:
            R = np.asarray(view_rot, float)
            up, key, rim = R @ np.array([0.0, 0.0, 1.0]), R @ key, R @ rim
        vals = [*_unit(up), *_unit(key), *_unit(rim), self.key, self.gloss, self.rim, self.env,
                self.ambient, self.exposure, float(MODES.index(self.mode)), float(self.stripes)]
        return [float(x) for x in vals]


def _dir(az: float, el: float, screen: bool) -> np.ndarray:
    a, e = math.radians(az), math.radians(el)
    if screen:    # eye space: x right, y up, z towards the viewer
        return np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    # model space: X right, Y away from the front view, Z up; azimuth 0 = from the front (-Y)
    return np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def _world_to_screenish(v: np.ndarray) -> np.ndarray:
    return np.array([v[0], v[2], -v[1]])


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


PRESETS = {
    "Studio": dict(mode="metal", key_az=40.0, key_el=38.0, key=0.9, gloss=60.0, rim=0.35, env=0.55,
                   ambient=0.15, exposure=1.0),
    "Soft box": dict(mode="metal", key_az=25.0, key_el=45.0, key=0.6, gloss=14.0, rim=0.25, env=0.75,
                     ambient=0.22, exposure=1.0),
    "Bench lamp": dict(mode="metal", key_az=10.0, key_el=70.0, key=1.2, gloss=90.0, rim=0.12, env=0.35,
                       ambient=0.10, exposure=1.0),
    "Dark field": dict(mode="metal", key_az=-50.0, key_el=25.0, key=1.2, gloss=70.0, rim=0.9, env=0.25,
                       ambient=0.04, exposure=1.1),
    "Zebra stripes": dict(mode="zebra", stripes=8),
    "Clay (form only)": dict(mode="clay", key_az=35.0, key_el=40.0, key=0.9, ambient=0.25, env=0.5,
                             exposure=1.0),
}


def weight_grams(volume_mm3: float, metal: str) -> float:
    """Weight of a solid of this volume cast in the metal (mm³ × g/cm³ / 1000)."""
    return volume_mm3 * METALS[metal][1] / 1000.0
