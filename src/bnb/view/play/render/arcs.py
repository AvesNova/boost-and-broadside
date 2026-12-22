"""Circles and arcs, one instance each: the fields' core edges and the ships'
shield and energy rings all draw through this one program."""

import math

import moderngl
import numpy as np

from .programs import InstancedQuads

# Per instance: centre (2), radius, width in metres and in pixels, fill (4), line (4), arc
# middle and half span.
FORMAT = "2f 1f 2f 4f 4f 2f/i"
ATTRIBUTES = ("centre", "radius", "width", "fill", "line", "arc")
FLOATS = 15
CIRCLE = math.pi  # the half span of a whole circle


def arcs(count: int) -> np.ndarray:
    """A zeroed instance table (count, FLOATS) to fill: columns 0-1 centre, 2 radius, 3-4
    width (m, px), 5-8 fill, 9-12 line, 13-14 arc."""
    return np.zeros((count, FLOATS), np.float32)


class ArcProgram(InstancedQuads):
    """The one program for circles and arcs, from an instance table (`arcs`)."""

    def __init__(self, context: moderngl.Context) -> None:
        super().__init__(context, "arcs", (-1, -1, 1, -1, -1, 1, 1, 1), FORMAT, ATTRIBUTES)
