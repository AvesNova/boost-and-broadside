"""Line segments, one instance each, a fixed width on screen with round ends: the
prediction overlays' paths and connectors draw through this one program."""

import moderngl
import numpy as np

from .programs import InstancedQuads

# Per instance: start (2), end (2), width in pixels, colour (4).
FORMAT = "2f 2f 1f 4f/i"
ATTRIBUTES = ("start", "end", "width_pixels", "tint")
FLOATS = 9


def segments(count: int) -> np.ndarray:
    """A zeroed instance table (count, FLOATS) to fill: columns 0-1 start, 2-3 end (m), 4
    width (px), 5-8 colour."""
    return np.zeros((count, FLOATS), np.float32)


class LinesPass(InstancedQuads):
    """The one program for line segments, from an instance table (`segments`)."""

    def __init__(self, context: moderngl.Context) -> None:
        super().__init__(context, "lines", (0, -1, 1, -1, 0, 1, 1, 1), FORMAT, ATTRIBUTES)
