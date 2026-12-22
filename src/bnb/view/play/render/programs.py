"""Shader programs: GLSL 3.30 files next to the passes, `name.vert.glsl` and
`name.frag.glsl`. A line `#include "common.glsl"` pulls in the shared camera helpers.
`InstancedQuads` draws a program's quads from a table with one row per instance."""

import pathlib

import moderngl
import numpy as np

HERE = pathlib.Path(__file__).parent
INCLUDE = '#include "common.glsl"'


def source(name: str) -> str:
    """A GLSL file's text with `#include "common.glsl"` replaced by that file."""
    text = (HERE / name).read_text()
    return text.replace(INCLUDE, (HERE / "common.glsl").read_text())


def program(context: moderngl.Context, name: str, vertex: str | None = None) -> moderngl.Program:
    """The program built from `name.vert.glsl` (or `vertex.vert.glsl`) and
    `name.frag.glsl`."""
    return context.program(
        vertex_shader=source(f"{vertex or name}.vert.glsl"),
        fragment_shader=source(f"{name}.frag.glsl"),
    )


def set_uniforms(program: moderngl.Program, **values) -> None:
    """Set the uniforms the program has (the compiler drops the ones it does not use)."""
    for name, value in values.items():
        if name in program:
            uniform = program[name]
            if isinstance(value, np.ndarray):
                uniform.write(value.astype(np.float32).tobytes())
            else:
                uniform.value = value


class InstancedQuads:
    """A program that draws one quad per row of an instance table; its buffer grows to the
    largest table drawn."""

    def __init__(
        self,
        context: moderngl.Context,
        name: str,
        corners: tuple[float, ...],
        format: str,
        attributes: tuple[str, ...],
        capacity: int = 1024,
    ) -> None:
        """name: the shaders' file name; corners: the quad's x and y as a triangle strip, the
        attribute `corner`; format and attributes: a table row in moderngl's terms."""
        self.context = context
        self.program = program(context, name)
        self.corners = context.buffer(np.array(corners, np.float32).tobytes())
        self.format, self.attributes = format, attributes
        self.row_bytes = 4 * sum(int(part[0]) for part in format.removesuffix("/i").split())
        self.capacity = 0
        self._reserve(capacity)

    def _reserve(self, count: int) -> None:
        if count <= self.capacity:
            return
        if self.capacity:
            self.vertex_array.release()
            self.instances.release()
        self.capacity = max(count, 2 * self.capacity)
        self.instances = self.context.buffer(reserve=self.capacity * self.row_bytes, dynamic=True)
        self.vertex_array = self.context.vertex_array(
            self.program,
            [(self.corners, "2f", "corner"), (self.instances, self.format, *self.attributes)],
        )

    def draw(self, camera: dict, table: np.ndarray, **uniforms) -> None:
        """Draw the table's rows with the camera's uniforms and the program's own."""
        if len(table) == 0:
            return
        self._reserve(len(table))
        self.instances.orphan()  # fresh storage: no wait on the last frame's draw
        self.instances.write(np.ascontiguousarray(table, np.float32).tobytes())
        set_uniforms(self.program, **camera, **uniforms)
        self.vertex_array.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(table))
