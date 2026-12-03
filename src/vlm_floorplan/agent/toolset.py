"""The agent's tools as typed methods: the one source of the tool schemas.

Every public method of `FloorplanTools` is one tool. Its signature and Google-style
docstring are the tool definition: `agent_tool_schemas()` reads them with
`transformers.utils.get_json_schema`, the same function TRL's GRPO trainer uses on an
`environment_factory` class. So the schemas served to vLLM, written into SFT records and
seen in RL are byte-identical.

`get_json_schema` keeps only `type`, `enum`, `description` and `nullable`, so value
bounds (0 to 1000, room ids like r3, 40-character labels) live in the descriptions and
are enforced by `call_tool`, which refuses a bad value with a `REJECTED` response.

Each method forwards to `vlm_floorplan.agent.tools.call_tool`, the same code path the
app uses, and returns the tool response text the model reads next. `version` counts the
applied changes, so the harness can tell which plan an observation shows.
"""

from __future__ import annotations

from typing import Any, Literal

from vlm_floorplan.agent.tools import call_tool
from vlm_floorplan.schema import FloorplanGraph

RoomType = Literal[
    "living",
    "kitchen",
    "dining",
    "bedroom",
    "bathroom",
    "entry",
    "storage",
    "utility",
    "terrace",
    "garage",
    "stairs",
    "other",
    "unknown",
]
LinkKind = Literal["door", "opening", "wall"]

TOOL_NAMES = (
    "new_plan",
    "add_room",
    "move_room",
    "set_room_size",
    "delete_room",
    "set_room_type",
    "set_room_label",
    "add_link",
    "remove_link",
    "set_link_kind",
    "add_exterior_door",
    "remove_exterior_door",
)


class FloorplanTools:
    """The plan being drawn, and the twelve tools that change it."""

    def __init__(self, graph: FloorplanGraph | None = None) -> None:
        self.graph = graph
        self.calls = 0
        self.rejected_calls = 0
        self.last_applied: bool | None = None
        self.version = 0

    def _run(self, name: str, **arguments: Any) -> str:
        assert self.graph is not None, "set a plan first"
        result = call_tool(self.graph, name, {k: v for k, v in arguments.items() if v is not None})
        self.graph = result.graph
        self.calls += 1
        self.rejected_calls += not result.applied
        self.last_applied = result.applied
        self.version += result.applied
        return result.text

    def new_plan(self, plan: str) -> str:
        """Draw a whole new plan, replacing the current one. Use it for a first draft or when nothing is worth keeping; change an existing plan with the other tools.

        Args:
            plan: The plan as compact JSON on one line: {"rooms": [{"id": "r0", "type": "living", "xy": [x, y], "size": s, "label": "optional", "entrance": true}], "links": [["r0", "r1", "door"]]}. Ids are r0, r1, ...; x and y are integers from 0 to 1000 (x to the right, y down); size is the radius of a circle with the room's area on the same grid; entrance marks a room an outside door opens into; a link kind is door, opening or wall.
        """
        return self._run("new_plan", plan=plan)

    def add_room(self, type: RoomType, x: int, y: int, size: int, label: str | None = None) -> str:
        """Add a new room. It starts with no links; connect it with add_link.

        Args:
            type: The room type.
            x: A point inside the room: horizontal position, an integer from 0 (left edge) to 1000.
            y: A point inside the room: vertical position, an integer from 0 (top edge) to 1000.
            size: The radius of a circle with the room's area, an integer from 1 to 500 on the same grid.
            label: The room's printed name, for example 'Master bedroom', at most 40 characters.
        """
        return self._run("add_room", type=type, x=x, y=y, size=size, label=label)

    def move_room(self, room_id: str, x: int, y: int) -> str:
        """Move a room. Its links, type and size stay as they are.

        Args:
            room_id: The room to move, for example r3.
            x: New horizontal position, an integer from 0 to 1000.
            y: New vertical position, an integer from 0 to 1000.
        """
        return self._run("move_room", room_id=room_id, x=x, y=y)

    def set_room_size(self, room_id: str, size: int) -> str:
        """Resize a room. Its position, links and type stay as they are.

        Args:
            room_id: The room to resize, for example r3.
            size: The new radius of a circle with the room's area, an integer from 1 to 500.
        """
        return self._run("set_room_size", room_id=room_id, size=size)

    def delete_room(self, room_id: str) -> str:
        """Delete a room and every link that touches it.

        Args:
            room_id: The room to delete, for example r3.
        """
        return self._run("delete_room", room_id=room_id)

    def set_room_type(self, room_id: str, type: RoomType) -> str:
        """Change a room's type, for example from storage to bathroom.

        Args:
            room_id: The room to change, for example r3.
            type: The new room type.
        """
        return self._run("set_room_type", room_id=room_id, type=type)

    def set_room_label(self, room_id: str, label: str) -> str:
        """Rename a room. An empty label removes the name.

        Args:
            room_id: The room to rename, for example r3.
            label: The new name, at most 40 characters; an empty string removes it.
        """
        return self._run("set_room_label", room_id=room_id, label=label)

    def add_link(self, room_a: str, room_b: str, kind: LinkKind) -> str:
        """Link two rooms that are not linked yet. Use kind 'wall' for two rooms next to each other; a door or opening needs that wall first, then set_link_kind.

        Args:
            room_a: One of the two rooms, for example r3.
            room_b: The other room.
            kind: Use 'wall'; change it afterwards with set_link_kind.
        """
        return self._run("add_link", room_a=room_a, room_b=room_b, kind=kind)

    def remove_link(self, room_a: str, room_b: str) -> str:
        """Remove the link between two rooms, so they are no longer adjacent. To close a door in a wall that stays, use set_link_kind with 'wall'.

        Args:
            room_a: One of the two rooms, for example r3.
            room_b: The other room.
        """
        return self._run("remove_link", room_a=room_a, room_b=room_b)

    def set_link_kind(self, room_a: str, room_b: str, kind: LinkKind) -> str:
        """Change how two linked rooms connect.

        Args:
            room_a: One of the two rooms, for example r3.
            room_b: The other room.
            kind: The new kind.
        """
        return self._run("set_link_kind", room_a=room_a, room_b=room_b, kind=kind)

    def add_exterior_door(self, room_id: str) -> str:
        """Mark that an outside door opens into a room (any outside door, not only the front door).

        Args:
            room_id: The room the outside door opens into, for example r3.
        """
        return self._run("add_exterior_door", room_id=room_id)

    def remove_exterior_door(self, room_id: str) -> str:
        """Remove the outside door from a room.

        Args:
            room_id: The room that has the outside door, for example r3.
        """
        return self._run("remove_exterior_door", room_id=room_id)


def agent_tool_schemas() -> list[dict[str, Any]]:
    """The tool list served to the model, in a fixed order, exactly as TRL would build it.

    Needs `transformers` (the `env` or `ml` group), imported here so that the plan, the tools
    and `call_tool` stay importable without it.
    """
    try:
        from transformers.utils import get_json_schema
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "the served tool schemas need transformers: install the env group"
            " (`uv sync --group env` or `uv run --group env ...`)"
        ) from error

    tools = FloorplanTools()
    return [get_json_schema(getattr(tools, name)) for name in TOOL_NAMES]
