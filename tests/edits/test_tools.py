from __future__ import annotations

import pytest

from vlm_floorplan.edits import (
    AddLink,
    EditApplied,
    EditErrorCode,
    EditRejected,
    MoveRoom,
    apply_tool_call,
    parse_tool_call,
)

from .helpers import sample_graph


def test_parse_tool_call_builds_the_op() -> None:
    op = parse_tool_call("add_link", {"room_a": "r1", "room_b": "r3", "kind": "door"})
    assert op == AddLink(room_a="r1", room_b="r3", kind="door")


def test_parse_tool_call_accepts_strings_for_numbers_like_the_xml_parser_may_send() -> None:
    op = parse_tool_call("move_room", {"room_id": "r1", "x": "250", "y": "300"})
    assert op == MoveRoom(room_id="r1", x=250, y=300)


def test_unknown_tool_lists_the_valid_ones() -> None:
    result = parse_tool_call("teleport", {})
    assert isinstance(result, EditRejected)
    assert result.error.code == EditErrorCode.UNKNOWN_TOOL
    assert "add_room" in result.error.message


@pytest.mark.parametrize(
    ("name", "arguments", "fragment"),
    [
        ("move_room", {"room_id": "r1", "x": 5}, "missing required argument 'y'"),
        ("move_room", {"room_id": "r1", "x": 5000, "y": 5}, "argument 'x'"),
        ("move_room", {"room_id": "kitchen", "x": 5, "y": 5}, "argument 'room_id'"),
        ("move_room", {"room_id": "r1", "x": 5, "y": 5, "z": 1}, "unknown argument 'z'"),
        ("add_link", {"room_a": "r1", "room_b": "r2", "kind": "window"}, "argument 'kind'"),
        ("add_exterior_door", {"room_id": "r1", "entrance": True}, "unknown argument 'entrance'"),
        ("add_room", {"type": "kitchen", "x": 5, "y": 5, "x1": 1}, "unknown argument 'x1'"),
    ],
)
def test_bad_arguments_become_a_readable_error(name: str, arguments: dict, fragment: str) -> None:
    result = parse_tool_call(name, arguments)
    assert isinstance(result, EditRejected)
    assert result.op is None
    assert result.error.code == EditErrorCode.INVALID_ARGUMENTS
    assert fragment in result.error.message
    assert result.error.message.startswith(f"Bad arguments for {name}:")
    assert "Value error" not in result.error.message


def test_an_op_field_in_the_arguments_cannot_change_the_tool() -> None:
    result = parse_tool_call("delete_room", {"room_id": "r1", "op": "move_room"})
    assert result.room_id == "r1"
    assert result.op == "delete_room"


def test_apply_tool_call_applies_and_rejects() -> None:
    graph = sample_graph()
    assert isinstance(apply_tool_call(graph, "delete_room", {"room_id": "r4"}), EditApplied)
    bad = apply_tool_call(graph, "add_link", {"room_a": "r0", "room_b": "r4", "kind": "door"})
    assert isinstance(bad, EditRejected)
    assert bad.error.code == EditErrorCode.NOT_ADJACENT
    assert apply_tool_call(graph, "delete_room", {}).error.code == EditErrorCode.INVALID_ARGUMENTS
