"""The typed tool methods are the one source of the tool schemas (`agent/toolset.py`)."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any, get_args

import pytest

from vlm_floorplan.agent import NEW_PLAN, TOOL_NAMES, FloorplanTools, call_tool
from vlm_floorplan.agent.sample_plan import sample_record
from vlm_floorplan.agent.toolset import LinkKind as LinkKindLiteral
from vlm_floorplan.agent.toolset import RoomType as RoomTypeLiteral
from vlm_floorplan.edits import OP_CLASSES, EditErrorCode
from vlm_floorplan.schema import GRID_MAX, MAX_ROOM_SIZE, LinkKind, RoomType

SCALAR_TYPES = {"string", "integer", "boolean"}
SNAPSHOT = Path(__file__).parent.parent / "fixtures" / "served_tool_schemas.json"


@pytest.fixture(scope="module")
def served() -> list[dict[str, Any]]:
    pytest.importorskip("transformers")
    from vlm_floorplan.agent import agent_tool_schemas

    return agent_tool_schemas()


def by_name(schemas: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {schema["function"]["name"]: schema["function"] for schema in schemas}


def test_the_served_schemas_match_the_reviewed_snapshot(served: list[dict[str, Any]]) -> None:
    """The served tool list is a protocol: SFT records, baselines and RL all depend on it.

    A change here changes what the model sees; review it and bump `t2g_prompt.PROMPT_VERSION`.
    Regenerate the snapshot after a deliberate change by writing
    `json.dumps(agent_tool_schemas(), indent=1, ensure_ascii=False)` plus a newline to
    `tests/fixtures/served_tool_schemas.json` (`uv run --group env python -c ...`).
    """
    assert served == json.loads(SNAPSHOT.read_text())


def test_the_served_schemas_ask_for_the_env_group_without_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vlm_floorplan.agent import agent_tool_schemas

    monkeypatch.setitem(sys.modules, "transformers.utils", None)
    with pytest.raises(ModuleNotFoundError, match="install the env group"):
        agent_tool_schemas()


def test_the_environment_the_harness_and_the_episodes_serve_the_generated_schemas(
    served: list[dict[str, Any]],
) -> None:
    from vlm_floorplan.agent import build_episode
    from vlm_floorplan.agent.tasks import candidate_tasks

    record = sample_record()
    task = candidate_tasks(record, "delete_room")[0]
    assert build_episode(record, task)["tools"] == served


def test_every_public_method_is_a_tool_and_every_tool_is_a_method() -> None:
    methods = [
        name for name, _ in inspect.getmembers(FloorplanTools, inspect.isfunction)
        if not name.startswith("_")
    ]  # fmt: skip
    assert sorted(methods) == sorted(TOOL_NAMES)
    assert list(TOOL_NAMES) == [NEW_PLAN, *OP_CLASSES]
    assert len(TOOL_NAMES) == 12


def test_the_enums_are_the_schema_values() -> None:
    assert list(get_args(RoomTypeLiteral)) == [member.value for member in RoomType]
    assert list(get_args(LinkKindLiteral)) == [member.value for member in LinkKind]


def test_every_argument_is_a_flat_described_scalar(served: list[dict[str, Any]]) -> None:
    for schema in served:
        assert json.loads(json.dumps(schema)) == schema
        function = schema["function"]
        assert function["description"]
        for name, prop in function["parameters"]["properties"].items():
            where = f"{function['name']}.{name}"
            assert prop["type"] in SCALAR_TYPES, where
            assert prop["description"], where
            assert not {"$ref", "anyOf", "allOf", "oneOf", "items", "properties"} & set(prop), where


def test_the_required_lists_leave_out_only_the_optional_label(served: list[dict[str, Any]]) -> None:
    tools = by_name(served)
    properties = {name: set(f["parameters"]["properties"]) for name, f in tools.items()}
    required = {name: set(f["parameters"]["required"]) for name, f in tools.items()}
    assert properties["add_room"] - required["add_room"] == {"label"}
    assert all(properties[name] == required[name] for name in tools if name != "add_room")
    assert properties["new_plan"] == {"plan"}
    assert properties["add_link"] == {"room_a", "room_b", "kind"}
    assert tools["add_link"]["parameters"]["properties"]["kind"]["enum"] == [
        "door",
        "opening",
        "wall",
    ]


def test_new_plan_describes_a_flat_compact_plan_with_a_size_per_room(
    served: list[dict[str, Any]],
) -> None:
    description = by_name(served)[NEW_PLAN]["parameters"]["properties"]["plan"]["description"]
    assert '{"rooms": [' in description
    assert '"size"' in description
    assert "floor" not in description


def test_the_served_schemas_carry_the_bounds_in_words(served: list[dict[str, Any]]) -> None:
    """`get_json_schema` drops min and max, so the descriptions have to say them."""
    add_room = by_name(served)["add_room"]["parameters"]["properties"]
    assert f"0 (left edge) to {GRID_MAX}" in add_room["x"]["description"]
    assert f"1 to {MAX_ROOM_SIZE}" in add_room["size"]["description"]
    assert "40 characters" in add_room["label"]["description"]
    assert not {"minimum", "maximum", "pattern", "maxLength"} & set(add_room["x"])


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("add_room", {"type": "kitchen", "x": GRID_MAX + 1, "y": 5, "size": 40}),
        ("add_room", {"type": "kitchen", "x": -1, "y": 5, "size": 40}),
        ("add_room", {"type": "kitchen", "x": 5, "y": 5, "size": 0}),
        ("add_room", {"type": "kitchen", "x": 5, "y": 5, "size": MAX_ROOM_SIZE + 1}),
        ("add_room", {"type": "kitchen", "x": 5, "y": 5, "size": 40, "label": "x" * 41}),
        ("move_room", {"room_id": "r1", "x": 5, "y": GRID_MAX + 1}),
        ("move_room", {"room_id": "kitchen", "x": 5, "y": 5}),
        ("set_room_size", {"room_id": "r1", "size": MAX_ROOM_SIZE + 1}),
        ("set_room_label", {"room_id": "r1", "label": "x" * 41}),
        ("delete_room", {"room_id": "r"}),
        ("add_room", {"type": "kitchen", "x": 5, "y": 5, "size": 40, "color": "red"}),
        ("add_room", {"type": "spa", "x": 5, "y": 5, "size": 40}),
    ],
)
def test_call_tool_refuses_what_the_schemas_cannot_bound(
    name: str, arguments: dict[str, Any]
) -> None:
    graph = sample_record().graph
    result = call_tool(graph, name, arguments)
    assert not result.applied
    assert result.graph == graph
    assert result.text.startswith(f"REJECTED ({EditErrorCode.INVALID_ARGUMENTS.value}):")


def test_call_tool_accepts_the_bounds_themselves() -> None:
    graph = sample_record().graph
    result = call_tool(
        graph, "add_room", {"type": "kitchen", "x": GRID_MAX, "y": 0, "size": MAX_ROOM_SIZE,
                            "label": "x" * 40},
    )  # fmt: skip
    assert result.applied


def test_the_methods_play_calls_through_call_tool_and_count_them() -> None:
    tools = FloorplanTools(sample_record().graph)
    assert tools.add_room("storage", 850, 850, 169).startswith("OK: added storage room r6")
    assert tools.version == 1
    assert tools.move_room("r6", 5000, 5).startswith("REJECTED (invalid_arguments)")
    assert (tools.calls, tools.rejected_calls, tools.last_applied, tools.version) == (
        2,
        1,
        False,
        1,
    )
    assert "Store" in tools.set_room_label("r6", "Store")
    assert tools.version == 2
