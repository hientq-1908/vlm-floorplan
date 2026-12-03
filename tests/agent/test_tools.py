from __future__ import annotations

import json

import pytest

from vlm_floorplan.agent import NEW_PLAN, call_tool
from vlm_floorplan.agent.sample_plan import sample_record
from vlm_floorplan.compact import to_compact
from vlm_floorplan.edits import summarize_graph
from vlm_floorplan.schema import Floor, FloorplanGraph


def empty_plan() -> FloorplanGraph:
    graph = sample_record().graph
    return FloorplanGraph(
        floors=[Floor(floor=1, rooms=[], links=[])],
        image=graph.image,
        exterior_wall=graph.exterior_wall,
    )


def test_new_plan_replaces_the_plan_and_keeps_the_image_size_and_the_wall() -> None:
    target = sample_record().graph
    result = call_tool(empty_plan(), NEW_PLAN, {"plan": to_compact(target)})
    assert result.applied
    assert result.graph == target
    assert result.graph.exterior_wall == target.exterior_wall
    assert result.text == "OK: replaced the plan with a new one.\n" + summarize_graph(target)


def test_new_plan_ignores_a_wall_the_model_tries_to_write() -> None:
    target = sample_record().graph
    plan = json.loads(to_compact(target)) | {"exterior_wall": [[1, 1], [2, 2], [3, 3]]}
    result = call_tool(empty_plan(), NEW_PLAN, {"plan": json.dumps(plan)})
    assert result.applied
    assert result.graph.exterior_wall == target.exterior_wall


@pytest.mark.parametrize(
    ("plan", "fragment"),
    [
        ("this is not json", "not valid"),
        ('{"rooms":[],"links":[]}', "no rooms"),
        (
            '{"rooms":[{"id":"r0","type":"kitchen","xy":[1,1],"size":9}],"links":[["r0","r9","door"]]}',
            "r9",
        ),
        ('{"rooms":[{"id":"r0","type":"kitchen","xy":[5000,1],"size":9}],"links":[]}', "not valid"),
        ('{"floors":[{"floor":1,"rooms":[],"links":[]}]}', 'no "floors"'),
        ('{"rooms":[{"id":"r0","type":"kitchen","xy":[1,1],"size":0}],"links":[]}', "size"),
        ('{"rooms":[{"id":"r3","type":"kitchen","xy":[1,1]}],"links":[]}', "room 'r3' has no"),
    ],
)
def test_new_plan_rejects_an_invalid_plan_and_leaves_the_plan_alone(
    plan: str, fragment: str
) -> None:
    before = sample_record().graph
    result = call_tool(before, NEW_PLAN, {"plan": plan})
    assert not result.applied
    assert result.graph == before
    assert result.text.startswith("REJECTED (invalid_plan):")
    assert fragment in result.text
    assert "The plan was not changed.\n" + summarize_graph(before) in result.text
    assert result.text.endswith(summarize_graph(before))


@pytest.mark.parametrize("arguments", [{}, {"plan": 5}, {"plan": "{}", "extra": "x"}])
def test_new_plan_rejects_bad_arguments(arguments: dict) -> None:
    result = call_tool(empty_plan(), NEW_PLAN, arguments)
    assert not result.applied
    assert result.text.startswith("REJECTED (invalid_arguments):")


def test_edit_tools_go_through_the_shared_edit_path() -> None:
    graph = sample_record().graph
    ok = call_tool(graph, "set_link_kind", {"room_a": "r0", "room_b": "r1", "kind": "door"})
    assert ok.applied
    assert ok.text.startswith("OK: changed the link between r0 and r1 from wall to door.\nplan: 6")
    assert ok.text.endswith(
        "r0-r1 door, r1-r2 wall, r0-r3 door, r1-r3 door, r2-r3 opening,"
        " r2-r4 door, r3-r4 door, r3-r5 wall, r4-r5 door"
    )
    bad = call_tool(graph, "add_link", {"room_a": "r0", "room_b": "r2", "kind": "door"})
    assert not bad.applied
    assert bad.graph == graph
    assert bad.text.startswith("REJECTED (not_adjacent):")
    assert bad.text.endswith(summarize_graph(graph))
