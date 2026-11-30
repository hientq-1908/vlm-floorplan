from __future__ import annotations

import json
from typing import Any

import pytest

from vlm_floorplan.agent import (
    TASK_KINDS,
    DeleteRoomTask,
    DrawPlanTask,
    build_episode,
)
from vlm_floorplan.agent.episode import sample_episodes
from vlm_floorplan.agent.sample_plan import sample_record
from vlm_floorplan.agent.tasks import candidate_tasks
from vlm_floorplan.record import PlanRecord

pytestmark = pytest.mark.usefixtures("needs_transformers")

RECORD = sample_record()


def roles(episode: dict[str, Any]) -> list[str]:
    return [message["role"] for message in episode["messages"]]


def test_a_delete_room_episode_alternates_one_call_and_one_response() -> None:
    episode = build_episode(RECORD, DeleteRoomTask("r1"))
    middle = roles(episode)[2:-1]
    assert roles(episode)[:2] == ["system", "user"]
    assert middle == ["assistant", "tool"] * (len(middle) // 2)
    assert roles(episode)[-1] == "assistant"
    assert episode["reward"] == pytest.approx(1.0)


def test_every_tool_turn_has_reasoning_and_exactly_one_call() -> None:
    episode = build_episode(RECORD, DeleteRoomTask("r1"))
    calling = [m for m in episode["messages"] if m.get("tool_calls")]
    assert len(calling) == 5  # add_room, three add_link, one set_link_kind for the door
    for message in calling:
        assert message["content"] == ""
        assert message["reasoning_content"]
        assert len(message["tool_calls"]) == 1
        assert isinstance(message["tool_calls"][0]["function"]["arguments"], dict)


def test_tool_messages_carry_the_real_environment_response() -> None:
    episode = build_episode(RECORD, DeleteRoomTask("r1"))
    tools = [m for m in episode["messages"] if m["role"] == "tool"]
    assert tools[0]["name"] == "add_room"
    assert tools[0]["content"].startswith("OK: added bathroom room r6 at (500, 200).\nWarning")
    assert all(m["content"].startswith("OK:") for m in tools)


def test_the_final_turn_is_a_reply_without_a_call() -> None:
    final = build_episode(RECORD, DeleteRoomTask("r1"))["messages"][-1]
    assert "tool_calls" not in final
    assert final["content"]
    assert final["reasoning_content"]


def test_the_draw_plan_episode_is_one_new_plan_call() -> None:
    episode = build_episode(RECORD, DrawPlanTask())
    calls = [m["tool_calls"][0]["function"] for m in episode["messages"] if m.get("tool_calls")]
    assert [call["name"] for call in calls] == ["new_plan"]
    assert set(json.loads(calls[0]["arguments"]["plan"])) == {"rooms", "links"}
    assert episode["reward"] == pytest.approx(1.0)


def test_the_record_carries_all_twelve_tools_and_is_json() -> None:
    episode = build_episode(RECORD, DeleteRoomTask("r1"))
    assert len(episode["tools"]) == 12
    assert json.loads(json.dumps(episode)) == episode


def test_sample_episodes_covers_every_task_kind_and_is_reproducible() -> None:
    first = sample_episodes([RECORD], per_kind=2, seed=3)
    assert {episode["task"] for episode in first} == set(TASK_KINDS)
    assert first == sample_episodes([RECORD], per_kind=2, seed=3)
    assert all(episode["reward"] == pytest.approx(1.0) for episode in first)


def _with_long_label(room_id: str) -> PlanRecord:
    """The sample plan with one room named past add_room's 40-character label limit."""
    graph = RECORD.graph
    floors = [
        floor.model_copy(
            update={
                "rooms": [
                    room.model_copy(update={"label": "x" * 41}) if room.id == room_id else room
                    for room in floor.rooms
                ]
            }
        )
        for floor in graph.floors
    ]
    return RECORD.model_copy(update={"graph": graph.model_copy(update={"floors": floors})})


def test_an_episode_whose_scripted_call_is_refused_is_not_built() -> None:
    with pytest.raises(ValueError, match="add_room was refused"):
        build_episode(_with_long_label("r5"), DeleteRoomTask("r5"))


def test_delete_room_tasks_skip_rooms_add_room_would_refuse() -> None:
    tasks = candidate_tasks(_with_long_label("r5"), "delete_room")
    assert "r5" not in {task.room_id for task in tasks}
    assert tasks


def _without_size(room_id: str) -> PlanRecord:
    graph = RECORD.graph
    floors = [
        floor.model_copy(
            update={
                "rooms": [
                    room.model_copy(update={"size": None}) if room.id == room_id else room
                    for room in floor.rooms
                ]
            }
        )
        for floor in graph.floors
    ]
    return RECORD.model_copy(update={"graph": graph.model_copy(update={"floors": floors})})


def _without_wall() -> PlanRecord:
    graph = RECORD.graph.model_copy(update={"exterior_wall": None})
    return RECORD.model_copy(update={"graph": graph})


@pytest.mark.parametrize("kind", TASK_KINDS)
def test_a_plan_with_a_sizeless_room_yields_no_tasks(kind: str) -> None:
    assert candidate_tasks(RECORD, kind)
    assert candidate_tasks(_without_size("r2"), kind) == []


@pytest.mark.parametrize("kind", TASK_KINDS)
def test_a_plan_without_an_exterior_wall_yields_no_tasks(kind: str) -> None:
    assert candidate_tasks(RECORD, kind)
    assert candidate_tasks(_without_wall(), kind) == []


def test_the_delete_room_request_gives_the_size_add_room_uses() -> None:
    episode = build_episode(RECORD, DeleteRoomTask("r5"))
    request = episode["messages"][1]["content"].split("Request: ")[1]
    assert request.startswith("Add a storage room at (850, 850), size 169.")
    add_room = episode["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert add_room["size"] == 169


def test_the_delete_room_reply_lists_the_links_in_plain_english() -> None:
    final = build_episode(RECORD, DeleteRoomTask("r5"))["messages"][-1]
    assert final["content"] == (
        "Added the storage room at (850, 850). It has a shared wall with r3 (living)"
        " and a door to r4 (entry)."
    )
