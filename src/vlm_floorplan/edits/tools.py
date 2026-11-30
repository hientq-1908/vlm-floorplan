"""Edit ops as model tools: tool calls in.

`parse_tool_call` / `apply_tool_call` turn a tool name plus an arguments dict into an op,
and bad arguments become a typed, readable error instead of an exception.
The op models enforce the value bounds that the served schemas cannot carry.
The served schemas themselves come from the typed tool methods in `agent/toolset.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from vlm_floorplan.edits.apply import apply_op
from vlm_floorplan.edits.ops import EDIT_OP_ADAPTER, OP_CLASSES, EditOp
from vlm_floorplan.edits.outcome import EditError, EditErrorCode, EditOutcome, EditRejected
from vlm_floorplan.schema import FloorplanGraph


def format_validation_error(err: ValidationError, tool: str | None = None) -> str:
    """Pydantic's error list as plain sentences a model can act on."""
    parts = []
    for item in err.errors(include_url=False):
        # pydantic prefixes the location with the union tag (the tool name) and the
        # discriminator field is internal, so neither is named to the model.
        path = ".".join(str(p) for p in item["loc"] if p not in ("op", tool))
        kind = item["type"]
        if kind == "missing":
            parts.append(f"missing required argument '{path}'")
        elif kind == "extra_forbidden":
            parts.append(f"unknown argument '{path}'")
        else:
            message = item["msg"].removeprefix("Value error, ")
            parts.append(f"argument '{path}': {message}" if path else message)
    return "; ".join(parts)


def parse_tool_call(name: str, arguments: Mapping[str, Any]) -> EditOp | EditRejected:
    """Build an op from a model's tool call, or explain what is wrong with the call."""
    if name not in OP_CLASSES:
        valid = ", ".join(OP_CLASSES)
        error = EditError(
            EditErrorCode.UNKNOWN_TOOL, f"There is no tool '{name}'. Tools are: {valid}."
        )
        return EditRejected(error)
    try:
        return EDIT_OP_ADAPTER.validate_python({**arguments, "op": name})
    except ValidationError as err:
        message = f"Bad arguments for {name}: {format_validation_error(err, name)}."
        return EditRejected(EditError(EditErrorCode.INVALID_ARGUMENTS, message))


def apply_tool_call(graph: FloorplanGraph, name: str, arguments: Mapping[str, Any]) -> EditOutcome:
    """Parse a tool call and apply it: the one-line entry point for the agent loop."""
    op = parse_tool_call(name, arguments)
    if isinstance(op, EditRejected):
        return op
    return apply_op(graph, op)
