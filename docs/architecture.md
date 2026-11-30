# Architecture

This page explains how vlm-floorplan is put together and why.
It is written for someone learning the project, so most sections say not only what was chosen but also what the alternative was.

## What the product does

A user captures a floorplan image, or describes a plan in words.
A room graph comes out.
Rooms are nodes, and connections between rooms are edges.
The user then edits the graph, either by chatting ("open the kitchen to the living room") or by dragging nodes and links in a UI.
The output of the whole system is the graph.

One text-only language model, Qwen3-4B-Thinking-2507, does the work with two LoRA adapters:

- **Perception** reads an image.
  A frozen vision encoder (the DeepEncoder released with DeepSeek-OCR) turns a 1024x1024 image into 256 tokens, one per cell of a 16x16 grid.
  A trained projector maps them into the language model.
  The perception adapter writes the graph as compact JSON.
- **The agent** draws and edits the graph with tool calls, from a text plan and the user's request.
  It never sees pixels.

Three rules shape everything else:

- Walls and geometry are never edited.
  The model reads them once, during perception, and after that only the graph exists.
- Perception and editing are trained and evaluated separately.
- The agent learns from trajectories collected in the same environment and harness that the app runs, so what it practices is what it does.

```text
image --[encoder + projector + perception LoRA]--> FloorplanGraph
text request --------------------------------------------+
                                                         v
          LangGraph harness <--> OpenEnv drawing environment (plan, tools, validator, reward)
                 ^                         ^
        model endpoint (agent LoRA)   chat or drag
```

"Drawing" means building or changing the graph only through tool calls against the environment's plan.
The default is a whole draft in one `new_plan` call, then refinement with the eleven edit tools.
Rendered pictures of the graph are for people, never for the agent.
Finished episodes are later checked by an offline audit (decision 9), which re-filters training data and becomes the reward for RL; the agent never sees it.

## The graph schema

The schema lives in `src/vlm_floorplan/schema.py`.
It is the contract between every part of the project: converters, the viewer, the model's output parser, and the edit tools (`docs/edit-operations.md`).

```text
FloorplanGraph { floors: [Floor], image: {w, h}, exterior_wall: [[x, y], ...] | None }
Floor          { floor: int, rooms: [Room], links: [Link] }
Room           { id: "r<n>", type, label?, xy: [x, y], size?, entrance? }
Link           { a: room id, b: room id, kind: door | opening | wall }
```

Each choice has a reason.

**Coordinates are integers from 0 to 1000 on the image the model saw.**
They do not depend on the image's pixel size, so one model can read images of any resolution.
The grid matches the convention Qwen3-VL documents for grounding ("relative coordinates ranging from 0 to 1000").
The Qwen3.5-4B model card does not say this, so the zero-shot baseline (the earlier milestone M2) checks that the base model uses the same grid.
Integers keep the output short: every digit is a token.

**`xy` is a point inside the room, not its centroid.**
The centroid of an L-shaped room can lie outside it.
The converters use shapely's `representative_point()`, which always lies inside the polygon.
This also gives a simple evaluation rule: a predicted room matches the ground-truth room whose polygon contains the predicted point, with no matching heuristic.
That is why `PlanRecord` keeps the room polygons even though the model only outputs points.

**A room has a size, the radius of a circle with its area; the plan has an exterior wall.**
`size` (1 to 500, on the same grid as `xy`) tells the model how big a room is without a box and without a metre scale, so it works for every source.
It is optional in the graph, because the converters do not write it yet, but the model-facing forms carry it: the plan text, `new_plan` and `add_room` require it, and `set_room_size` changes it.
So tasks (`agent/tasks.py`) are only built from plans where every room has a size and the exterior wall is present.
The converters do not write either yet, so raw converter records yield no episodes until the dataset build adds them (a separate follow-up).
`exterior_wall` is the building outline as a polygon of grid points, shown to the model on the second line of the plan text and never written by it.
Indoor rooms go inside it and terraces outside it, against it.
Edits and `new_plan` keep it.

**The model sees one floor.**
The plan text and the compact JSON have no floor header, field or wrapper, and the tools take no floor argument.
The graph underneath keeps its list of floors (converters and the validator still work on it), always with exactly one for what the model reads and writes.

**Rooms are points only, with no bbox.**
The graph is what the user edits, by chat or by dragging a room, and a drag moves one point.
A box beside the point would be a second position that every edit must keep in sync, and syncing it at the grid edge silently changes it.
It also cost about 12 tokens per room in every training target, and the grounding metric needs only the point (it matches a point to the ground-truth polygon, `docs/evaluation.md`).
The captain decided on 2026-11-19 to remove it entirely: the schema, the compact format, the converters, the viewer and the edit ops no longer have a box.
Room polygons stay in `PlanRecord` for evaluation, but they are not part of the graph.
A record that still carries a `bbox` field is rejected, not silently stripped: `Room` forbids unknown fields, so loading it raises a validation error.
Such a record was built before this change and its training targets would not match the current format, so it must be rebuilt from the source dataset.

**Links have three kinds: `door`, `opening` and `wall`.**
`door` and `opening` are both needed because open-plan areas are common: a kitchen, dining area and living room are often separate polygons with no wall between them.
A door-only schema would lose those connections.
`wall` means "adjacent, but a wall separates them".
The model never sees walls again after perception, so the edit validator needs `wall` links to reject a request like "add a door between two rooms that do not touch".
It costs about 11% of the graph's tokens, which is cheap compared with the image.
There is at most one link per pair of rooms.

**Exterior access is an `entrance` flag on a room, not a synthetic "outside" node.**
The flag means "an exterior door opens into this room": every outside door counts, front, back and patio doors alike, so a plan can have several entrance rooms.
Sources differ in what they mark: CubiCasa5K flags every exterior door, while ResPlan, MSD and Swiss Dwellings mark only each apartment's front door.
A ResPlan or Swiss Dwellings plan is one apartment, so it has one entrance room, while an MSD record holds several apartments and so has several.
Outdoor spaces such as balconies and terraces are ordinary rooms of type `terrace`.
An outside node would be a node with no position and no polygon, which breaks the rule that every node is a point on the image.

**There is one graph per floor, and no link ever crosses floors.**
In CubiCasa5K, 1,021 of 5,000 plans show several floors side by side in one image, and `F1_scaled.png` and `F2_scaled.png` are the same file.
The data has no stairs links between floors, so the schema does not invent them.
Room ids (`r0`, `r1`, ...) are unique across the whole plan so that "r7" is unambiguous in a chat edit.

**Validators enforce the contract.**
A graph is rejected for duplicate ids, links to rooms that do not exist or sit on another floor, self links, duplicate links, and coordinates outside 0 to 1000.
Because the model output is parsed through the same validators, text that parses is a structurally valid graph.
This idea comes from paperbanana's `DiagramIR`, which validates references in the same way.

## Room types

The coarse type set is `living, kitchen, dining, bedroom, bathroom, entry, storage, utility, terrace, garage, stairs, other, unknown`.
It is deliberately small, for two reasons.
A 4B model has to predict it from an image, and the retrieval tool in M6 has to compare plans from different datasets.
`room_types.py` maps CubiCasa5K (60+ raw classes), ResPlan (7 plus a front door), MSD (9) and Swiss Dwellings (77 `area` subtypes) into this set.

`unknown` is different from `other`.
`other` is a labeled room that fits no category (an office, an attic).
`unknown` means the source did not say, and such rooms are excluded from the type loss and from type metrics.
The raw source label is kept next to the coarse type, in `PlanRecord.rooms[...].source_type`, so mapping loses nothing.

## Compact JSON

The model reads and writes a compact text form (`compact.py`):

```json
{"rooms":[{"id":"r0","type":"terrace","xy":[564,839],"size":90},{"id":"r2","type":"entry","xy":[474,735],"size":52}],"links":[["r0","r2","door"]]}
```

It has no whitespace, no floor (the model sees one floor; the graph underneath still holds a list), links are `[a, b, kind]` triples, optional fields appear only when set, and the image size is left out.
`size` is the radius of a circle with the room's area, on the same 0-1000 grid as `xy`.
The exterior wall is input only: the model reads it in the plan text and never writes it, so it is not in this form.
In the roadmap check, the median graph was 365 tokens and the largest was 877.
Graph text is cheap next to the image: a 1024 px image costs about 768 tokens.
`from_compact(to_compact(graph), image, graph.exterior_wall) == graph` holds for every valid single-floor graph, and the tests check it.
The zero-shot perception baseline keeps its own `floors` form (`evaluation/floors_json.py`), because its prompt is versioned and may describe several floors.

## Graph versus record

`FloorplanGraph` holds only what the model reads or writes.
`PlanRecord` (`record.py`) wraps it with what training and evaluation need but the model never produces: the image path, the source label and polygon of every room, and quality flags.
Keeping these apart means the model's contract stays small and stable, while the dataset can carry richer ground truth.
Records are stored as JSON Lines, with the image path relative to the JSONL file so a processed dataset can be moved as a whole.

## Converting CubiCasa5K

CubiCasa5K draws rooms, walls and doors as polygons in `model.svg`, and it stores no graph.
The converter (`converters/cubicasa.py`, with `cubicasa_svg.py` doing the parsing) recovers the graph from geometry.
All distances are in pixels of `F1_scaled.png`, whose coordinates the SVG uses.
They do not match `F1_original.png`.

| Step | Rule |
|---|---|
| Rooms | Each `Space` group is a room. Its polygon is repaired with `make_valid`, and the largest part is kept. |
| Door link | Only doors whose parent is a wall count. Grow the door polygon by 6 px, and link the two rooms it overlaps most. |
| Entrance | A door on an external wall is an exterior door. The room inside is an entrance when the door touches only one room, when its other neighbour is an open-air space (porch, terrace, car port; not a balcony, loggia, glazed space or sun room), when both touched rooms lie on the inner face of the wall, or when the door is drawn up to 20 px off the room. On a plan with no wall tagged External, a door touching one room counts. |
| Opening link | Two rooms less than 3 px apart that face each other along at least 20 px of boundary. |
| Wall link | Two rooms within 30 px that face each other along at least 20 px of boundary, where walls cover at least 20% of the gap. Facing means straight across, so rooms that only meet diagonally at a wall cross are not linked. |
| Position | `representative_point()` of the polygon, scaled to the 0 to 1000 grid by the image width and height. |

A pair gets the strongest link found: door beats opening, and opening beats wall (`converters/assemble.py`).
Rooms are numbered in reading order, top to bottom and then left to right, so the order the model must produce is predictable.

The roadmap check found the pitfalls below, and each has a mitigation in the code.

| Pitfall | Evidence | Mitigation |
|---|---|---|
| Room-type label noise | About 20% of rooms are `Undefined` or `UserDefined`, and 6% of plans are mostly unlabeled. | Map Finnish names (`MH` is a bedroom, `OH` a living room, `KH` a bathroom, and so on) from the printed text, for those classes and for the generic `Room` class (a bare `H` or `AH` is a bedroom). An unmapped `Undefined` or `UserDefined` room is `unknown`; an unmapped `Room` stays `other`. Plans with more than 50% unknown rooms are flagged `mostly_unlabeled`, and training-data assembly filters on that flag. |
| Multi-floor plans share one image | 63 of 300 sampled plans. | One graph per floor, and no cross-floor links. |
| Appliance doors | 86% of plans have a fridge door, which is not a passage. | Only wall doors count. |
| Doors touching one room | 0.6% of wall doors. | The `entrance` flag when the wall is external, and a warning otherwise. |
| Invalid polygons | 1.5% of rooms. | The largest valid part. |
| Mirrored or rotated images, watermarks, small Finnish labels | 3 of 14 samples. | No flip augmentation that assumes upright text, and type accuracy evaluated separately on readable plans. |

### Entrance counts

The first rule missed most front doors: they open onto an outdoor space that the source draws as a room, so the door touches two rooms.
Full run over 4,992 plans, plans with 0 / 1 / 2 / 3+ entrance rooms:

| Split | Before | After |
|---|---|---|
| train | 1268 / 2391 / 345 / 190 | 24 / 1138 / 1522 / 1510 |
| val | 126 / 230 / 30 / 14 | 5 / 124 / 129 / 142 |
| test | 123 / 214 / 43 / 18 | 3 / 117 / 133 / 145 |
| all | 1517 / 2835 / 418 / 222 | 32 / 1379 / 1784 / 1797 |

Of the 1,517 plans with none, 1,490 had an external door onto an outdoor space.
The rest were doors with both rooms on one side, doors drawn past the room outline, and plans with no External wall tag.
Many plans now have several entrance rooms, because every exterior door counts (back and patio doors too), not only the front door.
32 plans stay at none, because the source gives no usable door: a porch-to-yard door only (12), balcony doors only (7), a door onto an annex room (5), a door on a wall not tagged External (4), doors onto a glazed porch or terrace only (2), or no door (2).
Same-side doors no longer create a door link between the two rooms (40 plans changed links).

The tests do not use real CubiCasa5K data, because it is CC BY-NC.
`tests/cubicasa_fixture.py` writes a small synthetic plan in the same SVG dialect, with one case for each rule above.

## Fetching and viewing

`data/http_zip.py` shows a useful trick.
A zip file keeps its table of contents at the end, and each member at a known byte offset.
Python's `zipfile` works on any seekable file, so a small file object that answers `seek` and `read` with HTTP `Range` requests lets it open the 5.5 GB archive and extract three small files per plan.

The overlay viewer (`viewer/overlay.py`) is the main way to check a converter.
A dot in the wrong room, or a door line that crosses three rooms, is something no unit test finds as fast as a glance.
The contact sheet shows many plans on one page with their counts and quality flags.

## Training format

Training uses TRL's SFT with `assistant_only_loss=True`.
Only the tokens the model has to produce get a loss: its reasoning, the graph JSON, tool calls and replies.
The image, the user's text and tool responses are masked out.
`tests/test_training_format.py` checks this on CPU with TRL's own vision collator and the Qwen3.5-4B processor, for a perception sample (image to graph) and an editing sample (a tool call, a tool message that returns a picture, and a reply).
A control test turns the masking off and shows that the same assertions then fail, so the checks are not vacuous.

**Thinking mode stays on** (decision 4).
The section above describes the Qwen3.5-4B code that is still in `training/`; it moves to Qwen3-4B-Thinking-2507.
That template ends the generation prompt with `<think>\n`, so the trained span starts right after it: the reasoning, `</think>`, then the tool call or the reply.
It keeps the reasoning of assistant turns after the last user message and drops it from earlier user turns.
So an episode with several user turns (an ask-back, an answer, the drawing) becomes one SFT sample per user turn, each rendered exactly as the last request of that turn was served.
Earlier turns in a sample are context only and get no loss.
vLLM serves the model with `--reasoning-parser deepseek_r1`, and the harness sends `reasoning_content` back on the turns of the current user message.
Tool-call arguments are canonicalized once, when the call arrives (parsed and dumped as JSON), and that one string is what the environment runs, what the next request carries, and what SFT trains on.
Perception samples train with an empty reasoning block.

Trajectories are trained per message.
An assistant turn whose tool call the environment refused carries `"train": false` and gets no loss, while the recovery after it is trained.
Tool schemas come from one source, typed tool methods read by `transformers.utils.get_json_schema`, the same function TRL uses for RL.
The environment enforces the value bounds, because that function drops them from the schema.

## Decisions recorded for M0

1. **Data.** Use all accessible datasets (CubiCasa5K, ResPlan, MSD, Swiss Dwellings).
   The whole project is non-commercial, so the CC BY-NC data of CubiCasa5K is fine.
   Real images exist only in CubiCasa5K.
   The others are vectors, so their images are renders, which are augmentation and not a substitute for real plans.
   Amended 2026-11-30: Tell2Design (80,788 RPLAN plans with descriptions; 79,568 convert, 4,003 of them with a description written by a person) is the main source of text-draw tasks.
   Its descriptions are the source of the user's turns and its plans, converted to `PlanRecord`, are the gold graphs; the build is 5,000 of them at this stage, leaving out plans in an incorrect or nonuniform format.
   It takes plans with a description written by a person first; plans with a generated description fill the rest up to 5,000.
   Each description is split into a short conversation between the user and the agent, from general to details, and statements in it that are wrong are left out.
   Minor details become the agent's own choices in its reasoning, never presented as said by the user, and the verbatim text is kept.
   The other datasets stay for edits, images and variety.
   Its conversion follows five decisions:
   - Rooms, the outline, adjacency and the front door with its entrance room are recovered, but the source draws no interior door or opening, so every adjacent pair is a `wall` link and the record carries `quality.link_kinds_known = false`.
     So its gold graph is never an SFT drawing target or a `plan_score` reference for links, and the scripted oracle does not seed its draws.
   - The generated descriptions say north where the plan and the human descriptions say south, so the converter swaps north and south in generated text and keeps the verbatim text beside it; human text is never changed.
   - A "common room", RPLAN's catch-all for second, child, guest and study rooms, becomes its own room type, `common_room`, added in T2 after R1; until T2 lands the converter maps common rooms provisionally; the master room is a bedroom, so bedrooms stand out (decided 2026-11-30).
   - 600 plans with a human description are held out for test and 200 for validation.
   - Splits are grouped by room layout, so plans that share a layout never cross a split.

   A draw's requirements come from the gold's rooms, entrance room, positions and adjacency only, limited to what the user says in the conversation and the graph supports; the model draws its own doors, and the later audit checks that every room it drew can be reached.
   For a task with a description written by a person, the requirement list is what the user says in the conversation, read by Python pattern code with no model; that reader comes later with the audit (AU), and until then such a task carries only what the current requirement kinds can check.
   Minor details moved to the agent's reasoning and statements left out of the conversation are never requirements.
2. **Schema.** Keep wall links, an entrance flag, outdoor spaces as rooms, per-floor graphs, and a point per room.
   Amended 2026-11-19: the earlier plan of an optional bbox per room was dropped, so rooms are points only.
3. **Scope.** Retrieval is a later tool (M6) over a ResPlan pool.
   "Draw a new one" means composing a graph with the same edit tools, from an empty graph.
   Geometric generation is out of scope: it is a different research problem, and it contradicts the rule that geometry is not edited.
4. **Thinking mode** is on.
   Confirmed 2026-11-30 for the text-only student, Qwen3-4B-Thinking-2507; multi-turn episodes train as one sample per user turn (see "Training format").
5. **ClearML is compute only.**
   Every job's outputs are downloaded locally after it finishes and then deleted from ClearML.
   Nothing from this project stays in the shared room-sketcher workspace, and it stays apart from company product work.
6. **An OpenEnv environment** (2026-11-30) holds the plan, runs the tools through the same `call_tool` path the app uses, plays a simulated user, and computes the reward: requirements met for a drawing, `plan_score` for an edit, minus 0.05 per refused call.
   It serves many sessions at once over WebSocket, so data collection, evaluation and TRL's GRPO all use the same environment.
   It runs locally or inside a notebook, never as a public Space, because the data is non-commercial.
7. **A LangGraph harness** (2026-11-30) drives any OpenAI-compatible model through the environment, through the `openai` SDK.
   LangChain's `ChatOpenAI` is not used, because it drops the `reasoning_content` field that vLLM and DeepSeek return.
   The harness stores each episode as the raw messages and converts it losslessly to SFT messages.
   Its state also holds the plan as a typed `PlanState` (rooms, links, area shares, reachability) with one entry per change, derived from each observation; the environment stays the only writer.
   Every user turn and every tool response carries the whole plan, and `new_plan` takes the plan as compact JSON, the format the repository already parses (decided 2026-11-30).
   The same graph serves collection, evaluation and the app.
8. **A text-only language model with a vision adapter** (2026-11-30) replaces the vision-language model.
   The student is Qwen3-4B-Thinking-2507 (Apache-2.0).
   The encoder is DeepSeek-OCR's DeepEncoder (MIT), kept frozen: SAM ViT-B, a 16x convolution compressor and CLIP-L, already trained to read text at 1024x1024.
   It is followed by an MLP projector.
   The projected image embeddings go only into the perception call, and the agent gets the perceived plan as text (decided 2026-11-30, to revisit after the perception LoRA).
   A Q-Former is tested, not assumed, because free queries lose the room positions that evaluation scores.
   A go/no-go experiment at 512 and 1024 pixels decides the resolution before the main training.
9. **An offline audit** (2026-11-30, built later) checks a finished plan with pure Python code, never with a model, and is not part of the agent loop: not a tool, not in a tool response, not in the harness state.
   It scores three parts separately: the requirements the user stated (first), legality against real plans (an entrance, every room reachable, no overlap, area within the outline; only problems the start plan did not have count), and, for an edit or an image task, `plan_score` against the known result.
   So every task carries a machine-checkable requirement list; for a Tell2Design plan it is derived from the gold graph and limited to what the user says in the conversation, read by patterns and lexicon readers, never by a model.
   With it, three requirement kinds join `requirements/` for what the user says about single rooms: the direction between two named rooms, a room's share of the indoor area, and larger than.
   It is built later (AU), after the first collection, which accepts on the checks that already exist (call refusals, `check_requirements`, `plan_score`); each trajectory keeps its start plan, final plan and requirement list so the audit can re-filter it.
   It is the planned reward for GRPO, where only facts it cannot get wrong are hard gates and the rest is graded, because its legality rules fire on 2-5% of real plans.
   It is a pure function of a plan and a requirement list, so it could later also check a plan before the environment draws it.

## Milestones

Replanned 2026-11-30.
M1 is done, and the earlier M2 to M6 are folded into the list below.

| # | Milestone | Depends on | Done when |
|---|---|---|---|
| T1 | Tell2Design source: fetch, converter to `PlanRecord` with the description beside it (common rooms mapped provisionally until T2), a 5,000-sample build with human-written descriptions first and generated ones as fill, splits and duplicate checks | none for the converter; T2 for the final 5,000-sample build | Description-to-graph agreement is measured on a reviewed sample, then the 5,000-sample build runs. |
| T2 | The `common_room` room type | R1 | The converter maps Tell2Design common rooms to `common_room`. |
| T3 | Tell2Design conversation split: each description becomes a short general-to-detail conversation, with minor details in the agent's reasoning | T1 | A design and a 30-sample trial are reviewed, then all are generated. |
| R1 | Typed tool methods as the one schema source; `env` and `agent` dependency groups | none | A test shows the served schemas equal the generated ones. |
| R2 | OpenEnv drawing environment (`env/`): task sources with requirement lists, simulated user, rewards | R1 | 8 concurrent sessions pass, and the rewards match `FloorplanEditEnv`. |
| R3 | LangGraph harness (`harness/`): `PlanState` in its state, trajectory schema, SFT conversion, collect and evaluate commands | R1 | A scripted run converts to exactly the `build_episode` record, and a refused call comes out masked. |
| R4 | Text-only training: Qwen3-4B-Thinking-2507, per-user-turn samples, per-message loss masks | R1 | The CPU format tests pass on the new template. |
| R5 | Teacher pilot, then the first trajectory collection | R2, R3, T1, T3 | Accept rates are measured and the leak check against the held-out sets passes. |
| AU | Offline audit in pure Python (`audit/`), later: the three room-level requirement kinds, the pattern reader for requirements in the user's turns of the conversation, legality rules calibrated on real plans, the combined report, re-filtering stored trajectories, the RL reward | R5 | The problem rules fire on at most 5% of real train plans per source, and each new kind holds on the plan it was derived from. |
| R6 | Agent SFT and evaluation on the held-out sets, including Tell2Design's human-written test descriptions | R4, R5 | It beats the zero-shot student. |
| V1 | Vision go/no-go: cached encoder features, 512 versus 1024, MLP versus Q-Former, a text-only control | R4 | The numeric gates are reported. |
| V2 | Projector warm-up and perception LoRA | V1 | Room F1 on CubiCasa5K val holds the V1 result. |
| V3 | Serving: one vLLM with both adapters, image embeddings passed as prompt embeddings | V2, R3 | Image to graph to edit works end to end, with memory measured. |
| R7 | Rejection sampling from the student, then multi-turn GRPO with the audit as the reward | R6, AU | Held-out results improve over R6. |
| A1 | App: FastAPI and React Flow on the same harness and environment | R3, V3 | Chat and drag edits are logged as trajectories. |
| M6 | Retrieval as a `search_plans` tool | A1 | Unchanged from the earlier plan. |

The T1 converter runs now, T3 follows T1, and the final T1 build waits for T2, which follows R1.
R2 and R3 run in parallel after R1, R4 runs beside them, AU comes later, after the first collection (R5), and V1 runs beside R5 and R6 once R4 is done.
The Qwen3.5-4B zero-shot baseline code (`evaluation/`, `deploy/vllm/`) stays as an optional reference.

## Sources

The numbers in this page come from the roadmap check, which pulled 14 CubiCasa5K plans by range request, sampled 300 `model.svg` files for statistics, and verified the TRL and vLLM behavior on the pinned stack (transformers 5.20.2, TRL 1.18.1, torch 2.14.0, PEFT 0.21.3).
