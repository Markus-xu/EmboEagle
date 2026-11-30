# VLM Interface & Control Protocol

This document specifies the machine interface and routing behavior between the VLM monitor and the EmboEagle controller. Prompt text templates are loaded externally; see [External Prompt Interface](PRIVATE_PROMPTS.md).

## Monitor Response Schema

Both routine chunk-boundary monitoring and post-tool verification return a JSON object with five required fields and no additional top-level keys:

```json
{
  "status": "ongoing",
  "action": "continue",
  "update_mode": null,
  "reason": "The gripper is approaching the target block as expected.",
  "repair_plan": []
}
```

| Field | Specification |
|---|---|
| `status` | `ongoing`, `achieved`, or `abnormal`. Descriptive diagnostic label only; does not control routing. |
| `action` | `continue`, `update`, `recovery`, or `assist`. Determines the controller execution branch. |
| `update_mode` | `advance` or `replan` when `action` is `update`; must be `null` for all other actions. |
| `reason` | Brief rationale for the diagnosis and selected action. |
| `repair_plan` | Ordered list of tool operations; non-empty for `recovery` / `assist`, empty for `continue` / `update`. |

The formal RMBench schema is defined in [`schemas/rmbench_monitor.schema.json`](../schemas/rmbench_monitor.schema.json) and enforced at runtime by the file bridge. `status` and `action` are intentionally decoupled—for example, `abnormal + continue` keeps executing, `ongoing + recovery` runs recovery, and `abnormal + assist` runs an assist plan.

## Native Action Dispatch

VLM responses, `HandlerResult`, controller routing, and episode logs all share the same fields. The controller dispatches directly on `action` while preserving `status` unchanged:

| Action | Controller Branch |
|---|---|
| `continue` | Keep executing the current subtask instruction. |
| `update` (`advance`) | Advance to the next subtask; at the end of the plan, run a bounded completion check. |
| `update` (`replan`) | Trigger a standalone replanning call, validate the remaining plan, and apply it. |
| `recovery` | Execute the geometric recovery plan, followed immediately by visual verification. |
| `assist` | Execute the geometric assist plan, followed immediately by visual verification. |

## Recovery & Assist Primitives

In RMBench evaluation, `repair_plan` entries invoke nine parameterized geometric primitives:

`lift`, `home`, `bind`, `bind_reference`, `grasp_point`, `place_ref`, `place_point`, `release`, `press_point`

Parameter defaults, execution order, and 3D memory updates (`refs`, `held`, `last_tool`) are implemented in [`tools/recovery_tools.py`](../tools/recovery_tools.py).

For the generic controller ([`schemas/monitor_response.schema.json`](../schemas/monitor_response.schema.json)), single-step `grasp` and `place` tool entries are also supported:

```json
{
  "status": "abnormal",
  "action": "recovery",
  "update_mode": null,
  "repair_plan": [{"op": "grasp", "grasp_target": "red block"}],
  "reason": "Re-grasp the target block after a slip."
}
```

- `op=grasp` accepts `grasp_target`.
- `op=place` accepts `place_destination`, `place_target`, `place_relation`, `place_held_object`, and `place_stack`.
- Generic `grasp`/`place` entries route through `pending_tool → execute()`, whereas geometric primitives route through `pending_repair → execute_plan()`. Both trigger immediate post-tool verification, and generic `grasp`/`place` objects must appear alone (not mixed with geometric primitives in the same plan).

## Initial Planning & Replanning

- **Episode initialization**: The API worker asks the VLM to call the [RMBench initial-plan skill](../skills/rmbench-initial-plan/SKILL.md) (`rmbench_initial_plan`) given the full episode instruction, initial head/wrist views, and the task's allowed annotation sequences. The VLM returns an ordered list of `phases`, each with an intermediate `goal` and ordered executable leaf `subtasks`.
  - The controller validates that concatenating all leaves matches an allowed annotation sequence and feeds the resulting leaf list sequentially to the WAM.
  - For `press_button`, the VLM also returns `left_count` and `middle_count`, which expand the repeated actions inside their respective phases.
  - Each episode saves the raw `answer`, `initial_plan_tree`, matched annotation, and `policy_subtasks` to `annotation_lookup.json`. For vision endpoints that only support JSON text output, pass `--initial-plan-json` to `tools/serve_vlm.py`.
- **Standalone replanning**: Returns `remaining`, `subgoals`, and `done`, where every subtask must match an exact string from the task's annotation catalog. Initialization and replanning use their own schemas rather than the monitor schema.
- **Ground-truth scoring**: Episode success is always determined solely by the simulator environment.

## Inputs & File-Bridge Transport

Each monitoring request provides the initial and current head/wrist RGB views, recent head frames, task context, TCP poses and gripper states, 3D memory (`held`, `refs`, `last_tool`), and the system prompt. Oracle actions, hidden ground-truth states, and audit flags are never exposed.

- The file bridge writes `request.json` and `contact_sheet.jpg` and waits for a corresponding `response.json`.
- `backend=file` indicates file-bridge delivery (either manual submission or via `tools/serve_vlm.py`). The API worker reads the exact images referenced by the request and makes one call per request.
- `response.json` wraps `answer` together with `request_sha256`, `backend`, and timestamps; monitor requests also include `response_contract=monitor` and `response_schema`.
- `decision.json` mirrors `status` and `action` and adds `call_label` (`SKIP` for `continue`, `CALL` for `update`/`recovery`/`assist`), used strictly for logging and gate analysis without altering runtime behavior.
- Both `vlm_bridge.reply()` and the bridge reader enforce schema validation. Invalid responses never fall back silently to `continue` or trigger extra VLM calls; protocol violations are logged and abort the episode.
