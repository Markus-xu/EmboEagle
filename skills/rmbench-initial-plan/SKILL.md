---
name: rmbench-initial-plan
description: Decompose a known RMBench goal into a tree of visually grounded phase objectives and exact ordered WAM instructions at episode initialization.
---

# RMBench initial plan

Use the episode instruction as the root. Read the initial head and available wrist images to resolve the objects, sides, destinations, and counts referred to in the goal. The request supplies the allowed leaf orders for the current task from [the annotation catalog](../../evaluation/catalog.json).

Call `rmbench_initial_plan` with an ordered `phases` array. Give each phase a short intermediate `goal` and its ordered executable `subtasks`. Group actions that serve the same intermediate objective. Use the exact annotation strings. Reading the phases in order must yield one complete allowed leaf order, including any repeated actions.

For `press_button`, supply the three base leaves once each and the visible `left_count` and `middle_count` separately. The skill expands the two repeated actions within their respective phases. The WAM consumes the resulting ordered leaf list. The evaluation log also records the rooted tree and matching annotation.

For example, if the initial block is on the right mat, the tool arguments can be

```json
{
  "phases": [
    {
      "goal": "Move the block to the center and trigger the button",
      "subtasks": ["Pick up the block and move it to the center position.", "Press the button."]
    },
    {
      "goal": "Restore the original arrangement",
      "subtasks": ["Move the block back to the right mat."]
    }
  ]
}
```

A shell-enabled caller can save its arguments and read the policy list from standard output with `python -m emboeagle.initial_plan put_back_block --plan-file plan.json` from the project root.
