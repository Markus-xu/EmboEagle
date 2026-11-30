"""Schedule native recovery/assist plans for the RMBench executor."""
from copy import deepcopy

from emboeagle.failure_handlers.base import ACTION_RECOVERY


def schedule_intervention(strategy, obs, state, result):
    plan = result.repair_plan
    operation = plan[0]
    if len(plan) == 1 and operation['op'] in {'grasp', 'place'}:
        from emboeagle.strategies.subgoal_base import _extract_target_object
        instruction = state.rewritten_instruction
        if operation['op'] == 'grasp':
            if strategy._grasp_attempts >= strategy._max_grasp_attempts:
                state.log(dict(type='grasp_attempts_exhausted', count=strategy._grasp_attempts))
                return obs, state
            strategy._grasp_attempts += 1
            target = operation.get('grasp_target') or _extract_target_object(instruction)
        else:
            target = operation.get('place_destination')
            if not target and operation.get('place_target'):
                relation = operation.get('place_relation')
                if relation not in ('in', 'on', 'on_top_of'):
                    relation = 'in'
                target = relation + ' the ' + operation['place_target']
            if not target:
                return obs, state
        strategy.pending_tool = dict(op=operation['op'], reason=result.reason,
                                     target=target, held_object=operation.get('place_held_object'))
        state.flush_actions = True
        state.step_at_subgoal_start = state.episode_step
        state.step_at_last_check = state.episode_step
        strategy._failure_handler.on_subgoal_advanced(obs, state, state.current_subgoal_idx)
        state.log(dict(type='aloha_tool_requested', action=result.action, **strategy.pending_tool))
    else:
        strategy.pending_repair = deepcopy(plan)
        if result.action == ACTION_RECOVERY:
            state._last_failure_event = dict(reason=result.reason,
                confidence=round(result.confidence, 2), recovery_mode=result.action)
        state.log(dict(type='geometric_plan_requested', action=result.action, repair_plan=deepcopy(plan)))
    return obs, state
