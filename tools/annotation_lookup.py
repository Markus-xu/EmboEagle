"""Initial RGB-grounded decomposition of the global goal into a constrained task tree."""
import json

from emboeagle.initial_plan import TOOL_NAME, build_initial_tree, policy_subtasks, tool_definition
from annotation_plan import OfficialStrategy
from vlm_bridge import write


class LookupStrategy(OfficialStrategy):
    def _decompose_and_setup(self, obs, state, instruction, image):
        catalog = self.case['annotation_catalog']
        assert instruction == self.case['goal']
        task = self.case['task']
        variants = catalog['variants']
        tool = tool_definition(task, variants)
        self.bridge.context.update(phase='initial_annotation_lookup', original_goal=instruction)
        request = {
            'global_goal': instruction,
            'allowed_leaf_orders': [v['instructions'] for v in variants],
            'arguments_json_schema': tool['function']['parameters'],
        }
        content = self._build_image_message(json.dumps(request, ensure_ascii=False), image,
                                            self.ctx.get_vlm_extra_images(obs))
        answer = json.loads(self.bridge(TOOL_NAME, content, tool=tool))
        tree, variant = build_initial_tree(instruction, task, variants, answer)
        labels = policy_subtasks(tree)
        self.case['initial_plan_tree'] = tree
        self.case['stages'] = [dict(instruction=label) for label in labels]
        self.case['annotation_key'] = variant['key']
        write(self.bridge.out / 'annotation_lookup.json', dict(
            full_instruction=instruction, answer=answer, initial_plan_tree=tree, selected_variant=variant,
            annotation_path=catalog['annotation_path'], annotation_sha256=catalog['annotation_sha256'],
            policy_subtasks=labels, subtask_text_rewritten=False, lookup_uses_only_initial_rgb=True))
        write(self.bridge.out / 'effective_case.json', self.case)
        self._apply_new_subgoals(obs, state, labels)
        state.log(dict(type='annotation_lookup_plan', original_goal=instruction, subgoals=labels,
                       variant_id=variant['id']))
