"""Exact task annotations and constrained replanning."""
import task_strategy as base


class OfficialStrategy(base.StandardStrategy):
    replan_with_wrist_views = True

    def _decompose_and_setup(self, obs, state, instruction, image):
        subgoals = [s['instruction'] for s in self.case['stages']]
        self._apply_new_subgoals(obs, state, subgoals)
        state.log(dict(type='official_annotation_plan', subgoals=subgoals,
                       annotation_sha256=self.case['annotation_sha256']))

    def _replan_vocabulary(self):
        catalog = self.case.get('annotation_catalog')
        if catalog:
            return list(dict.fromkeys(label for variant in catalog['variants'] for label in variant['instructions']))
        return super()._replan_vocabulary()

    def _apply_recycle_subgoals(self, obs, state, data):
        entries = data.get('subgoals', [])
        labels = [s.get('instruction') if isinstance(s, dict) else s for s in entries]
        allowed = set(self._replan_vocabulary())
        if not labels or any(s not in allowed for s in labels):
            self.bridge.fatal_error = 'Replan supplied non-official instruction'
            raise ValueError(self.bridge.fatal_error)
        return super()._apply_recycle_subgoals(obs, state, data)


def episode(case, run, adapter):
    original_strategy, original_service = base.StandardStrategy, base.build_service

    def official_service(case, out, run, adapter, **kwargs):
        service = original_service(case, out, run, adapter,
                                   initial_instruction=case['stages'][0]['instruction'])
        original_infer = service.infer
        allowed = {s['instruction'] for s in case['stages']}

        def infer(request=None):
            if service.instruction not in allowed:
                raise ValueError('LongWAM instruction is not an exact official annotation: '
                                 + service.instruction)
            return original_infer(request)

        service.infer = infer
        return service

    base.StandardStrategy, base.build_service = OfficialStrategy, official_service
    try:
        return base.episode(case, run, adapter)
    finally:
        base.StandardStrategy, base.build_service = original_strategy, original_service
