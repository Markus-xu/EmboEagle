import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from policy_runner import AnnotationStrategy,SessionState
from vlm_bridge import reply,write


def case():
    return {'task':'press_button','goal':'Press twice', 'annotation_sha256':'test',
            'stages':[{'instruction':'Press once.'},{'instruction':'Press once.'}]}


def test_official_plan_bypasses_decomposition_and_repeated_next_flushes():
    calls=[]
    def vlm(*args):
        calls.append(args)
        return json.dumps({'status':'achieved','action':'update','update_mode':'advance','repair_plan':[],'reason':'pressed and released'})
    strategy=AnnotationStrategy(case(),vlm)
    obs={'prompt':'Press twice','head':np.zeros((32,32,3),dtype=np.uint8)}
    state=SessionState()
    strategy.process(obs,state)
    assert not calls
    assert state.subgoals==['Press once.','Press once.']
    state.infer_count=1;state.episode_step=40;state.flush_actions=False
    strategy.process(obs,state)
    assert len(calls)==1 and state.current_subgoal_idx==1 and state.flush_actions


def test_replan_rejects_text_outside_annotations():
    strategy=AnnotationStrategy(case(),lambda *a:'{}')
    strategy._original_subgoals=['Press once.']
    with pytest.raises(ValueError):
        strategy._apply_recycle_subgoals({},SessionState(),{'subgoals':['Use expert planner']})


def test_reply_rejects_stale_request(tmp_path):
    req=tmp_path/'request.json';write(req,{'x':1})
    write(tmp_path/'pending.json',{'request':str(req),'response':str(tmp_path/'response.json'),
                                 'request_sha256':'incorrect'})
    with pytest.raises(ValueError):reply(tmp_path,{'status':'achieved','action':'update','update_mode':'advance','repair_plan':[],'reason':'done'})
    assert not (tmp_path/'response.json').exists()
