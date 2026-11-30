"""SAM3/GraspGen recovery with EmboEagle's multistart-IK ladder on ALOHA.

Perception uses rendered RGB/depth. IK reads robot geometry only. No object
poses, simulator task variables, demonstrations, or episode resets are used.
"""
from __future__ import annotations

from emboeagle.private_prompts import private_text as _private_text

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import requests
import transforms3d as t3d

from vlm_bridge import write
from emboeagle.grasp.client import GraspClient
from emboeagle.grasp.ik import interpolate_joints
from emboeagle.place.destination import _VLM_POINT_SYSTEM_PROMPT
from emboeagle.vlm import encode_image_b64


class ToolFailure(RuntimeError):
    """A perception/kinematic failure; the VLM may subsequently retry/replan."""


EXPECTED_PERCEPTION_FAILURES = (
    'SAM3 found no detections', 'Mask produced 0 object points',
    'GraspGen produced zero grasps.', 'Top-down filtering removed all grasps.',
)


class ToolExecutor:
    def __init__(self, service, bridge, out):
        self.service, self.bridge, self.out = service, bridge, Path(out)
        self.client = GraspClient('http://127.0.0.1:18003', timeout=600)
        self.count = 0
        self.canonical = {s: np.asarray(service._measured()[s+'_arm']).copy()
                          for s in ('left', 'right')}
        self.ik_log = []

    def camera(self):
        obs = self.service._observation()
        image = np.asarray(obs['observation']['head_camera']['rgb']).copy()
        _, cam = self.service._camera_object('primary')
        pos = np.asarray(cam.get_picture('Position')).copy()
        T = np.asarray(cam.get_model_matrix()).copy()
        K = np.asarray(cam.get_intrinsic_matrix()).copy()
        valid = np.isfinite(pos[..., :3]).all(-1) & (pos[..., 2] < -1e-5)
        if pos.shape[-1] > 3:
            valid &= pos[..., 3] < 1
        assert pos.shape[:2] == image.shape[:2]
        return image, pos, valid, T, K

    def query(self, system, instruction, selected, image):
        self.bridge.context.update(phase='tool_grounding', tool=selected,
                                   step=int(self.service._env.take_action_cnt))
        content = [dict(type='text', text=json.dumps(dict(
            instruction=instruction, requested_tool=selected,
            task=self.service.case['goal'],
            tcp={s: self.service._ee_pose(s).tolist() for s in ('left','right')},
            image_coordinate_reference=_private_text('tools.geometry_tools:query:001')))),
            dict(type='image_url', image_url=dict(
                url='data:image/jpeg;base64,'+encode_image_b64(image)))]
        for side in ('left','right'):
            rgb = self.service.obs['observation'][side+'_camera']['rgb']
            content.extend([dict(type='text', text=side+_private_text('tools.geometry_tools:query:002')),
                dict(type='image_url', image_url=dict(
                    url='data:image/jpeg;base64,'+encode_image_b64(rgb)))])
        data = json.loads(self.bridge(system, content))
        if data.get('arm') not in ('left','right'):
            raise ToolFailure('VLM must select a left or right arm')
        return data

    def solve(self, side, pose, seed=None, near=None):
        """Same multistart ladder/tolerances; six-joint SAPIEN robot FK/IK."""
        import sapien.core as sapien
        s = self.service
        robot = s._robot()
        entity = getattr(robot, side+'_entity')
        joint = getattr(robot, side+'_ee')
        arm = getattr(robot, side+'_arm_joints')
        active = entity.get_active_joints()
        indices = [active.index(j) for j in arm]
        qfull = np.asarray(entity.get_qpos(), dtype=float)
        primary = qfull[indices] if seed is None else np.asarray(seed, dtype=float)
        native = s._to_planner_pose(np.asarray(pose, dtype=float))
        R = t3d.quaternions.quat2mat(native[3:7])
        offset = float(getattr(robot, side+'_gripper_bias'))-.12
        joint_pos = native[:3]-R @ np.array([offset,0,0])
        joint_rot = R @ np.linalg.inv(getattr(robot, side+'_global_trans_matrix') @
                                      getattr(robot, side+'_delta_matrix'))
        desired = sapien.Pose(joint_pos, t3d.quaternions.mat2quat(joint_rot))
        link = joint.get_child_link()
        link_offset = joint.global_pose.inv()*link.get_pose()
        target = entity.get_pose().inv()*desired*link_offset
        target_T = target.to_transformation_matrix()
        if side not in s.ik_models:
            s.ik_models[side] = entity.create_pinocchio_model()
        model = s.ik_models[side]
        link_idx = entity.get_links().index(link)
        mask = np.zeros(len(qfull), dtype=int)
        mask[indices] = 1
        limits = np.asarray(entity.get_qlimits())[indices]
        lo, hi = limits[:,0], limits[:,1]
        lo, hi = np.maximum(lo, -2*np.pi), np.minimum(hi, 2*np.pi)
        seeds = [('primary', primary.copy())]
        for delta in (np.pi,-np.pi):
            q = primary.copy(); q[-1] += delta
            seeds.append(('wrist_flip',q))
        if near is None:
            seeds.append(('canonical', self.canonical[side]))
        rng = np.random.default_rng(0)
        seeds += [('random'+str(i), (lo+hi)/2+rng.uniform(-1.5,1.5,6)) for i in range(3)]
        for label, q in seeds:
            initial = qfull.copy(); initial[indices] = np.clip(q, lo, hi)
            sol, ok, error = model.compute_inverse_kinematics(
                link_idx, target, initial_qpos=initial, active_qmask=mask,
                max_iterations=200, eps=1e-4, damp=1e-6)
            if not ok or not np.isfinite(sol).all():
                continue
            q = np.asarray(sol)[indices]
            if np.any(q < lo-1e-5) or np.any(q > hi+1e-5):
                continue
            if near is not None and np.max(np.abs(q-np.asarray(near))) > 1.0:
                continue
            model.compute_forward_kinematics(sol)
            actual = model.get_link_pose(link_idx).to_transformation_matrix()
            pe = float(np.linalg.norm(actual[:3,3]-target_T[:3,3]))
            re = float(np.degrees(np.arccos(np.clip(
                (np.trace(actual[:3,:3].T @ target_T[:3,:3])-1)/2,-1,1))))
            if pe < .005 and re < 2:
                self.ik_log.append(dict(side=side, strategy=label, pos_error=pe, rot_error_deg=re))
                return q
        raise ToolFailure('Multistart IK failed for '+side+' target '+str(pose[:3]))

    def segment(self, side, qtarget, grip, steps):
        s = self.service
        q0 = np.asarray(s._measured()[side+'_arm'])
        for q in interpolate_joints(q0, qtarget, steps):
            if s._episode_over():
                return
            action = s._hold_action()
            # Construct directly: the service override naming is not part of
            # the EmboEagle action contract and may vary between driver revisions.
            start = 0 if side == 'left' else 7
            action[start:start+6] = q
            action[start+6] = grip
            s._step(action, 'repair')
            if s._env.take_action_cnt % 8 == 0:
                s.capture()

    def grasp(self, selected, instruction, folder):
        image, pos, valid, Tgl, K = self.camera()
        answer = self.query(
            _private_text('tools.geometry_tools:grasp:003'),
            instruction, selected, image)
        side = answer['arm']
        # Grasp phases release, retract for perception, then settle.
        qnow = np.asarray(self.service._measured()[side+'_arm'])
        self.segment(side, qnow, 1., 10)
        self.segment(side, self.canonical[side], 1., 24)
        self.segment(side, self.canonical[side], 1., 10)
        if self.service._episode_over():
            return dict(arm=side, status='episode_ended_during_perception_preparation')
        image, pos, valid, Tgl, K = self.camera()
        mask, score, box = self.client.detect_and_segment(image, str(selected['target']))
        np.savez_compressed(folder/'perception.npz', image=image, mask=mask,
                            position=pos, valid=valid, cam2world_gl=Tgl, intrinsics=K)
        cv_from_gl = np.diag([1.,-1.,-1.,1.])
        Tcv = Tgl @ cv_from_gl
        pts = pos[valid,:3] @ cv_from_gl[:3,:3].T
        gravity = Tcv[:3,:3].T @ np.array([0.,0.,-1.])
        G, confidence = self.client.compute_grasp(
            pts, mask, image.shape[:2], K[0,0], fy_px=K[1,1],
            cx_px=K[0,2], cy_px=K[1,2], topdown_gravity=gravity)
        world = Tcv @ G
        approach = world[:3,2]
        contact = world[:3,3]+.1034*approach
        # GraspGen axes: z approach / x finger closing. ALOHA TCP axes:
        # x approach / y finger closing. This is only a rigid frame relabel.
        R = world[:3,[2,0,1]]
        pose = np.r_[contact, t3d.quaternions.mat2quat(R)]
        pre = pose.copy(); pre[:3] -= .08*approach
        qpre = self.solve(side, pre)
        qgrasp = self.solve(side, pose, seed=qpre, near=qpre)
        write(folder/'grasp.json', dict(arm=side, mask_score=score, box=box,
            confidence=confidence, grasp_camera=G.tolist(), contact_world=contact.tolist(),
            approach=approach.tolist(), tcp_pose=pose.tolist()))
        self.segment(side, qpre, 1., 40)
        self.segment(side, qgrasp, 1., 16)
        self.segment(side, qgrasp, 0., 10)
        retreat = self.service._ee_pose(side).copy(); retreat[2] += .10
        qretreat = self.solve(side, retreat, seed=qgrasp, near=qgrasp)
        self.segment(side, qretreat, 0., 24)
        return dict(arm=side, status='executed', grasp_confidence=confidence)

    def place(self, selected, instruction, folder):
        image, pos, valid, Tgl, K = self.camera()
        arm_answer = self.query(
            _private_text('tools.geometry_tools:place:004'),
            instruction, selected, image)
        side = arm_answer['arm']
        qnow = np.asarray(self.service._measured()[side+'_arm'])
        self.segment(side, qnow, 0., 10)
        lift = self.service._ee_pose(side).copy(); lift[2] += .10
        qlift = self.solve(side, lift, seed=qnow, near=qnow)
        self.segment(side, qlift, 0., 24)
        if self.service._episode_over():
            return dict(arm=side, status='episode_ended_during_perception_preparation')
        image, pos, valid, Tgl, K = self.camera()
        system = _VLM_POINT_SYSTEM_PROMPT+_private_text('tools.geometry_tools:place:005')
        system += '"'+side+_private_text('tools.geometry_tools:place:006')
        system += _private_text('tools.geometry_tools:place:007')
        answer = self.query(system, instruction, selected, image)
        if answer['arm'] != side:
            raise ToolFailure('Placement grounding changed the selected arm')
        x,y = float(answer['x_norm']),float(answer['y_norm'])
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ToolFailure('Placement pixel outside image')
        row = min(round(y*(image.shape[0]-1)),image.shape[0]-1)
        col = min(round(x*(image.shape[1]-1)),image.shape[1]-1)
        if not valid[row,col]:
            raise ToolFailure('No rendered depth at placement pixel')
        destination = Tgl[:3,:3] @ pos[row,col,:3]+Tgl[:3,3]
        measured = self.service._ee_pose(side)
        R = t3d.quaternions.quat2mat(measured[3:])
        closing = R[:,1].copy(); closing[2] = 0
        if np.linalg.norm(closing) < 1e-6:
            closing = np.array([0.,1.,0.])
        closing /= np.linalg.norm(closing)
        approach = np.array([0.,0.,-1.])
        topdown = t3d.quaternions.mat2quat(np.column_stack(
            [approach, closing, np.cross(approach,closing)]))
        plan = None
        for height in (.10,.07,.05):
            for quaternion in (measured[3:], topdown):
                pose = np.r_[destination+[0,0,height], quaternion]
                pre = pose.copy(); pre[2] += .08
                try:
                    qp = self.solve(side, pre)
                    qf = self.solve(side, pose, seed=qp, near=qp)
                    plan = qp,qf,pose,height
                    break
                except ToolFailure:
                    continue
            if plan is not None:
                break
        if plan is None:
            raise ToolFailure('No feasible placement release height')
        qp,qf,pose,height = plan
        Image.fromarray(image).save(folder/'placement_input.png')
        write(folder/'place.json', dict(answer=answer, pixel=[row,col],
            destination_world=destination.tolist(), release_height=height))
        self.segment(side, qp, 0., 40)
        self.segment(side, qf, 0., 16)
        self.segment(side, qf, 1., 10)
        retreat = self.service._ee_pose(side).copy(); retreat[2] += .10
        qr = self.solve(side, retreat, seed=qf, near=qf)
        self.segment(side, qr, 1., 24)
        self.segment(side, qr, 1., 20)
        return dict(arm=side, status='executed')

    def execute(self, selected, instruction):
        self.count += 1
        folder = self.out/'tools'/f'{self.count:03d}'
        folder.mkdir(parents=True, exist_ok=False)
        self.ik_log = []
        before = int(self.service._env.take_action_cnt)
        started = time.time()
        report = dict(selected=selected, start_step=before)
        try:
            if selected['op'] == 'grasp':
                report.update(self.grasp(selected, instruction, folder))
            elif selected['op'] == 'place':
                report.update(self.place(selected, instruction, folder))
            else:
                raise ValueError('Unknown tool '+str(selected))
        except requests.ConnectionError:
            raise  # Broken tool service is infrastructure failure, not a score.
        except ToolFailure as exc:
            report.update(status='tool_failure', error=str(exc))
        except requests.HTTPError as exc:
            response = exc.response
            detail = response.json().get('detail', '') if response is not None else ''
            if response is None or response.status_code != 422 or not any(
                    detail.startswith(prefix) for prefix in EXPECTED_PERCEPTION_FAILURES):
                raise
            report.update(status='tool_failure', error=detail)
        except RuntimeError as exc:
            # compute_grasp wraps HTTP errors in RuntimeError.
            detail = str(exc)
            if not any(detail.startswith('Grasp server returned 422: '+prefix)
                       for prefix in EXPECTED_PERCEPTION_FAILURES):
                raise
            report.update(status='tool_failure', error=detail)
        report.update(end_step=int(self.service._env.take_action_cnt),
                      seconds=time.time()-started, ik=self.ik_log)
        write(folder/'result.json', report)
        return report
