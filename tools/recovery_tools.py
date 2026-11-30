"""RGB-D reference memory and geometric recovery tools."""
import json
import math
import time
import numpy as np
import transforms3d as t3d
from vlm_bridge import write
from geometry_tools import ToolExecutor as OriginalTools, ToolFailure


class VerifiedTools(OriginalTools):
    def __init__(self, service, bridge, out):
        super().__init__(service, bridge, out)
        self.references = {}
        self.held = {}
        self.last_outcome = None
        self.reference_dir = self.out/'visual_references'
        self.reference_dir.mkdir()
        self.reference_errors = {}
        targets = service.case.get('visual_reference_targets', [])
        if service.case.get('task') == 'blocks_ranking_try' and targets == ['slot_0', 'slot_1', 'slot_2']:
            try:
                self.references.update(self.initial_row_slots())
            except ToolFailure as exc:
                self.reference_errors.update(dict.fromkeys(targets, str(exc)))
        else:
            for name in targets:
                try:
                    self.references[name] = self.estimate(name, self.reference_dir/name.replace(' ', '_'))
                except ToolFailure as exc:
                    self.reference_errors[name] = str(exc)
        write(self.reference_dir/'references.json', self.references)

    def initial_row_slots(self):
        """Recover the three initial top-face centers from the fixed ranking camera."""
        import cv2
        image, position, valid, transform, _ = self.camera()
        world = position[..., :3] @ transform[:3, :3].T + transform[:3, 3]
        hsv = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2HSV)
        x, y, z = world.transpose(2, 0, 1)
        roi = valid & (x > -.01) & (x < .48) & (abs(y) < .3)
        table = z[roi & (hsv[..., 1] < 50)]
        if not table.size:
            raise ToolFailure('Initial table surface is unavailable')
        height = np.median(table) + .04
        mask = roi & (hsv[..., 1] > 90) & (hsv[..., 2] > 65) & (z > height-.008) & (z < height+.12)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        centers = []
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] < 15:
                continue
            points = world[labels == i]
            top_z = np.quantile(points[:, 2], .9)
            top = points[points[:, 2] > top_z-.0015]
            if len(top) < 20 or abs(top_z-height) >= .008:
                continue
            xy = np.ascontiguousarray(top[:, :2], dtype=np.float32)
            center, dims, _ = cv2.minAreaRect(xy)
            if min(dims) >= .033 and max(dims) <= .060 and cv2.contourArea(cv2.convexHull(xy)) >= .0011:
                centers.append([*center, float(np.median(top[:, 2]))])
        if len(centers) != 3:
            raise ToolFailure('Could not identify three distinct initial RGB-D slots')
        return {f'slot_{i}': dict(center=center, yaw=0.) for i, center in enumerate(sorted(centers))}

    def segment(self, side, qtarget, grip, steps):
        return super().segment(side,np.asarray(qtarget,dtype=float),grip,steps)

    def reference(self, name):
        if name not in self.references:
            raise ToolFailure(f'Initial RGB-D reference unavailable: {name}')
        return self.references[name]

    def bind_reference(self, side, target):
        # Explicit VLM assertion: the object is still at its visible initial
        # reference. Store the full rigid transform before gripper occlusion.
        ref = self.reference(target)
        tcp = self.service._ee_pose(side)
        R = t3d.quaternions.quat2mat(tcp[3:])
        Robj = t3d.axangles.axangle2mat(np.array([0.,0.,1.]),ref['yaw'])
        self.held[side] = dict(target=target,
            local_center=(R.T @ (np.asarray(ref['center'])-tcp[:3])).tolist(),
            local_rotation=(R.T @ Robj).tolist(),
            yaw_delta=ref['yaw']-math.atan2(R[1,1],R[0,1]),
            estimate=ref, binding='VLM-confirmed initial RGB-D reference')
        return self.held[side]

    def estimate(self, name, prefix):
        image, pos, valid, T, K = self.camera()
        mask, score, box = self.client.detect_and_segment(image, name)
        mask = np.asarray(mask, dtype=bool)
        points = pos[valid & mask, :3] @ T[:3,:3].T + T[:3,3]
        if len(points) < 8:
            raise ToolFailure('Too few RGB-D points for '+name)
        # Use the visible top surface, excluding vertical side faces.
        top = points[points[:,2] >= np.quantile(points[:,2], .72)-.004]
        center = top.mean(0)
        xy = top[:,:2]-center[:2]
        values, vectors = np.linalg.eigh(xy.T @ xy)
        axis = vectors[:,-1]
        # A T's principal stem axis has a nonzero third moment. Fix its sign
        # using the silhouette, so two opposite orientations stay distinct.
        if np.mean((xy @ axis)**3) < 0:
            axis = -axis
        yaw = float(np.arctan2(axis[1], axis[0]))
        np.savez_compressed(str(prefix)+'.npz', image=image, mask=mask,
                            position=pos, valid=valid, cam2world_gl=T, intrinsics=K,
                            world_points=points, top_points=top)
        return dict(center=center.tolist(), yaw=yaw, axis=axis.tolist(),
                    score=float(score), count=len(top), box=np.asarray(box).tolist())

    def snapshot(self):
        return dict(tcp={s:self.service._ee_pose(s).tolist() for s in ('left','right')},
                    finger_opening={s:self.service._grip_norm(s) for s in ('left','right')},
                    held=self.held, refs=self.references, reference_errors=self.reference_errors,
                    last_tool=self.last_outcome)

    def point(self, x, y):
        image,pos,valid,T,K = self.camera()
        row,col = round(float(y)*(image.shape[0]-1)),round(float(x)*(image.shape[1]-1))
        if not (0 <= row < image.shape[0] and 0 <= col < image.shape[1]) or not valid[row,col]:
            raise ToolFailure('Invalid RGB-D grounding point')
        return T[:3,:3] @ pos[row,col,:3]+T[:3,3]

    def move(self, side, pose, grip, steps=24):
        q = self.solve(side, np.asarray(pose), seed=self.service._measured()[side+'_arm'])
        self.segment(side, q, grip, steps)

    def parallel(self, poses, grips, steps=24):
        q0 = {s:np.asarray(self.service._measured()[s+'_arm']) for s in poses}
        qt = {s:self.solve(s,np.asarray(p),seed=q0[s]) for s,p in poses.items()}
        for a in np.linspace(0,1,steps):
            if self.service._episode_over():
                return
            action = self.service._hold_action()
            for side in poses:
                i = 0 if side == 'left' else 7
                action[i:i+6] = q0[side]+a*(qt[side]-q0[side])
                action[i+6] = grips[side]
            self.service._step(action,'repair')
            if self.service._env.take_action_cnt % 8 == 0:
                self.service.capture()

    def bind(self, side, target, folder):
        if self.service._grip_norm(side) < .06:
            self.held.pop(side, None)
            raise ToolFailure('Empty closed gripper: cannot bind/place '+target)
        estimate = self.estimate(target, folder/(side+'_held'))
        tcp = self.service._ee_pose(side)
        R = t3d.quaternions.quat2mat(tcp[3:])
        if np.linalg.norm(np.asarray(estimate['center'])-tcp[:3]) > .08:
            raise ToolFailure('Segmented object is too far from the gripper; reject identity mismatch')
        self.held[side] = dict(target=target, local_center=(R.T @ (np.asarray(estimate['center'])-tcp[:3])).tolist(),
                               yaw_delta=estimate['yaw']-math.atan2(R[1,1],R[0,1]), estimate=estimate)
        return estimate

    def command(self, cmd, folder):
        s = self.service
        op = cmd['op']
        side = cmd.get('arm','right')
        arms = cmd.get('arms',[side])
        if op == 'lift':
            poses = {a:s._ee_pose(a).copy() for a in arms}
            for p in poses.values():
                p[2] += float(cmd.get('dz',.08))
            self.parallel(poses,{a:0. for a in arms},int(cmd.get('steps',24)))
        elif op == 'home':
            for a in arms:
                grip = float(cmd.get('grip', s._grip_cmd(a)))
                self.segment(a, self.canonical[a], grip, 24)
                if grip == 1.:
                    self.held.pop(a, None)
        elif op == 'release':
            for a in arms:
                self.segment(a,s._measured()[a+'_arm'],1.,10)
                self.held.pop(a,None)
        elif op == 'bind_reference':
            return self.bind_reference(side,cmd['target'])
        elif op == 'bind':
            return self.bind(side,cmd['target'],folder)
        elif op == 'grasp_point':
            # VLM supplies a visible top-surface pixel, not hidden object pose.
            point = self.point(cmd['x_norm'],cmd['y_norm'])
            angle = float(cmd.get('closing_yaw_deg',90))*np.pi/180
            closing = np.array([np.cos(angle),np.sin(angle),0.])
            approach = np.array([0.,0.,-1.])
            R = np.column_stack([approach,closing,np.cross(approach,closing)])
            pose = np.r_[point,t3d.quaternions.mat2quat(R)]
            pose[2] += float(cmd.get('contact_dz',-.018))
            pre = pose.copy(); pre[2] += .10
            self.held.pop(side, None)
            self.move(side,pre,1.,24)
            self.move(side,pose,1.,18)
            self.segment(side,s._measured()[side+'_arm'],0.,12)
            # Bind the VLM-selected visible surface point before lifting.
            # Do not re-identify an occluded object by a possibly ambiguous
            # colour phrase after grasping.
            closed_tcp = s._ee_pose(side).copy()
            Rclosed = t3d.quaternions.quat2mat(closed_tcp[3:])
            local_point = Rclosed.T @ (point-closed_tcp[:3])
            if np.linalg.norm(local_point) > .065:
                raise ToolFailure('Grounded grasp point too far from closed TCP')
            binding = dict(target=cmd['target'],local_center=local_point.tolist(),
                yaw_delta=0.,binding='VLM-selected pre-grasp RGB-D surface point',
                grounded_point=point.tolist(),closed_tcp=closed_tcp.tolist())
            lift = s._ee_pose(side).copy(); lift[2] += .10
            self.move(side,lift,0.,24)
            if s._grip_norm(side) < .06:
                raise ToolFailure('No object retained after grasp/lift')
            self.held[side] = binding
            return dict(grounded_point=point.tolist(),local_point=local_point.tolist())
        elif op in ('place_ref','place_point'):
            if side not in self.held:
                self.bind(side,cmd['target'],folder)
            if s._grip_norm(side) < .06:
                self.held.pop(side,None)
                raise ToolFailure('Object dropped before placement')
            held = self.held[side]
            current = s._ee_pose(side)
            R = t3d.quaternions.quat2mat(current[3:])
            if op == 'place_ref':
                ref = self.reference(cmd['reference'])
                dest = np.asarray(ref['center']).copy()
                if cmd.get('match_orientation',False):
                    if 'local_rotation' in held:
                        Robj = t3d.axangles.axangle2mat(np.array([0.,0.,1.]),ref['yaw'])
                        R = Robj @ np.asarray(held['local_rotation']).T
                    else:
                        current_yaw = math.atan2(R[1,1],R[0,1])+held['yaw_delta']
                        delta = ref['yaw']-current_yaw
                        R = t3d.axangles.axangle2mat(np.array([0.,0.,1.]),delta) @ R
            else:
                dest = self.point(cmd['x_norm'],cmd['y_norm'])
                # The pixel is on the table. The reference top supplies height.
                ref = self.references.get(held['target'])
                dest[2] = float(ref['center'][2]) if ref else dest[2]+.04
            dest += np.asarray(cmd.get('offset',[0,0,0]),dtype=float)
            dest[2] += float(cmd.get('release_clearance',.004))
            pose = np.r_[dest-R @ np.asarray(held['local_center']),t3d.quaternions.mat2quat(R)]
            lift = current.copy(); lift[2] = max(current[2],pose[2]+.10)
            self.move(side,lift,0.,18)
            pre = pose.copy(); pre[2] += .08
            self.move(side,pre,0.,30)
            self.move(side,pose,0.,20)
            self.segment(side,s._measured()[side+'_arm'],1.,10)
            self.held.pop(side,None)
            retreat = s._ee_pose(side).copy(); retreat[2] += .09
            self.move(side,retreat,1.,18)
            return dict(destination=dest.tolist(),tcp_release=pose.tolist())
        elif op == 'press_point':
            p = self.point(cmd['x_norm'],cmd['y_norm'])
            R = np.array([[0,0,1],[0,1,0],[-1,0,0]],dtype=float)
            pose = np.r_[p,t3d.quaternions.mat2quat(R)]
            pre = pose.copy(); pre[2] += .07
            self.move(side,pre,0.,24)
            pose[2] -= float(cmd.get('depth',.014))
            self.move(side,pose,0.,20)
            self.segment(side,s._measured()[side+'_arm'],0.,16)
            self.move(side,pre,0.,18)
            return dict(grounded_button=p.tolist())
        else:
            raise ValueError('Unknown repair operation '+str(op))

    def execute_plan(self, commands, instruction):
        self.count += 1
        folder = self.out/'tools'/f'{self.count:03d}'
        folder.mkdir(parents=True)
        self.ik_log = []
        record = dict(selected=dict(kind='geometric_plan',commands=commands),
                      instruction=instruction,start_step=int(self.service._env.take_action_cnt),commands=[])
        try:
            for cmd in commands:
                if self.service._episode_over():
                    break
                detail = self.command(cmd,folder)
                record['commands'].append(dict(command=cmd,detail=detail))
            record['status'] = 'executed'
        except (ToolFailure, KeyError, ValueError, TypeError) as exc:
            record.update(status='tool_failure', error=str(exc), failed_command=cmd)
        record.update(end_step=int(self.service._env.take_action_cnt),ik=self.ik_log)
        write(folder/'result.json',record)
        self.last_outcome = record
        return record
