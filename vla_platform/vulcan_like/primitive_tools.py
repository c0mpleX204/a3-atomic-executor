"""Generic scene queries and robot commands. No task policy or expert calls.

Scene queries expose simulator geometry, as VULCAN's 3D editor tools do.
No query chooses a grasp, target, waypoint, ordering, or task transition.
"""
from __future__ import annotations

import itertools

import cv2
import mujoco
import numpy as np

from a3_executor import A3Executor


def vector(value, n=3):
    value = np.asarray(value, dtype=float)
    if value.shape != (n,) or not np.isfinite(value).all():
        raise ValueError(f'Expected finite {n}-vector')
    return value


def basis(closing, approach):
    x, y = vector(closing), vector(approach)
    if min(np.linalg.norm(x), np.linalg.norm(y)) < 1e-8:
        raise ValueError('Axis direction has zero length')
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    y = y - x * (x @ y)
    if np.linalg.norm(y) < .1:
        raise ValueError('Closing and approach axes must be independent')
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def function(name, description, properties, required):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties, 'required': required,
                           'additionalProperties': False}}}


VEC = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
POSE_ARGS = {'pad_center_world_m': VEC, 'closing_axis_world': VEC, 'approach_axis_world': VEC}
TOOLS = [
    function('robot_state', 'Read robot FK, gripper calibration, opening and tactile force. No scene targets.', {}, []),
    function('list_objects_in_area', 'List visible scene object names in a normalized image rectangle. '
             'Simulator instance IDs, not a learned perception result. Returns at most 12 objects.',
             {'rectangle_1000': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}}, ['rectangle_1000']),
    function('ray_probe', 'Probe a normalized RGB pixel (x right, y down), returning first-hit geometry and object identity.',
             {'pixel_1000': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2}}, ['pixel_1000']),
    function('inspect_object', 'Query a named free scene body: pose, oriented bounds and collision geom dimensions. '
             'Does not propose a grasp or placement.', {'object_name': {'type': 'string'}}, ['object_name']),
    function('probe_pose', 'Check endpoint IK for a proposed pad-midpoint pose without moving. '
             'Closing axis is jaw separation direction; approach axis points from gripper base toward fingertips. '
             'Both are WORLD vectors. Jaw-axis sign is symmetric: reports IK for both signs. '
             'This is not path collision checking.', POSE_ARGS, list(POSE_ARGS)),
    function('solve_pose_constraints', 'Generic geometric/IK solver: keep the requested pad point and jaw '
             'separation line, search approach directions within an explicitly permitted tilt from your '
             'preferred direction. Returns reachable candidates only; does NOT move or choose an object, '
             'grasp height, path or task phase. Use when a fixed approach direction has no IK solution.',
             {'pad_center_world_m':VEC,'closing_axis_world':VEC,'preferred_approach_axis_world':VEC,
              'max_approach_tilt_deg':{'type':'number','minimum':0,'maximum':60}},
             ['pad_center_world_m','closing_axis_world','preferred_approach_axis_world','max_approach_tilt_deg']),
    function('move_gripper', 'Move the gripper PAD MIDPOINT to a WORLD position with chosen closing and approach '
             'axes. Only one motion; does not open/close the gripper or decide any next step. '
             'The generic pose solver chooses a reachable equivalent jaw-axis sign nearest current orientation. '
             'Keeps the last gripper opening command. Endpoint IK and workspace guards apply; path is not collision-checked.',
             {**POSE_ARGS, 'speed_m_per_tick': {'type': 'number', 'minimum': .0005, 'maximum': .004},
              'max_ticks': {'type': 'integer', 'minimum': 1, 'maximum': 180}}, [*POSE_ARGS, 'speed_m_per_tick', 'max_ticks']),
    function('set_gripper', 'Command opening for a chosen number of control ticks without moving the arm. '
             '0 closed, 1 open. Actual opening may remain above zero when touching an object. '
             'Does NOT declare a grasp or perform a lift.',
             {'opening': {'type': 'number', 'minimum': 0, 'maximum': 1},
              'ticks': {'type': 'integer', 'minimum': 1, 'maximum': 60}}, ['opening', 'ticks']),
    function('wait', 'Hold current arm/gripper commands for explicit physics ticks and observe again.',
             {'ticks': {'type': 'integer', 'minimum': 1, 'maximum': 60}}, ['ticks']),
    function('finish', 'Stop issuing actions and state your assessment. Runtime scores the task separately.',
             {'status': {'type': 'string', 'enum': ['success', 'failed', 'uncertain']},
              'reason': {'type': 'string'}}, ['status', 'reason'])]


class PrimitiveTools:
    def __init__(self, env, sensor, on_tick, *, max_total_ticks=1600):
        self.env, self.sensor, self.on_tick = env, sensor, on_tick
        self.model, self.data = env.model, env.data
        self.executor = A3Executor(env)
        self.ticks, self.max_ticks = 0, max_total_ticks
        self.call_index = 0
        self.trace = []
        self.observation = sensor.capture('front')
        self.model.vis.global_.offwidth = max(640, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(480, self.model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        site = self.executor._site
        R = self.data.site_xmat[site].reshape(3, 3)
        pads = self.data.geom_xpos[list(env._left_finger_geoms)]
        midpoint = pads.mean(axis=0)
        self.pad_local = R.T @ (midpoint - self.data.site_xpos[site])
        closing_local = R.T @ (pads[1] - pads[0])
        base = self.model.geom('L_2f85_base_collision').id
        approach_local = R.T @ (midpoint - self.data.geom_xpos[base])
        self.local_basis = basis(closing_local, approach_local)

    def close(self):
        self.renderer.close()

    def _ancestor(self, body):
        while body:
            count = int(self.model.body_jntnum[body])
            j = int(self.model.body_jntadr[body])
            if count and self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                return int(body)
            if self.model.body_parentid[body] == 0:
                return int(body)
            body = int(self.model.body_parentid[body])
        return None

    def _body_name(self, body):
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body)

    def robot_state(self):
        eef = self.executor.get_eef_pose()
        R = self.data.site_xmat[self.executor._site].reshape(3, 3)
        frame = R @ self.local_basis
        contacts = []
        for contact in self.data.contact:
            for finger in self.env._left_finger_geoms:
                if finger in (contact.geom1, contact.geom2):
                    other = int(contact.geom2 if contact.geom1 == finger else contact.geom1)
                    body = self._ancestor(int(self.model.geom_bodyid[other]))
                    contacts.append({'finger_geom': mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, finger),
                                     'object': self._body_name(body) if body else 'fixed_scene_geometry'})
        return {'eef_pose_world_wxyz': eef.tolist(), 'pad_center_world_m': (eef[:3] + R @ self.pad_local).tolist(),
                'closing_axis_world': frame[:, 0].tolist(), 'approach_axis_world': frame[:, 1].tolist(),
                'pad_center_offset_in_eef_m': self.pad_local.tolist(),
                'opening_actual': self.executor.get_gripper_opening(),
                'opening_command': float(self.env.last_applied_action[7]),
                'left_touch_force_N': [float(self.env._sensor(name)[0]) for name in
                                      ('L_finger_inner_touch_sensor', 'L_finger_outer_touch_sensor')],
                'simulator_finger_contact_identities': contacts,
                'pad_collision_half_sizes_m': self.model.geom_size[list(self.env._left_finger_geoms)].tolist(),
                'pad_collision_axes_world_columns': self.data.geom_xmat[list(self.env._left_finger_geoms)].reshape(2, 3, 3).tolist(),
                'nominal_max_jaw_gap_m': .085,
                'world_gravity': self.model.opt.gravity.tolist(), 'time_s': float(self.data.time)}

    def list_objects_in_area(self, rectangle_1000, *, limit=12):
        r = vector(rectangle_1000, 4)
        if np.any(r < 0) or np.any(r > 1000) or r[2] <= r[0] or r[3] <= r[1]:
            raise ValueError('rectangle must be [xmin,ymin,xmax,ymax] within [0,1000]')
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera='front')
            segmentation = self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()
        h, w = segmentation.shape[:2]
        x0, y0, x1, y1 = np.rint(r / 1000 * [w - 1, h - 1, w - 1, h - 1]).astype(int)
        crop = segmentation[y0:y1 + 1, x0:x1 + 1]
        body_masks = {}
        for geom in np.unique(crop[..., 0][crop[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]):
            if geom < 0:
                continue
            body = self._ancestor(int(self.model.geom_bodyid[geom]))
            if body is not None:
                mask = (segmentation[..., 0] == geom) & (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                body_masks[body] = body_masks.get(body, np.zeros((h, w), bool)) | mask
        objects = []
        for body, mask in body_masks.items():
            v, u = np.nonzero(mask)
            objects.append({'object_name': self._body_name(body), 'visible_pixels_in_area': int(mask[y0:y1+1,x0:x1+1].sum()),
                'visible_bbox_1000': [float(u.min() / (w-1) * 1000), float(v.min() / (h-1) * 1000),
                                      float(u.max() / (w-1) * 1000), float(v.max() / (h-1) * 1000)]})
        objects.sort(key=lambda o: o['visible_pixels_in_area'], reverse=True)
        return {'objects': objects[:limit], 'truncated': len(objects) > limit,
                'provenance': 'Explicit simulator instance query, not learned recognition'}

    def ray_probe(self, pixel_1000):
        uv = vector(pixel_1000, 2)
        if np.any(uv < 0) or np.any(uv > 1000):
            raise ValueError('pixel outside [0,1000]')
        obs = self.observation
        h, w = obs.depth_m.shape
        ray = np.linalg.solve(obs.K, [uv[0] * (w-1)/1000, uv[1] * (h-1)/1000, 1.])
        direction = obs.camera_to_output[:3, :3] @ ray
        direction /= np.linalg.norm(direction)
        geom = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(self.model, self.data, obs.camera_to_output[:3, 3].copy(), direction,
                                  None, 1, -1, geom)
        if distance < 0:
            return {'hit': False}
        body = self._ancestor(int(self.model.geom_bodyid[geom[0]]))
        return {'hit': True, 'point_world_m': (obs.camera_to_output[:3, 3] + direction * distance).tolist(),
                'object_name': self._body_name(body) if body else None,
                'geom_name': mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom[0]))}

    def inspect_object(self, object_name):
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, object_name)
        if body < 1 or self._ancestor(body) != body:
            raise ValueError('Inspect requires a root scene-body name returned by scene queries')
        R = self.data.xmat[body].reshape(3, 3)
        position = self.data.xpos[body]
        points, geoms = [], []
        signs = np.array(list(itertools.product([-1, 1], repeat=3)))
        for gid in np.flatnonzero((self.model.geom_bodyid == body) & (self.model.geom_contype != 0)):
            local_center, extent = self.model.geom_aabb[gid, :3], self.model.geom_aabb[gid, 3:]
            gR, gp = self.data.geom_xmat[gid].reshape(3, 3), self.data.geom_xpos[gid]
            corners = (local_center + signs * extent) @ gR.T + gp
            points.extend((corners - position) @ R)
            geoms.append({'geom_name': mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)),
                          'type': int(self.model.geom_type[gid]), 'center_world_m': gp.tolist(),
                          'axes_world_columns': gR.tolist(), 'aabb_center_in_geom_m': local_center.tolist(),
                          'aabb_half_sizes_in_geom_m': extent.tolist()})
        if not points:
            raise ValueError('Body has no collision geometry')
        points = np.asarray(points)
        low, high = points.min(axis=0), points.max(axis=0)
        return {'object_name': object_name, 'body_origin_world_m': position.tolist(),
                'axes_world_columns': R.tolist(), 'bounds_in_body_frame_m': [low.tolist(), high.tolist()],
                'obb_center_world_m': (position + R @ ((low+high)/2)).tolist(),
                'obb_half_sizes_m': ((high-low)/2).tolist(), 'collision_geoms': geoms,
                'obb_axes': [{'local_axis':label,'full_length_m':float(high[i]-low[i]),
                              'direction_world':R[:,i].tolist()} for i,label in enumerate(('x','y','z'))],
                'provenance': 'Simulator geometry query, not a predicted grasp or placement'}

    def _pose(self, pad_center_world_m, closing_axis_world, approach_axis_world):
        p = vector(pad_center_world_m)
        if np.any(p < [-.10, -.15, .74]) or np.any(p > [.40, .50, 1.15]):
            raise ValueError('Proposed pad midpoint exceeds this prototype workspace')
        R = basis(closing_axis_world, approach_axis_world) @ self.local_basis.T
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        return np.r_[p - R @ self.pad_local, quat]

    def _candidates(self, pad_center_world_m, closing_axis_world, approach_axis_world):
        current=self.executor.get_eef_pose()[3:]
        candidates=[]
        for sign in (1,-1):
            closing=vector(closing_axis_world)*sign
            target=self._pose(pad_center_world_m,closing,approach_axis_world)
            candidates.append({'closing_axis_world':closing.tolist(),
                'ik_endpoint_ok':bool(self.executor._ik_residual_ok(target)),
                'eef_target_world_wxyz':target.tolist(),
                'orientation_change_rad':float(2*np.arccos(np.clip(abs(current@target[3:]),0,1)))})
        return candidates

    def probe_pose(self, **kwargs):
        candidates=self._candidates(**kwargs)
        return {'ik_endpoint_ok':any(c['ik_endpoint_ok'] for c in candidates),
                'equivalent_jaw_axis_candidates':candidates,'path_collision_checked':False,
                'interpretation':'Endpoint local-IK results only, not proof of global reachability or path clearance.'}

    def solve_pose_constraints(self,pad_center_world_m,closing_axis_world,
                               preferred_approach_axis_world,max_approach_tilt_deg):
        from scipy.spatial.transform import Rotation
        if not np.isfinite(max_approach_tilt_deg) or not 0<=max_approach_tilt_deg<=60:
            raise ValueError('Invalid approach tilt constraint')
        B=basis(closing_axis_world,preferred_approach_axis_world)
        angles=[0.]
        for angle in np.arange(10,max_approach_tilt_deg+1e-6,10):
            angles.extend([float(angle),float(-angle)])
        candidates=[]
        for angle in angles:
            direction=Rotation.from_rotvec(B[:,0]*np.deg2rad(angle)).apply(B[:,1])
            for candidate in self._candidates(pad_center_world_m,B[:,0],direction):
                if candidate['ik_endpoint_ok']:
                    candidates.append({**candidate,'approach_axis_world':direction.tolist(),
                                       'approach_deviation_deg':abs(angle)})
        candidates.sort(key=lambda c:(c['approach_deviation_deg'],c['orientation_change_rad']))
        return {'candidates':candidates[:4],'position_unchanged':True,'path_collision_checked':False,
                'object_collision_checked':False,'physical_grasp_success_not_assumed':True}

    def _tick(self, result, name):
        self.ticks += 1
        row = {'tick': self.ticks, 'tool_call_index': self.call_index, 'tool': name,
               'status': result.status, 'eef_pose': result.eef_pose.tolist(),
               'opening': result.gripper_opening, 'reason': result.reason}
        self.trace.append(row)
        self.on_tick(self.ticks, name, row)
        if self.ticks >= self.max_ticks:
            raise ValueError('Runtime total control-tick budget exhausted')
        if result.status == 'failure':
            return False
        return True

    def move_gripper(self, pad_center_world_m, closing_axis_world, approach_axis_world,
                     speed_m_per_tick, max_ticks):
        candidates=self._candidates(pad_center_world_m,closing_axis_world,approach_axis_world)
        good=[c for c in candidates if c['ik_endpoint_ok']]
        if not good:
            return {'status':'failure','reason':'No jaw-axis sign passed local endpoint IK',
                    'pose_candidates':candidates,'robot':self.robot_state()}
        chosen=min(good,key=lambda c:c['orientation_change_rad'])
        target=np.asarray(chosen['eef_target_world_wxyz'])
        if not .0005 <= speed_m_per_tick <= .004 or type(max_ticks) is not int or not 1 <= max_ticks <= 180:
            raise ValueError('Invalid speed or tick budget')
        for _ in range(max_ticks):
            previous_time = float(self.data.time)
            result = self.executor.servo_to(target, speed=speed_m_per_tick, max_steps=max_ticks)
            # A rejected IK query may perform no physical step.
            if float(self.data.time) > previous_time:
                self._tick(result, 'move_gripper')
            if result.status != 'running':
                break
        return {'status': result.status, 'reason': result.reason, 'position_error_m': result.position_error_m,
                'rotation_error_rad': result.rotation_error_rad,'resolved_pose':chosen,'robot':self.robot_state()}

    def set_gripper(self, opening, ticks):
        if not np.isfinite(opening) or not 0 <= opening <= 1 or type(ticks) is not int or not 1 <= ticks <= 60:
            raise ValueError('Invalid opening or tick budget')
        for _ in range(ticks):
            result = self.executor.servo_delta([0, 0, 0], [0, 0, 0], opening=opening)
            if not self._tick(result, 'set_gripper'):
                break
        return {'command_issued': True, 'grasp_success_not_assumed': True, 'robot': self.robot_state()}

    def wait(self, ticks):
        if type(ticks) is not int or not 1 <= ticks <= 60:
            raise ValueError('Invalid wait budget')
        for _ in range(ticks):
            if not self._tick(self.executor.hold(), 'wait'):
                break
        return {'robot': self.robot_state()}

    def dispatch(self, name, arguments):
        if name not in {t['function']['name'] for t in TOOLS} or name == 'finish':
            raise ValueError('Unsupported primitive tool')
        self.call_index += 1
        result = getattr(self, name)(**arguments)
        self.observation = self.sensor.capture('front')
        return result
