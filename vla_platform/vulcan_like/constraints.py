"""Geometric candidate generation, sampled collision checks and physical A3 actions."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .primitive_tools import basis


UP = np.array([0., 0., 1.])
CORNERS = np.array(list(product((-1., 1.), repeat=3)))


class Rejected(RuntimeError):
    pass


@dataclass
class Candidate:
    id: str
    waypoints: list
    opening: float
    score: float


class ConstraintSolver:
    def __init__(self, tools, on_tick):
        self.tools = tools
        self.env = tools.env
        self.model = self.env.model
        self.data = self.env.data
        self.scratch = mj.MjData(self.model)
        self.on_tick = on_tick
        self.qids = tools.executor._qpos
        self.site = tools.executor._site
        self.pads = set(self.env._left_finger_geoms)
        self.finger_qids = self.model.jnt_qposadr[list(self.env._finger_joints['L'])]
        self.state_spec = mj.mjtState.mjSTATE_INTEGRATION
        self.state_size = mj.mj_stateSize(self.model, self.state_spec)
        self.arm_geoms = set()
        arm_bodies = {int(self.model.jnt_bodyid[self.model.joint(n).id]) for n in self.env._qpos_ids if n.startswith('L_')}
        for geom in range(self.model.ngeom):
            body = int(self.model.geom_bodyid[geom])
            while body and body not in arm_bodies:
                body = int(self.model.body_parentid[body])
            if body in arm_bodies:
                self.arm_geoms.add(geom)
        if not self.pads <= self.arm_geoms:
            raise RuntimeError('Left arm geometry could not be identified')
        self.ticks = 0

    def checkpoint(self):
        state = np.empty(self.state_size)
        mj.mj_getState(self.model, self.data, state, self.state_spec)
        return state, self.env.last_applied_action, self.env._step_count, self.env._success_hold_count

    def restore(self, checkpoint):
        state, action, steps, hold = checkpoint
        mj.mj_setState(self.model, self.data, state, self.state_spec)
        self.env._last_applied_action = action.copy()
        self.env._step_count, self.env._success_hold_count = steps, hold
        self.env._safety_stop, self.env._safety_reason = False, None
        mj.mj_forward(self.model, self.data)

    def bounds(self, name):
        geometry = self.tools.inspect_object(name)
        return (np.array(geometry['obb_center_world_m']), np.array(geometry['axes_world_columns']),
                np.array(geometry['obb_half_sizes_m']))

    def item(self, name):
        body = self.model.body(name).id
        if body not in self.env._cookie_bodies:
            raise ValueError('This benchmark accepts only a movable cookie as the workpiece')
        return body, self.env._cookie_bodies.index(body)

    def _pose(self, center, closing, approach):
        rotation = basis(closing, approach) @ self.tools.local_basis.T
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, rotation.ravel())
        return np.r_[center - rotation @ self.tools.pad_local, quat]

    def _ik(self, pose, seed):
        self.env._ik._work.qpos[:] = self.data.qpos
        q = self.env.solve_ik(pose[:3], pose[3:], seed)
        self.scratch.qpos[:] = self.data.qpos
        self.scratch.qpos[self.qids] = q
        mj.mj_kinematics(self.model, self.scratch)
        quat = np.empty(4)
        error = np.empty(3)
        mj.mju_mat2Quat(quat, self.scratch.site_xmat[self.site])
        mj.mju_subQuat(error, pose[3:], quat)
        if np.linalg.norm(self.scratch.site_xpos[self.site] - pose[:3]) > .0018 or np.linalg.norm(error) > .04:
            raise Rejected('endpoint_ik')
        return q

    def _attachment(self, body):
        rotation = self.data.site_xmat[self.site].reshape(3, 3)
        return (rotation.T @ (self.data.xpos[body] - self.data.site_xpos[self.site]),
                rotation.T @ self.data.xmat[body].reshape(3, 3))

    def _collision(self, data, body, carry=False, penetration=.00025):
        for contact in data.contact:
            if contact.dist >= -penetration:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            body_a, body_b = int(self.model.geom_bodyid[a]), int(self.model.geom_bodyid[b])
            if a in self.arm_geoms or b in self.arm_geoms:
                if ((a in self.pads and body_b == body) or (b in self.pads and body_a == body)) and contact.dist >= -.004:
                    continue
            elif not carry or body not in (body_a, body_b):
                continue
            return [self.model.geom(g).name or str(g) for g in (a, b)]
        return None

    def _check_segment(self, start, goal, opening, body, held):
        steps = max(2, int(np.ceil(np.max(np.abs(goal - start)) / .018)))
        for q in np.linspace(start, goal, steps + 1)[1:]:
            self.scratch.qpos[:] = self.data.qpos
            self.scratch.qpos[self.qids] = q
            self.scratch.qpos[self.finger_qids] = self.env.GRIPPER_RANGE_M * (1 - opening)
            if held is not None:
                mj.mj_kinematics(self.model, self.scratch)
                rotation = self.scratch.site_xmat[self.site].reshape(3, 3)
                addr = int(self.model.jnt_qposadr[self.model.body_jntadr[body]])
                self.scratch.qpos[addr:addr+3] = self.scratch.site_xpos[self.site] + rotation @ held[0]
                mj.mju_mat2Quat(self.scratch.qpos[addr+3:addr+7], (rotation @ held[1]).ravel())
            mj.mj_kinematics(self.model, self.scratch)
            mj.mj_comPos(self.model, self.scratch)
            mj.mj_collision(self.model, self.scratch)
            collision = self._collision(self.scratch, body, held is not None)
            if collision:
                raise Rejected('sampled_collision:' + '/'.join(collision))

    def _path(self, poses, opening, body, held=None):
        seed = self.data.qpos[self.qids].copy()
        path = []
        for pose in poses:
            q = self._ik(pose, seed)
            self._check_segment(seed, q, opening, body, held)
            path.append((pose, q))
            seed = q
        return path

    def solve_grasp(self, name, max_tilt, limit=3):
        body, _ = self.item(name)
        center, axes, half = self.bounds(name)
        vertical = int(np.argmax(np.abs(axes.T @ UP)))
        closing_index = min((i for i in range(3) if i != vertical), key=lambda i: half[i])
        closing_axis = axes[:, closing_index]
        current = np.array(self.tools.robot_state()['closing_axis_world'])
        if current @ closing_axis < 0:
            closing_axis = -closing_axis
        height = float(np.abs(axes.T @ UP) @ half)
        full_gap = 2 * self.env.GRIPPER_RANGE_M
        opening_values = [max(.015, (2 * half[closing_index] + margin) / full_gap) for margin in (-.003, -.001, .001)]
        tilts = [0, *[sign * angle for angle in (15, 30, 40, 50) if angle <= max_tilt for sign in (-1, 1)]]
        found, rejected = [], []
        for tilt, sign, (depth, opening) in product(tilts, (1, -1), product((.0025, .0045, .001), opening_values)):
            closing = closing_axis * sign
            approach = Rotation.from_rotvec(closing_axis * np.deg2rad(tilt)).apply(-UP)
            pick = center + (height - depth) * UP
            poses = [self._pose(pick + distance * UP, closing, approach) for distance in (.075, .025, 0.)]
            try:
                if opening > 1:
                    raise Rejected('jaw_width')
                path = self._path(poses, opening, body)
                # Preflight an escape direction before making contact.
                lift_pose = self._pose(pick + .064 * UP, closing, approach)
                self._ik(lift_pose, path[-1][1])
            except Rejected as exc:
                rejected.append(str(exc))
                continue
            found.append(Candidate(f'g{tilt:+d}-{sign:+d}-{depth:.4f}-{opening:.4f}', path + [(lift_pose, None)],
                                   opening, abs(tilt) + 100 * depth))
            if len(found) >= limit:
                break
        return found, rejected

    def solve_place(self, name, container, hint_world=None, limit=3):
        body, _ = self.item(name)
        obj_center, obj_axes, obj_half = self.bounds(name)
        bin_center, bin_axes, bin_half = self.bounds(container)
        geometry = self.tools.inspect_object(container)
        # The adapter assumes an upright open tray. Detect its floor from the
        # broad, shallow collision box, with walls from surrounding components.
        geoms = geometry['collision_geoms']
        if len(geoms) < 5 or abs(bin_axes[:, 2] @ UP) < .99:
            raise Rejected('unsupported_container_geometry')
        floor = max(geoms, key=lambda g: np.prod(g['aabb_half_sizes_in_geom_m'][:2]))
        floor_top = float(floor['center_world_m'][2] + floor['aabb_half_sizes_in_geom_m'][2])
        room = np.array(floor['aabb_half_sizes_in_geom_m'][:2]) - .008
        start_site = self.data.site_xpos[self.site].copy()
        wrist = self.data.site_xmat[self.site].reshape(3, 3).copy()
        relative_center = wrist.T @ (obj_center - start_site)
        held = self._attachment(body)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, wrist.ravel())
        opening = float(self.env.current_joint_action[7])
        half_world = np.abs(bin_axes.T @ obj_axes) @ obj_half
        remaining = room - half_world[:2]
        if np.any(remaining <= 0):
            raise Rejected('insufficient_container_clearance')
        hint = np.zeros(2) if hint_world is None else (bin_axes.T @ (hint_world-bin_center))[:2]
        fractions = [(0, 0), (-.55, 0), (.55, 0), (0, -.55), (0, .55), (-.55, -.55), (.55, .55)]
        fractions.sort(key=lambda p: np.linalg.norm(np.array(p) * remaining - hint))
        found, rejected = [], []
        for xy, release_height in product(fractions, (.0025, .006)):
            center = bin_center + bin_axes[:, :2] @ (remaining * xy)
            center[2] = floor_top + float(np.abs(obj_axes.T @ UP) @ obj_half) + release_height
            final = center - wrist @ relative_center
            above = final.copy()
            above[2] = max(start_site[2], final[2] + float(2 * bin_half[2]) + .034)
            try:
                path = self._path([np.r_[above, quat], np.r_[final, quat]], opening, body, held)
                retreat = self._ik(np.r_[above, quat], path[-1][1])
            except Rejected as exc:
                rejected.append(str(exc))
                continue
            found.append(Candidate(f'p{xy}-{release_height}', path + [(np.r_[above, quat], retreat)], opening,
                                   float(np.linalg.norm(remaining * xy - hint))))
            if len(found) >= limit:
                break
        return found, rejected

    def _step(self, joints, opening, phase, body, carried=False):
        if self.ticks >= 1700:
            raise Rejected('control_tick_limit')
        action = self.env.last_applied_action
        action[:7], action[7] = joints, opening
        _, _, terminated, truncated, _ = self.env.step(action)
        self.ticks += 1
        self.on_tick(self.ticks, phase)
        if terminated or truncated:
            raise Rejected('environment_termination')
        collision = self._collision(self.data, body, carried, penetration=.0015)
        if collision:
            raise Rejected('physical_collision:' + '/'.join(collision))

    def _move(self, waypoint, opening, body, phase, carried=False):
        pose, goal = waypoint
        start = self.env.last_applied_action[:7]
        steps = max(1, int(np.ceil(np.max(np.abs(goal - start)) / .018)))
        for joints in np.linspace(start, goal, steps + 1)[1:]:
            self._step(joints, opening, phase, body, carried)
        for _ in range(18):
            if np.linalg.norm(self.data.site_xpos[self.site] - pose[:3]) < .0035:
                return
            self._step(goal, opening, phase, body, carried)
        raise Rejected('tracking_error')

    def _jaw(self, opening, body, phase, ticks):
        joints = self.env.last_applied_action[:7]
        for _ in range(ticks):
            self._step(joints, opening, phase, body)

    def execute_grasp(self, name, candidate):
        body, index = self.item(name)
        initial_height = float(self.data.xpos[body, 2])
        self._jaw(candidate.opening, body, 'preopen', 23)
        for waypoint in candidate.waypoints[:-1]:
            self._move(waypoint, candidate.opening, body, 'approach')
        self._jaw(0., body, 'close', 22)
        if not all(self.env.privileged_left_finger_contacts(index)):
            raise Rejected('bilateral_grip_contact_missing')
        lift_pose = candidate.waypoints[-1][0]
        start_pose = self.tools.executor.get_eef_pose()
        # Close can shift the object. Use actual grasp-relative geometry for
        # post-lift verification, and verify intermediate vertical IK targets.
        held = self._attachment(body)
        for fraction in (.25, .5, .75, 1.):
            target = np.r_[start_pose[:3] + fraction * (lift_pose[:3]-start_pose[:3]), lift_pose[3:]]
            q = self._ik(target, self.env.last_applied_action[:7])
            self._move((target, q), 0., body, 'lift')
        rise = float(self.data.xpos[body, 2] - initial_height)
        slip = float(np.linalg.norm(self._attachment(body)[0] - held[0]))
        if rise < .04 or slip > .016 or not all(self.env.privileged_left_finger_contacts(index)):
            raise Rejected(f'grasp_lost:rise={rise:.4f},slip={slip:.4f}')
        return {'held_object': name, 'lift_m': rise, 'relative_slip_m': slip, 'bilateral_contact': True}

    def execute_place(self, name, candidate):
        body, index = self.item(name)
        held = self._attachment(body)[0]
        for waypoint in candidate.waypoints[:-1]:
            self._move(waypoint, 0., body, 'carry', carried=True)
            if np.linalg.norm(self._attachment(body)[0] - held) > .016:
                raise Rejected('object_slipped_during_carry')
        release = min(.22, max(.10, candidate.opening + .08))
        self._jaw(release, body, 'release', 18)
        retreat = candidate.waypoints[-1]
        self._check_segment(self.data.qpos[self.qids], retreat[1], release, body, None)
        self._move(retreat, release, body, 'retreat')
        self._jaw(release, body, 'settle', 22)
        if not self.env.privileged_cookie_in_target(index) or any(self.env.privileged_left_finger_contacts(index)):
            raise Rejected('object_not_released_and_settled_in_target')
        return {'placed_object': name, 'settled': True, 'released': True}
