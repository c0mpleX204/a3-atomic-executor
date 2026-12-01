"""Physical group grasp and placement for the A3 two-column packing scene."""
from dataclasses import dataclass
from itertools import product

import mujoco as mj
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .batch_task import BatchTask
from .constraints import Candidate, ConstraintSolver, Rejected, UP


@dataclass
class GroupPlacement(Candidate):
    column: int
    rows: list[int]
    release_opening: float
    physical_column: int


class BatchSolver(ConstraintSolver):
    def __init__(self, tools, on_tick):
        super().__init__(tools, on_tick)
        self.task = BatchTask(self.env)

    def checkpoint(self):
        state = super().checkpoint()
        return (*state, self.task.hold) if self.task.scenario else state

    def restore(self, checkpoint):
        super().restore(checkpoint[:4])
        if self.task.scenario:
            self.env._scenario_hold_count = checkpoint[4]

    def _geometry(self, names):
        centers, axes, halves = zip(*(self.bounds(name) for name in names), strict=True)
        return np.array(centers), np.array(axes), np.array(halves)

    def _items(self, names):
        return tuple(self.item(name) for name in names)

    def bind_measured_source(self, poses):
        # Bind the Executor's already selected detections to physics handles.
        # These true positions never become grasp or placement inputs.
        bodies = self.env._cookie_bodies
        distance = np.linalg.norm(poses[:, None, :3, 3] - self.data.xpos[list(bodies)][None, :, :], axis=2)
        # Adjacent upright pieces are only about 6.7 mm apart.
        detections, indices = linear_sum_assignment(distance)
        if np.any(distance[detections, indices] > .005):
            raise Rejected('measured_source_could_not_be_bound_to_physics')
        return [self.model.body(bodies[i]).name for i in indices]

    def _collision(self, data, bodies, carry=False, penetration=.00025):
        group = set(bodies)
        for contact in data.contact:
            if contact.dist >= -penetration:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            a_body, b_body = int(self.model.geom_bodyid[a]), int(self.model.geom_bodyid[b])
            if a in self.arm_geoms or b in self.arm_geoms:
                intentional = (a in self.pads and b_body in group) or (b in self.pads and a_body in group)
                if intentional and contact.dist >= -.004:
                    continue
            elif not carry or (a_body in group) == (b_body in group):
                continue
            return [self.model.geom(g).name or str(g) for g in (a, b)]
        return None

    def _check_segment(self, start, goal, opening, bodies, held):
        steps = max(2, int(np.ceil(np.max(np.abs(goal - start)) / .018)))
        for q in np.linspace(start, goal, steps + 1)[1:]:
            self.scratch.qpos[:] = self.data.qpos
            self.scratch.qpos[self.qids] = q
            self.scratch.qpos[self.finger_qids] = self.env.GRIPPER_RANGE_M * (1 - opening)
            if held is not None:
                mj.mj_kinematics(self.model, self.scratch)
                rotation = self.scratch.site_xmat[self.site].reshape(3, 3)
                for body, (offset, orientation) in zip(bodies, held, strict=True):
                    addr = int(self.model.jnt_qposadr[self.model.body_jntadr[body]])
                    self.scratch.qpos[addr:addr+3] = self.scratch.site_xpos[self.site] + rotation @ offset
                    mj.mju_mat2Quat(self.scratch.qpos[addr+3:addr+7], (rotation @ orientation).ravel())
            mj.mj_kinematics(self.model, self.scratch)
            mj.mj_comPos(self.model, self.scratch)
            mj.mj_collision(self.model, self.scratch)
            collision = self._collision(self.scratch, bodies, held is not None)
            if collision:
                raise Rejected('sampled_collision:' + '/'.join(collision))

    def grasp_candidates(self, names, max_tilt, limit=4, measured=None):
        bodies, _ = zip(*self._items(names), strict=True)
        centers, axes, half = self._geometry(names) if measured is None else measured
        horizontal = np.flatnonzero(np.abs(axes[0].T @ UP) < .5)
        if not len(horizontal):
            raise Rejected('source_cookie_has_no_usable_horizontal_closing_axis')
        jaw = axes[0, :, min(horizontal, key=lambda index: half[0,index])]
        if jaw @ self.tools.robot_state()['closing_axis_world'] < 0:
            jaw = -jaw
        across = np.cross(jaw, UP)
        if np.ptp(centers @ across) > .008 or (len(names) > 1 and np.max(np.diff(np.sort(centers @ jaw))) > .014):
            raise Rejected('group_must_be_contiguous_in_one_source_column')
        bounds = np.sum(np.abs(axes.transpose(0,2,1) @ jaw) * half, axis=1)
        span_min = np.min(centers @ jaw - bounds)
        span_max = np.max(centers @ jaw + bounds)
        center = centers.mean(axis=0)
        center += ((span_max + span_min) / 2 - center @ jaw) * jaw
        top = np.min(centers[:,2] + np.sum(np.abs(axes.transpose(0,2,1) @ UP) * half, axis=1))
        gap = 2 * self.env.GRIPPER_RANGE_M
        openings = [max(.015, (span_max-span_min + delta)/gap) for delta in (-.0038,-.002,-.0005)]
        tilts = [0, *[angle for angle in (15, -15, 30, -30, 40, -40, 50, -50) if abs(angle) <= max_tilt]]
        candidates, rejected = [], []

        def search(samples):
            for tilt, sign, depth, opening, offset in samples:
                if opening > 1:
                    rejected.append('group_exceeds_jaw_span')
                    continue
                approach = Rotation.from_rotvec(jaw * np.deg2rad(tilt)).apply(-UP)
                pick = center + offset * across
                pick[2] = top - depth
                poses = [self._pose(pick + UP * height, jaw * sign, approach) for height in (.076, .026, 0.)]
                try:
                    path = self._path(poses, opening, bodies)
                    lift = self._pose(pick + UP * .072, jaw * sign, approach)
                    self._ik(lift, path[-1][1])
                except Rejected as exc:
                    rejected.append(str(exc))
                    continue
                name = f'g{tilt:+d}-{sign:+d}-{depth:.4f}-{opening:.4f}'
                if offset:
                    name += f'-offset{offset * 1000:+g}mm'
                candidates.append(Candidate(name, path + [(lift, None)], opening, abs(tilt) + 100 * depth))
                if len(candidates) >= limit:
                    return

        search(product(tilts, (1, -1), (.0025, .001, .004), openings, (0.,)))
        if not candidates and min(openings) <= 1:
            # Search along the long edge while keeping the closing-axis center.
            # Every sampled contact stays inside the common footprint of all pieces.
            across_half = np.sum(np.abs(axes.transpose(0, 2, 1) @ across) * half, axis=1)
            across_centers = (centers - center) @ across
            low = np.max(across_centers - across_half) + .006
            high = np.min(across_centers + across_half) - .006
            offsets = [offset for offset in (.008, -.008, .004, -.004, .012, -.012) if low <= offset <= high]
            cap = int(max_tilt)
            fallback_tilts = sorted({*tilts, cap, -cap}, key=lambda angle: (-abs(angle), -angle))
            search(product(fallback_tilts, (1, -1), (.0025,), openings, offsets))
        return candidates, rejected

    def _contact_chain(self, bodies):
        pads = set(self.pads)
        group = set(bodies)
        nodes = group | {-p for p in pads}
        neighbors = {n: set() for n in nodes}
        for c in self.data.contact:
            a,b = c.geom1,c.geom2
            a = -int(a) if a in pads else int(self.model.geom_bodyid[a])
            b = -int(b) if b in pads else int(self.model.geom_bodyid[b])
            if a in nodes and b in nodes and a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)
        visited, pending = set(), [-min(pads)]
        while pending:
            node = pending.pop()
            if node not in visited:
                visited.add(node)
                pending.extend(neighbors[node] - visited)
        return nodes <= visited

    def grasp_group(self, names, candidate, measured=None):
        bodies, _ = zip(*self._items(names), strict=True)
        initial = self.data.xpos[list(self.env._cookie_bodies),2].copy()
        self._jaw(candidate.opening, bodies, 'preopen', 23)
        for waypoint in candidate.waypoints[:-1]:
            self._move(waypoint, candidate.opening, bodies, 'approach')
        measured_attachment = None
        if measured is not None:
            centers, axes, half = measured
            wrist = self.data.site_xmat[self.site].reshape(3, 3)
            measured_attachment = ((centers.mean(axis=0) - self.data.site_xpos[self.site]) @ wrist,
                                   wrist.T @ axes[0], float(half[:, 2].mean()))
        joints = self.env.last_applied_action[:7]
        # Close until the chosen pieces physically connect both pads. Maintain
        # a small preload relative to measured opening instead of crushing the stack.
        grip = candidate.opening
        # The A3 source pitch leaves gaps between adjacent pieces. The jaw
        # must close far enough to remove the summed gaps before testing lift.
        for _ in range(60):
            grip = max(0., grip - .005)
            self._step(joints, grip, 'close', bodies)
            if self._contact_chain(bodies):
                grip = max(0., min(grip, float(self.env.current_joint_action[7]) - .014))
                self._jaw(grip, bodies, 'grip', 6)
                if self._contact_chain(bodies):
                    break
        if not self._contact_chain(bodies):
            raise Rejected('missing_contact_chain_across_selected_group')
        hold = [self._attachment(b)[0] for b in bodies]
        lift = candidate.waypoints[-1][0]
        start = self.tools.executor.get_eef_pose()
        for fraction in (.2,.4,.6,.8,1.):
            pose = np.r_[start[:3]+fraction*(lift[:3]-start[:3]), lift[3:]]
            q = self._ik(pose, self.env.last_applied_action[:7])
            self._move((pose,q), grip, bodies, 'lift')
        rise = self.data.xpos[list(self.env._cookie_bodies),2] - initial
        lifted = {self.model.body(self.env._cookie_bodies[i]).name for i in np.flatnonzero(rise > .035)}
        slip = max(float(np.linalg.norm(self._attachment(b)[0]-offset)) for b,offset in zip(bodies,hold,strict=True))
        if lifted != set(names) or not self._contact_chain(bodies) or slip > .017:
            raise Rejected(f'group_lift_mismatch: lifted={sorted(lifted)}, slip={slip:.4f}m')
        return ({'lifted': sorted(lifted), 'minimum_lift_m': float(min(rise[i] for _,i in self._items(names))),
                 'maximum_slip_m': slip, 'opening_command': grip}, measured_attachment)

    def packed(self):
        return tuple(sorted(i for box in self.task.packed_by_box() for i in box))

    def slots(self):
        return self.task.xs, self.task.ys

    def occupied(self):
        return self.task.initial_rows()

    def place_candidates(self, names, column, first_row, limit=4, occupied_rows=None,
                         measured_tray=None, measured_attachment=None):
        if (measured_tray is None) != (measured_attachment is None):
            raise ValueError('Measured placement requires both its tray and grasp attachment')
        bodies, _ = zip(*self._items(names),strict=True)
        held = [self._attachment(b) for b in bodies]
        box, strip = divmod(column, self.task.columns)
        physical_box = box
        tray = measured_tray
        if tray is None:
            tray = self.task.tray(box)
        else:
            # Physics acceptance uses the fixture handle nearest the selected
            # measured tray. The true fixture transform is never used below.
            errors = [np.linalg.norm(tray.floor - self.task.tray(i).floor) for i in range(len(self.task.bodies))]
            physical_box = int(np.argmin(errors))
            if errors[physical_box] > .022:
                raise Rejected('measured_target_could_not_be_bound_to_physics')
        physical_column = physical_box * self.task.columns + strip
        xs,ys = self.slots()
        rows = list(range(first_row, first_row+len(names)))
        occupied = self.occupied()[column] if occupied_rows is None else occupied_rows
        if any(r < 0 or r >= len(ys) or r in occupied for r in rows):
            raise Rejected('requested_rows_out_of_bounds_or_already_occupied')
        start_site = self.data.site_xpos[self.site].copy()
        wrist = self.data.site_xmat[self.site].reshape(3,3).copy()
        # Rotate the held group's long face to the box column and keep it upright.
        if measured_attachment is None:
            centers, axes, half = self._geometry(names)
            offset, cookie, half_height = wrist.T @ (centers.mean(axis=0) - start_site), axes[0], half[:, 2].mean()
        else:
            offset, relative_axes, half_height = measured_attachment
            cookie = wrist @ relative_axes
        desired = tray.axes.copy()
        if cookie[:,0] @ desired[:,0] < 0:
            desired[:,:2] *= -1
        placed_wrist = desired @ cookie.T @ wrist
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, placed_wrist.ravel())
        grip = float(self.env.last_applied_action[7])
        opening = float(self.env.current_joint_action[7])
        candidates, rejected = [], []
        # A placement at one end of a partially filled column can use the
        # real tray's extra clearance to preserve space for the next jaws.
        # This changes the numeric pose within the requested row block only.
        left_free = first_row
        right_free = len(ys) - rows[-1] - 1
        sign = -1 if left_free < right_free else 1 if right_free < left_free else 0
        y_shifts = [sign * .0075, sign * .005, sign * .0025, 0., -.009, .009, -.004, .004]
        y_shifts = list(dict.fromkeys(y_shifts))
        preferred = y_shifts[0]
        for y_shift, x_shift, release_height, release_gap in product(y_shifts, (0.,.003,-.003),
                                                                    (.0025,.005), (.028,.05)):
            center = tray.floor + tray.axes @ [xs[strip] + x_shift, float(ys[rows].mean()) + y_shift,
                                              half_height + release_height]
            final = center - placed_wrist @ offset
            above = final.copy()
            above[2] = max(start_site[2], final[2]+.066)
            release = min(1., opening+release_gap)
            try:
                path = self._path([np.r_[above,quat],np.r_[final,quat]], opening, bodies, held)
                retreat = self._ik(np.r_[above,quat], path[-1][1])
                # Release clearance uses the predicted object geometry after
                # removing the rigid-hold approximation.
                self._check_segment(path[-1][1],retreat,release,bodies,held=None)
            except Rejected as exc:
                rejected.append(str(exc))
                continue
            candidates.append(GroupPlacement(f'p{column}-{first_row}-{len(candidates)}',path+[(np.r_[above,quat],retreat)],
                                             grip,abs(x_shift)+abs(y_shift-preferred)+release_height,
                                             column,rows,release,physical_column))
            if len(candidates) >= limit:
                break
        return candidates, rejected

    def _step(self, joints, opening, phase, body, carried=False):
        if self.ticks >= 5800:
            raise Rejected('control_tick_limit')
        action = self.env.last_applied_action
        action[:7],action[7] = joints,opening
        _,_,terminated,truncated,info = self.env.step(action)
        self.ticks += 1
        self.on_tick(self.ticks,phase)
        if (terminated and not (self.task.scenario and info.get('success'))) or truncated or self.env._safety_stop:
            raise Rejected('environment_termination')
        collision = self._collision(self.data, body, carried, penetration=.0015)
        if collision:
            raise Rejected('physical_collision:'+'/'.join(collision))

    def place_group(self, names, candidate):
        bodies, indices = zip(*self._items(names), strict=True)
        previous = tuple(set(ids) for ids in self.task.packed_by_box())
        held = [self._attachment(b)[0] for b in bodies]
        for waypoint in candidate.waypoints[:-1]:
            self._move(waypoint,candidate.opening,bodies,'carry',carried=True)
            if max(np.linalg.norm(self._attachment(b)[0]-offset) for b,offset in zip(bodies,held,strict=True))>.017:
                raise Rejected('object_slipped_during_group_carry')
        self._jaw(candidate.release_opening,bodies,'release',12)
        retreat = candidate.waypoints[-1]
        self._check_segment(self.data.qpos[self.qids],retreat[1],candidate.release_opening,bodies,None)
        self._move(retreat,candidate.release_opening,bodies,'retreat')
        self._jaw(candidate.release_opening,bodies,'settle',28)
        box = candidate.physical_column // self.task.columns
        expected = tuple(ids | set(indices) if i == box else ids for i, ids in enumerate(previous))
        after = tuple(set(ids) for ids in self.task.packed_by_box())
        if after != expected:
            raise Rejected(f'placement_mismatch: packed={list(map(sorted, after))}, expected={list(map(sorted, expected))}')
        columns, before_columns = self.task.counts(after), self.task.counts(previous)
        if max(columns) > self.task.rows or columns[candidate.physical_column] - before_columns[candidate.physical_column] != len(names):
            raise Rejected('placement_did_not_fill_selected_column')
        return {'released': list(names), 'target_count': sum(map(len, after)), 'target_columns': columns,
                'column': candidate.column, 'planned_rows': candidate.rows}
